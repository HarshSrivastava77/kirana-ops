import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Literal
from uuid import uuid4

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, StateSnapshot
from pydantic import BaseModel, Field
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from kirana.agents.gst_qa import QAResult
from kirana.budget import DeadlineExceeded, RequestBudget
from kirana.config import Settings
from kirana.db.schema import Thread
from kirana.db.session import create_db_engine, retry_startup
from kirana.domain.models import (
    InvoiceData,
    LineItem,
    PendingAction,
    ReconIssue,
    ReconReport,
    Route,
)
from kirana.graph.build import GraphDeps, RunContext, build_graph
from kirana.graph.state import ApprovalDecision, Event
from kirana.llm import Usage


class ThreadNotFound(LookupError):
    pass


class ThreadNotInterrupted(RuntimeError):
    pass


class ThreadInterrupted(RuntimeError):
    pass


class RunResult(BaseModel):
    events: list[Event]
    interrupted: bool
    pending_action: PendingAction | None
    final_text: str
    finished_reason: str | None = None
    out_of_scope: bool = False
    usage: list[Usage] = Field(default_factory=list)
    throttle_seconds: float = 0


class ThreadState(BaseModel):
    thread_id: str
    messages: list[AnyMessage] = Field(default_factory=list)
    lang: Literal["en", "hinglish"] = "en"
    uploaded_files: list[str] = Field(default_factory=list)
    invoices: list[InvoiceData] = Field(default_factory=list)
    extraction_errors: list[str] = Field(default_factory=list)
    recon_report: ReconReport | None = None
    recon_explanation: str | None = None
    qa_result: QAResult | None = None
    pending_action: PendingAction | None = None
    action_result: str | None = None
    step_count: int = 0
    route_history: list[Route] = Field(default_factory=list)
    finished_reason: str | None = None
    approval_resumed: bool = False
    approval_error: str | None = None
    interrupted: bool = False


def _serializer() -> JsonPlusSerializer:
    models = (InvoiceData, LineItem, PendingAction, ReconIssue, ReconReport, Route, QAResult)
    return JsonPlusSerializer(
        allowed_msgpack_modules=[(model.__module__, model.__name__) for model in models]
    )


def _conninfo(settings: Settings) -> str:
    url = settings.database_url.get_secret_value()
    if url.startswith("postgresql+psycopg://"):
        return url.replace("postgresql+psycopg://", "postgresql://", 1)
    if url.startswith("postgresql://"):
        return url
    raise ValueError("Postgres checkpointing requires a Postgres DATABASE_URL")


def _interrupted(snapshot: StateSnapshot) -> bool:
    return any(task.interrupts for task in snapshot.tasks)


class KiranaService:
    def __init__(
        self,
        settings: Settings,
        *,
        checkpointer: BaseCheckpointSaver | None = None,
        session_factory: Callable[[], Session] | None = None,
    ) -> None:
        self.settings = settings
        self._provided_checkpointer = checkpointer
        self._session_factory = session_factory
        self._engine: Engine | None = None
        self._graph: CompiledStateGraph | None = None
        self._stack: AsyncExitStack | None = None
        self._init_lock = asyncio.Lock()
        self._closed = False

    async def initialize(self) -> None:
        if self._closed:
            raise RuntimeError("Service is closed")
        if self._graph is not None:
            return
        async with self._init_lock:
            if self._graph is not None:
                return
            await retry_startup(self._initialize_once)

    async def _initialize_once(self) -> None:
        stack = AsyncExitStack()
        try:
            saver = self._provided_checkpointer
            if saver is None:
                saver = await asyncio.wait_for(
                    stack.enter_async_context(
                        AsyncPostgresSaver.from_conn_string(
                            _conninfo(self.settings), serde=_serializer()
                        )
                    ),
                    timeout=3,
                )
                await saver.setup()
            elif isinstance(saver.serde, JsonPlusSerializer):
                saver.serde = _serializer()
            if self._session_factory is None:
                self._engine = create_db_engine(self.settings)
                self._session_factory = sessionmaker(bind=self._engine, expire_on_commit=False)
            self._graph = build_graph(
                GraphDeps(
                    settings=self.settings,
                    checkpointer=saver,
                    session_factory=self._session_factory,
                )
            )
            self._stack = stack
        except BaseException:
            await stack.aclose()
            if self._engine is not None:
                self._engine.dispose()
                self._engine = None
                self._session_factory = None
            raise

    def _config(self, thread_id: str) -> dict[str, object]:
        return {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": max(25, self.settings.max_steps * 3 + 10),
        }

    @asynccontextmanager
    async def _request(self, thread_id: str) -> AsyncIterator[RunContext]:
        context = RunContext(
            budget=RequestBudget(
                self.settings.graph_token_budget,
                self.settings.request_timeout_seconds,
                self.settings.llm_min_interval_seconds,
            ),
            thread_id=thread_id,
        )
        try:
            async with asyncio.timeout(self.settings.request_timeout_seconds):
                await self.initialize()
                yield context
        except TimeoutError:
            raise DeadlineExceeded("Request deadline exceeded") from None

    async def _snapshot(self, thread_id: str) -> StateSnapshot:
        assert self._graph is not None
        snapshot = await self._graph.aget_state(self._config(thread_id))
        if not snapshot.values:
            raise ThreadNotFound("Thread not found")
        return snapshot

    @property
    def is_ready(self) -> bool:
        return self._graph is not None and not self._closed

    def _store_owner(self, thread_id: str, owner_sid: str) -> None:
        assert self._session_factory is not None
        with self._session_factory() as session, session.begin():
            session.add(Thread(id=thread_id, owner_sid=owner_sid))

    async def start_thread(self, owner_sid: str = "scripts") -> str:
        thread_id = uuid4().hex
        async with self._request(thread_id):
            assert self._graph is not None
            initial = ThreadState(thread_id=thread_id)
            values = {
                name: getattr(initial, name)
                for name in ThreadState.model_fields
                if name != "interrupted"
            }
            await self._graph.aupdate_state(self._config(thread_id), values, as_node="finalize")
            await asyncio.to_thread(self._store_owner, thread_id, owner_sid)
        return thread_id

    async def add_files(self, thread_id: str, paths: list[str]) -> None:
        async with self._request(thread_id):
            snapshot = await self._snapshot(thread_id)
            if _interrupted(snapshot):
                raise ThreadInterrupted("Resolve the pending approval before adding files")
            files = list(dict.fromkeys([*snapshot.values.get("uploaded_files", []), *paths]))
            if len(files) > self.settings.upload_max_files:
                raise ValueError("Too many files for this thread")
            assert self._graph is not None
            await self._graph.aupdate_state(
                self._config(thread_id), {"uploaded_files": files}, as_node="finalize"
            )

    async def _result(self, thread_id: str, context: RunContext) -> RunResult:
        snapshot = await self._snapshot(thread_id)
        state = ThreadState.model_validate(
            {**snapshot.values, "interrupted": _interrupted(snapshot)}
        )
        text = ""
        if not state.interrupted:
            for message in reversed(state.messages):
                if message.type == "ai" and isinstance(message.content, str):
                    text = message.content
                    break
        return RunResult(
            events=context.events,
            interrupted=state.interrupted,
            pending_action=state.pending_action,
            final_text=text,
            finished_reason=state.finished_reason,
            out_of_scope=bool(state.route_history and state.route_history[-1].out_of_scope),
            usage=context.budget.usages,
            throttle_seconds=context.budget.throttle_seconds,
        )

    async def send(self, thread_id: str, text: str) -> RunResult:
        if not text.strip():
            raise ValueError("Message must not be empty")
        async with self._request(thread_id) as context:
            snapshot = await self._snapshot(thread_id)
            if _interrupted(snapshot):
                raise ThreadInterrupted("Resolve the pending approval before sending a new message")
            assert self._graph is not None
            await self._graph.ainvoke(
                {
                    "messages": [HumanMessage(content=text)],
                    "step_count": 0,
                    "route_history": [],
                    "finished_reason": None,
                    "qa_result": None,
                    "action_result": None,
                    "pending_action": None,
                    "approval_resumed": False,
                    "approval_error": None,
                },
                self._config(thread_id),
                context=context,
            )
            return await self._result(thread_id, context)

    async def resume(
        self, thread_id: str, decision: ApprovalDecision | dict[str, object]
    ) -> RunResult:
        payload = ApprovalDecision.model_validate(decision)
        async with self._request(thread_id) as context:
            snapshot = await self._snapshot(thread_id)
            if not _interrupted(snapshot):
                raise ThreadNotInterrupted("Thread is not awaiting approval")
            assert self._graph is not None
            await self._graph.ainvoke(
                Command(resume=payload.model_dump(exclude_none=True)),
                self._config(thread_id),
                context=context,
            )
            return await self._result(thread_id, context)

    async def get_state(self, thread_id: str) -> ThreadState:
        async with self._request(thread_id):
            snapshot = await self._snapshot(thread_id)
            return ThreadState.model_validate(
                {**snapshot.values, "interrupted": _interrupted(snapshot)}
            )

    async def aclose(self) -> None:
        self._closed = True
        if self._stack is not None:
            await self._stack.aclose()
        if self._engine is not None:
            self._engine.dispose()
