import asyncio
import os
import sys
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import MappingProxyType
from typing import cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import StateGraph
from sqlalchemy import Engine, create_engine, delete, func, select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from kirana import llm
from kirana.agents import comms, extractor, gst_qa, reconciler, supervisor
from kirana.agents.extractor import ExtractionResult
from kirana.agents.gst_qa import QAResult
from kirana.budget import BudgetExceeded, DeadlineExceeded
from kirana.config import Settings
from kirana.db import repo
from kirana.db.repo import SupplierData
from kirana.db.schema import Base, Outbox, Thread
from kirana.domain.models import InvoiceData, PendingAction, ReconIssue, ReconReport, Route
from kirana.graph import service as service_module
from kirana.graph.actions import ActionNotApproved, execute_action
from kirana.graph.build import _final_text
from kirana.graph.service import KiranaService, ThreadNotFound, ThreadNotInterrupted
from kirana.graph.state import KiranaState
from kirana.llm import Usage

REAL_DECIDE = supervisor.decide


@pytest.mark.parametrize("reason", ["budget", "step_limit"])
@pytest.mark.parametrize("lang", ["en", "hinglish"])
@pytest.mark.parametrize("result_kind", ["qa", "recon", "both", "report_only"])
def test_limits_preserve_available_results(reason: str, lang: str, result_kind: str) -> None:
    state = KiranaState(finished_reason=reason, lang=lang)
    if result_kind in {"qa", "both"}:
        state["qa_result"] = QAResult(
            answer="Soap: 5% GST", sources=["local table"], used="local_rates"
        )
    if result_kind in {"recon", "both", "report_only"}:
        state["recon_report"] = ReconReport(issues=[], checked_count=2, matched_count=2)
        if result_kind != "report_only":
            state["recon_explanation"] = "Both invoices match the ledger."
    text = _final_text(state)
    if result_kind in {"qa", "both"}:
        assert "Soap: 5% GST" in text and "local table" in text
    if result_kind in {"recon", "both"}:
        assert "Both invoices match the ledger." in text
    if result_kind == "report_only":
        assert "2" in text
    assert ("budget" if reason == "budget" and lang == "en" else "limit") in text.lower()


@pytest.fixture
def engine() -> Iterator[Engine]:
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def invoice() -> InvoiceData:
    path = Path(__file__).resolve().parents[1] / "data" / "invoices_truth.jsonl"
    return InvoiceData.model_validate_json(path.read_text().splitlines()[0])


@pytest.fixture
def pending(invoice: InvoiceData) -> PendingAction:
    return PendingAction(
        kind="send_whatsapp",
        to_gstin=invoice.supplier_gstin,
        to_phone="+91 9000000000",
        invoice_no=invoice.invoice_no,
        body=f"Please check invoice {invoice.invoice_no}. Expected 100; found 110.",
    )


@pytest.fixture
def agents(
    monkeypatch: pytest.MonkeyPatch, invoice: InvoiceData, pending: PendingAction
) -> dict[str, AsyncMock]:
    async def decide(state: KiranaState, budget: object) -> Route:
        if state.get("action_result") is not None:
            return Route(next="FINISH", reason="Action handled")
        if not state.get("invoices"):
            return Route(next="extractor", reason="Read uploaded files")
        if state.get("recon_report") is None:
            return Route(next="reconciler", reason="Check the ledger")
        return Route(next="comms", reason="Draft a message")

    issue = ReconIssue(
        type="amount_mismatch",
        invoice_no=invoice.invoice_no,
        supplier_gstin=invoice.supplier_gstin,
        details="Different total",
        expected="100",
        found="110",
    )
    mocked = {
        "decide": AsyncMock(side_effect=decide),
        "extract": AsyncMock(
            return_value=ExtractionResult(
                invoice=invoice,
                retries_used=0,
                error=None,
                usage=Usage(prompt_tokens=1, completion_tokens=1, model="groq/test-model"),
            )
        ),
        "reconcile": AsyncMock(
            return_value=(
                ReconReport(issues=[issue], matched_count=0, checked_count=1),
                "A total differs.",
            )
        ),
        "answer": AsyncMock(
            return_value=QAResult(answer="A sourced GST answer.", sources=[], used="local_rates")
        ),
        "draft": AsyncMock(return_value=pending),
    }
    monkeypatch.setattr(supervisor, "decide", mocked["decide"])
    monkeypatch.setattr(extractor, "extract_invoice", mocked["extract"])
    monkeypatch.setattr(reconciler, "reconcile", mocked["reconcile"])
    monkeypatch.setattr(gst_qa, "answer", mocked["answer"])
    monkeypatch.setattr(comms, "draft", mocked["draft"])
    monkeypatch.setattr(
        repo,
        "get_supplier_by_gstin",
        lambda gstin: SupplierData(
            id=1,
            name="Test Traders",
            gstin=invoice.supplier_gstin,
            state_code="07",
            phone=pending.to_phone,
            email="test@example.test",
        ),
    )
    return mocked


def make_service(engine: Engine, **settings: object) -> KiranaService:
    return KiranaService(
        Settings(_env_file=None, app_env="test", **settings),
        checkpointer=InMemorySaver(),
        session_factory=sessionmaker(bind=engine),
    )


def outbox_count(engine: Engine, thread_id: str | None = None) -> int:
    with Session(engine) as session:
        statement = select(func.count()).select_from(Outbox)
        if thread_id is not None:
            statement = statement.where(Outbox.thread_id == thread_id)
        return session.scalar(statement) or 0


def script_full_path(
    agents: dict[str, AsyncMock], monkeypatch: pytest.MonkeyPatch
) -> tuple[list[str], AsyncMock]:
    data = Path(__file__).resolve().parents[1] / "data"
    rows = (data / "invoices_truth.jsonl").read_text(encoding="utf-8").splitlines()[:3]
    invoices = [InvoiceData.model_validate_json(row) for row in rows]
    usage = Usage(prompt_tokens=1, completion_tokens=1, model="groq/test-model")
    agents["extract"].side_effect = [
        ExtractionResult(invoice=invoice, retries_used=0, usage=usage, error=None)
        for invoice in invoices
    ]
    report, explanation = agents["reconcile"].return_value
    agents["reconcile"].return_value = (report.model_copy(update={"checked_count": 3}), explanation)
    router = AsyncMock(
        side_effect=[
            (Route(next=next_node, reason="Next incomplete task"), usage)
            for next_node in ("extractor", "reconciler", "comms", "FINISH")
        ]
    )
    monkeypatch.setattr(supervisor, "decide", REAL_DECIDE)
    monkeypatch.setattr(llm, "chat_json", router)
    paths = [str(data / "invoices" / f"{invoice.invoice_no}.pdf") for invoice in invoices]
    return paths, router


@pytest.mark.parametrize("approved,resumed", [(False, False), (False, True), (True, False)])
def test_execute_action_rejects_without_resumed_approval(
    engine: Engine, pending: PendingAction, approved: bool, resumed: bool
) -> None:
    state = KiranaState(
        thread_id="thread-test",
        pending_action=pending.model_copy(update={"approved": approved}),
        approval_resumed=resumed,
    )
    with Session(engine) as session, session.begin():
        with pytest.raises(ActionNotApproved):
            execute_action(state, session)
    assert outbox_count(engine) == 0


def test_execute_action_writes_one_approved_outbox_row(
    engine: Engine, pending: PendingAction
) -> None:
    state = KiranaState(
        thread_id="thread-test",
        pending_action=pending.model_copy(update={"approved": True}),
        approval_resumed=True,
    )
    with Session(engine) as session, session.begin():
        assert execute_action(state, session) == "queued"
    with Session(engine) as session:
        row = session.scalars(select(Outbox)).one()
        assert row.body == pending.body and row.status == "queued"


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["approve", "edit", "reject"])
async def test_approval_interrupt_and_resume(
    engine: Engine,
    invoice: InvoiceData,
    agents: dict[str, AsyncMock],
    decision: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths, router = script_full_path(agents, monkeypatch)
    service = make_service(engine)
    thread = await service.start_thread(owner_sid="a" * 32)
    with Session(engine) as session:
        owner = session.get(Thread, thread)
        assert owner is not None and owner.owner_sid == "a" * 32
        assert owner.created_at is not None
    await service.add_files(thread, paths)
    result = await service.send(thread, "check invoices and message supplier")
    assert result.interrupted and result.pending_action is not None
    assert result.pending_action.approved is False
    assert outbox_count(engine) == 0
    paused = await service.get_state(thread)
    assert len({item.invoice_no for item in paused.invoices}) == 3
    assert [route.next for route in paused.route_history] == ["extractor", "reconciler", "comms"]
    assert agents["extract"].await_count == 3
    assert len(agents["reconcile"].call_args.args[0]) == 3
    edited = f"Please verify invoice {invoice.invoice_no}. Expected 100; found 110."
    payload = {"decision": decision}
    if decision == "edit":
        payload["body"] = edited
    resumed = await service.resume(thread, payload)
    assert not resumed.interrupted and resumed.final_text
    assert resumed.finished_reason == "completed" and router.await_count == 4
    state = await service.get_state(thread)
    assert state.pending_action is None
    if decision == "reject":
        assert outbox_count(engine) == 0 and state.action_result == "rejected"
    else:
        assert outbox_count(engine) == 1 and state.action_result == "queued"
        with Session(engine) as session:
            row = session.scalars(select(Outbox)).one()
            assert row.edited is (decision == "edit")
            if decision == "edit":
                assert row.body == edited
    with pytest.raises(ThreadNotInterrupted):
        await service.resume(thread, {"decision": "approve"})
    assert outbox_count(engine) == (0 if decision == "reject" else 1)
    await service.aclose()


@pytest.mark.db
def test_postgres_kill_and_resume_queues_exactly_one_row(
    agents: dict[str, AsyncMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = asyncio.SelectorEventLoop if sys.platform == "win32" else None
    with asyncio.Runner(loop_factory=factory) as runner:
        runner.run(_postgres_kill_and_resume(agents, monkeypatch))


async def _postgres_kill_and_resume(
    agents: dict[str, AsyncMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_url = os.environ.get("DATABASE_URL", "")
    if not database_url.startswith(("postgresql://", "postgresql+psycopg://")):
        pytest.skip("Set DATABASE_URL to local Postgres to run this test")
    url = make_url(database_url)
    if url.host not in {"localhost", "127.0.0.1", "::1"} or (url.port or 5432) != 5432:
        pytest.skip("This integration test requires local Postgres on port 5432")
    database_url = url.set(drivername="postgresql+psycopg").render_as_string(hide_password=False)
    settings = Settings(
        _env_file=None,
        app_env="test",
        database_url=database_url,
        request_timeout_seconds=30,
        max_steps=12,
    )
    engine = create_engine(database_url, pool_pre_ping=True, connect_args={"connect_timeout": 5})
    Base.metadata.create_all(engine)
    paths, router = script_full_path(agents, monkeypatch)
    first = KiranaService(settings)
    second: KiranaService | None = None
    thread: str | None = None
    try:
        thread = await first.start_thread()
        assert first._graph is not None
        first_saver = first._graph.checkpointer
        assert isinstance(first_saver, AsyncPostgresSaver)
        await first.add_files(thread, paths)
        paused = await first.send(thread, "check invoices and message supplier")
        assert paused.interrupted and paused.pending_action is not None
        assert paused.pending_action.approved is False
        assert outbox_count(engine, thread) == 0
        await first.aclose()
        assert first_saver.conn.closed

        second = KiranaService(settings)
        restored = await second.get_state(thread)
        assert restored.interrupted and restored.pending_action == paused.pending_action
        assert len(restored.invoices) == 3
        assert second._graph is not None
        assert isinstance(second._graph.checkpointer, AsyncPostgresSaver)
        assert second._graph.checkpointer is not first_saver
        result = await second.resume(thread, {"decision": "approve"})
        assert not result.interrupted and result.finished_reason == "completed"
        assert outbox_count(engine, thread) == 1
        with Session(engine) as session:
            row = session.scalars(select(Outbox).where(Outbox.thread_id == thread)).one()
            assert row.body == paused.pending_action.body and row.edited is False
        with pytest.raises(ThreadNotInterrupted):
            await second.resume(thread, {"decision": "approve"})
        assert outbox_count(engine, thread) == 1
        assert router.await_count == 4 and agents["extract"].await_count == 3
        agents["draft"].assert_awaited_once()
    finally:
        await first.aclose()
        if second is not None:
            await second.aclose()
        try:
            if thread is not None:
                async with AsyncPostgresSaver.from_conn_string(
                    service_module._conninfo(settings)
                ) as cleanup:
                    await cleanup.adelete_thread(thread)
                with Session(engine) as session, session.begin():
                    session.execute(delete(Outbox).where(Outbox.thread_id == thread))
                    session.execute(delete(Thread).where(Thread.id == thread))
        finally:
            engine.dispose()


@pytest.mark.asyncio
async def test_invalid_edit_interrupts_again_then_accepts_approval(
    engine: Engine, agents: dict[str, AsyncMock]
) -> None:
    service = make_service(engine)
    thread = await service.start_thread()
    await service.add_files(thread, ["invoice.pdf"])
    await service.send(thread, "check and message supplier")
    bad = await service.resume(thread, {"decision": "edit", "body": "missing invoice number"})
    assert bad.interrupted and outbox_count(engine) == 0
    assert any(event.type == "interrupt" and event.reason for event in bad.events)
    good = await service.resume(thread, {"decision": "approve"})
    assert not good.interrupted and outbox_count(engine) == 1
    await service.aclose()


@pytest.mark.asyncio
async def test_step_guard_stops_work_at_bound(engine: Engine, agents: dict[str, AsyncMock]) -> None:
    agents["decide"].side_effect = None
    agents["decide"].return_value = Route(next="gst_qa", reason="Repeat")
    service = make_service(engine, max_steps=2)
    thread = await service.start_thread()
    result = await service.send(thread, "GST rate please")
    state = await service.get_state(thread)
    assert state.finished_reason == "step_limit" and state.step_count == 3
    assert result.final_text and not result.interrupted
    assert agents["answer"].await_count == 1
    assert outbox_count(engine) == 0
    await service.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("worker", ["gst_qa", "reconciler"])
async def test_repeated_worker_finishes_and_fresh_turn_rechecks(
    engine: Engine, agents: dict[str, AsyncMock], worker: str
) -> None:
    agents["decide"].side_effect = None
    agents["decide"].return_value = Route(next=worker, reason="Repeat")
    service = make_service(engine)
    thread = await service.start_thread()
    if worker == "reconciler":
        await service.add_files(thread, ["invoice.pdf"])
    text = "GST rate on soap" if worker == "gst_qa" else "Check the ledger again"
    try:
        for calls in (1, 2):
            result = await service.send(thread, text)
            state = await service.get_state(thread)
            assert result.finished_reason == "completed" and not result.interrupted
            assert state.route_history[-1].next == "FINISH"
            assert state.step_count <= 6
            assert agents["answer" if worker == "gst_qa" else "reconcile"].await_count == calls
        assert agents["extract"].await_count == (1 if worker == "reconciler" else 0)
    finally:
        await service.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [BudgetExceeded, DeadlineExceeded])
@pytest.mark.parametrize("max_steps", [1, 12])
async def test_budget_error_finalizes_with_distinct_message(
    engine: Engine,
    agents: dict[str, AsyncMock],
    error_type: type[Exception],
    max_steps: int,
) -> None:
    agents["decide"].side_effect = error_type("private provider details")
    service = make_service(engine, max_steps=max_steps)
    thread = await service.start_thread()
    result = await service.send(thread, "check invoices")
    state = await service.get_state(thread)
    assert state.finished_reason == "budget"
    assert "budget" in result.final_text.lower()
    assert "private provider details" not in result.final_text
    assert any(event.type == "error" for event in result.events)
    await service.aclose()


@pytest.mark.asyncio
async def test_conditional_edges_only_read_state(
    engine: Engine,
    agents: dict[str, AsyncMock],
    pending: PendingAction,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    callbacks: list[Callable[[KiranaState], str]] = []
    original = StateGraph.add_conditional_edges

    def capture(
        builder: StateGraph,
        source: str,
        path: Callable[[KiranaState], str],
        *args: object,
        **kwargs: object,
    ) -> StateGraph:
        callbacks.append(path)
        return original(builder, source, path, *args, **kwargs)

    monkeypatch.setattr(StateGraph, "add_conditional_edges", capture)
    service = make_service(engine, max_steps=4)
    await service.initialize()
    try:
        assert callbacks
        for reason in (None, "budget", "step_limit"):
            state = KiranaState(
                step_count=4,
                finished_reason=reason,
                pending_action=pending,
                route_history=[Route(next="gst_qa", reason="Repeat")],
                approval_resumed=False,
            )
            protected = cast(KiranaState, MappingProxyType(state))
            for callback in callbacks:
                assert callback(protected) == "finalize"
                assert state["finished_reason"] == reason
                assert state["step_count"] == 4
                assert state["pending_action"] == pending
    finally:
        await service.aclose()


@pytest.mark.asyncio
async def test_out_of_scope_finalizes_without_agent_work(
    engine: Engine, agents: dict[str, AsyncMock]
) -> None:
    agents["decide"].side_effect = None
    agents["decide"].return_value = Route(
        next="gst_qa", reason="Unsupported topic", out_of_scope=True
    )
    service = make_service(engine)
    thread = await service.start_thread()
    result = await service.send(thread, "IPL score batao")
    assert result.out_of_scope and result.finished_reason == "out_of_scope"
    for name in ("extract", "reconcile", "answer", "draft"):
        agents[name].assert_not_awaited()
    await service.aclose()


@pytest.mark.asyncio
async def test_service_compiles_once_across_requests(
    engine: Engine, agents: dict[str, AsyncMock], monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = MagicMock(wraps=service_module.build_graph)
    monkeypatch.setattr(service_module, "build_graph", builder)
    agents["decide"].side_effect = None
    agents["decide"].return_value = Route(next="FINISH", reason="Done")
    service = make_service(engine)
    thread = await service.start_thread()
    for _ in range(3):
        await service.send(thread, "Hello")
    builder.assert_called_once()
    state = await service.get_state(thread)
    assert len(state.messages) == 6
    await service.aclose()


@pytest.mark.asyncio
async def test_unknown_thread_is_not_created_by_send(
    engine: Engine, agents: dict[str, AsyncMock]
) -> None:
    service = make_service(engine)
    with pytest.raises(ThreadNotFound):
        await service.send("unknown", "Hello")
    agents["decide"].assert_not_awaited()
    await service.aclose()


@pytest.mark.asyncio
async def test_postgres_setup_runs_once_with_async_checkpointer_mock(
    engine: Engine, agents: dict[str, AsyncMock], monkeypatch: pytest.MonkeyPatch
) -> None:
    saver = InMemorySaver()
    saver.setup = AsyncMock()
    closed: list[bool] = []

    @asynccontextmanager
    async def connection(conninfo: str, **kwargs: object) -> object:
        try:
            yield saver
        finally:
            closed.append(True)

    factory = MagicMock(side_effect=connection)
    monkeypatch.setattr(service_module.AsyncPostgresSaver, "from_conn_string", factory)
    service = KiranaService(
        Settings(
            _env_file=None,
            database_url="postgresql+psycopg://demo:fake@db.test/kirana?sslmode=require",
        ),
        session_factory=sessionmaker(bind=engine),
    )
    await service.initialize()
    await service.start_thread()
    await service.start_thread()
    saver.setup.assert_awaited_once()
    factory.assert_called_once()
    assert factory.call_args.args[0] == ("postgresql://demo:fake@db.test/kirana?sslmode=require")
    await service.aclose()
    assert closed == [True]
