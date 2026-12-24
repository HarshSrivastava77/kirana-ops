from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import MappingProxyType
from typing import cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph
from sqlalchemy import Engine, create_engine, func, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from kirana.agents import comms, extractor, gst_qa, reconciler, supervisor
from kirana.agents.extractor import ExtractionResult
from kirana.agents.gst_qa import QAResult
from kirana.budget import BudgetExceeded, DeadlineExceeded
from kirana.config import Settings
from kirana.db import repo
from kirana.db.repo import SupplierData
from kirana.db.schema import Base, Outbox
from kirana.domain.models import InvoiceData, PendingAction, ReconIssue, ReconReport, Route
from kirana.graph import service as service_module
from kirana.graph.actions import ActionNotApproved, execute_action
from kirana.graph.service import KiranaService, ThreadNotFound, ThreadNotInterrupted
from kirana.graph.state import KiranaState
from kirana.llm import Usage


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


def outbox_count(engine: Engine) -> int:
    with Session(engine) as session:
        return session.scalar(select(func.count()).select_from(Outbox)) or 0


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
    engine: Engine, invoice: InvoiceData, agents: dict[str, AsyncMock], decision: str
) -> None:
    service = make_service(engine)
    thread = await service.start_thread()
    await service.add_files(thread, ["invoice.pdf"])
    result = await service.send(thread, "check invoices and message supplier")
    assert result.interrupted and result.pending_action is not None
    assert result.pending_action.approved is False
    assert outbox_count(engine) == 0
    edited = f"Please verify invoice {invoice.invoice_no}. Expected 100; found 110."
    payload = {"decision": decision}
    if decision == "edit":
        payload["body"] = edited
    resumed = await service.resume(thread, payload)
    assert not resumed.interrupted and resumed.final_text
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
async def test_step_guard_stops_repeated_routing(
    engine: Engine, agents: dict[str, AsyncMock]
) -> None:
    agents["decide"].side_effect = None
    agents["decide"].return_value = Route(next="gst_qa", reason="Repeat")
    service = make_service(engine, max_steps=4)
    thread = await service.start_thread()
    result = await service.send(thread, "GST rate please")
    state = await service.get_state(thread)
    assert state.finished_reason == "step_limit" and state.step_count == 5
    assert result.final_text and not result.interrupted
    assert agents["answer"].await_count == 2
    assert outbox_count(engine) == 0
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
