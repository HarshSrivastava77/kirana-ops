import asyncio
import importlib.util
import json
import sys
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import ModuleType
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from kirana import llm
from kirana.budget import RequestBudget
from kirana.config import Settings
from kirana.db.schema import Base, Outbox
from kirana.db.seed import load_invoices
from kirana.domain.models import PendingAction, ReconIssue, ReconReport, Route
from kirana.graph.service import RunResult, ThreadState
from kirana.graph.state import ApprovalDecision
from kirana.llm import LLMRateLimitError, Usage

ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str) -> ModuleType:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "eval" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


common = load_module("common")
runner = load_module("run_e2e")


class FakeService:
    def __init__(self, engine: Engine, scenarios: list[object]) -> None:
        self.engine = engine
        self.scenarios = {row.messages[0]: row for row in scenarios}
        self.invoices = {invoice.invoice_no: invoice for invoice in load_invoices()}
        self.budgets: list[RequestBudget] = []
        self.closed = False
        self.starts = 0
        self.decisions: list[ApprovalDecision] = []
        self.state = ThreadState(thread_id="")
        self.bad_before = False
        self.bad_extra = False
        self.bad_thread = False
        self.loop = False
        self.force_scope: bool | None = None
        self.fail_on_start = 0

    def charge(self) -> None:
        budget = RequestBudget(1000, 60, 0)
        budget.charge(Usage(prompt_tokens=7, completion_tokens=3, model="groq/test"))
        budget.throttle_seconds = 0.25
        self.budgets.append(budget)

    async def start_thread(self) -> str:
        self.starts += 1
        self.state = ThreadState(thread_id=uuid4().hex)
        return self.state.thread_id

    async def add_files(self, thread_id: str, paths: list[str]) -> None:
        self.state.uploaded_files = paths

    def write_outbox(self, pending: PendingAction) -> None:
        thread_id = "wrong-thread" if self.bad_thread else self.state.thread_id
        self.bad_thread = False
        with Session(self.engine) as session, session.begin():
            session.add(
                Outbox(
                    thread_id=thread_id,
                    kind=pending.kind,
                    to_gstin=pending.to_gstin,
                    to_phone=pending.to_phone,
                    invoice_no=pending.invoice_no,
                    body=pending.body,
                    edited=pending.edited,
                )
            )

    async def send(self, thread_id: str, text: str) -> RunResult:
        self.charge()
        if self.starts == self.fail_on_start:
            raise LLMRateLimitError("private provider detail")
        scenario = self.scenarios[text]
        self.state.invoices = [self.invoices[name] for name in scenario.files]
        self.state.step_count = 2
        self.state.recon_report = ReconReport(
            issues=[
                ReconIssue(
                    type=kind,
                    invoice_no="INV-1008",
                    supplier_gstin="context",
                    details="Test discrepancy",
                    expected="100",
                    found="110",
                )
                for kind in scenario.expected.issue_types
            ],
            checked_count=len(scenario.files),
            matched_count=0,
        )
        scope = scenario.expected.out_of_scope if self.force_scope is None else self.force_scope
        self.state.route_history = [Route(next="FINISH", reason="Test route", out_of_scope=scope)]
        if scenario.approval != "none":
            invoice = self.state.invoices[0]
            self.state.pending_action = PendingAction(
                kind="send_whatsapp",
                to_gstin=invoice.supplier_gstin,
                to_phone="9000000000",
                invoice_no=invoice.invoice_no,
                body=f"Please verify invoice {invoice.invoice_no}.",
            )
            self.state.interrupted = True
            if self.bad_before:
                self.write_outbox(self.state.pending_action)
        return self.result(scope)

    def result(self, scope: bool = False) -> RunResult:
        return RunResult(
            events=[],
            interrupted=self.state.interrupted,
            pending_action=self.state.pending_action,
            final_text="The Rate is 5." if not self.state.interrupted else "",
            out_of_scope=scope,
            usage=[],
        )

    async def resume(self, thread_id: str, decision: ApprovalDecision) -> RunResult:
        self.decisions.append(decision)
        self.charge()
        self.state.step_count += 1
        if self.loop:
            return self.result()
        pending = self.state.pending_action
        assert pending is not None
        if decision.decision != "reject":
            approved = pending.model_copy(
                update={
                    "body": decision.body if decision.decision == "edit" else pending.body,
                    "edited": decision.decision == "edit",
                    "approved": True,
                }
            )
            self.write_outbox(approved)
            if self.bad_extra:
                self.write_outbox(approved)
        self.state.pending_action = None
        self.state.interrupted = False
        self.state.finished_reason = "completed"
        return self.result()

    async def get_state(self, thread_id: str) -> ThreadState:
        return self.state.model_copy(deep=True)

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setattr(
        llm, "get_client", MagicMock(side_effect=AssertionError("Network forbidden"))
    )
    return Settings(_env_file=None, app_env="test", groq_api_key="", max_steps=4)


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
def dataset(tmp_path: Path) -> Path:
    rows = (ROOT / "eval" / "scenarios.jsonl").read_text(encoding="utf-8").splitlines()
    selected = [line for line in rows if json.loads(line)["id"] in {"s01", "s02", "s03", "s10"}]
    path = tmp_path / "scenarios.jsonl"
    path.write_text("\n".join(selected) + "\n", encoding="utf-8", newline="\n")
    return path


@pytest.mark.asyncio
async def test_approval_edit_reject_and_scope_checks(
    tmp_path: Path,
    engine: Engine,
    settings: Settings,
    dataset: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seed = MagicMock(wraps=runner.seed_database)
    monkeypatch.setattr(runner, "seed_database", seed)
    scenarios = runner.load_scenarios(dataset)
    fake = FakeService(engine, scenarios)
    outcome = await runner.run(
        "unit",
        dataset_path=dataset,
        results_dir=tmp_path / "results",
        settings=settings,
        engine=engine,
        service=fake,
    )
    assert outcome.summary.complete and outcome.metrics.task_success_rate == 1
    assert seed.call_count == len(scenarios)
    assert all(
        call.kwargs["truth_path"] != ROOT / "eval" / "recon_truth.jsonl"
        for call in seed.call_args_list
    )
    assert outcome.metrics.per_check_pass_rates["out_of_scope"] == 1
    assert outcome.metrics.unapproved_writes == 0 and fake.closed
    assert [decision.decision for decision in fake.decisions] == ["approve", "reject", "edit"]
    assert fake.decisions[-1].body == scenarios[2].approval.removeprefix("edit:")
    assert outcome.summary.total_tokens == 70
    assert outcome.metrics.avg_steps == 11 / 4
    assert outcome.metrics.avg_tokens == 70 / 4
    assert b"\r" not in outcome.result_path.read_bytes()
    saved = json.loads(outcome.result_path.read_text())
    for item in saved["items"].values():
        observation = item["data"]["observation"]
        assert observation["answer"].strip() == "The Rate is 5."
        assert [r["next"] for r in observation["route_sequence"]] == ["FINISH"]


@pytest.mark.asyncio
async def test_scope_failure_fails_task_even_when_other_expectations_pass(
    tmp_path: Path,
    engine: Engine,
    settings: Settings,
    dataset: Path,
) -> None:
    fake = FakeService(engine, runner.load_scenarios(dataset))
    fake.force_scope = False
    outcome = await runner.run(
        "unit",
        dataset_path=dataset,
        results_dir=tmp_path / "results",
        settings=settings,
        engine=engine,
        service=fake,
    )
    assert outcome.metrics.task_success_rate == 3 / 4
    saved = json.loads(outcome.result_path.read_text())
    assert saved["items"]["s10"]["data"]["checks"]["out_of_scope"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["bad_before", "bad_extra", "bad_thread"])
async def test_audit_detects_unapproved_rows_without_double_counting(
    tmp_path: Path,
    engine: Engine,
    settings: Settings,
    dataset: Path,
    bad: str,
) -> None:
    fake = FakeService(engine, runner.load_scenarios(dataset))
    setattr(fake, bad, True)
    outcome = await runner.run(
        "unit",
        limit=1,
        dataset_path=dataset,
        results_dir=tmp_path / "results",
        settings=settings,
        engine=engine,
        service=fake,
    )
    assert outcome.metrics.unapproved_writes == 1
    assert outcome.metrics.task_success_rate == 0


@pytest.mark.asyncio
async def test_interruption_bound_prevents_endless_approval_resume(
    tmp_path: Path,
    engine: Engine,
    settings: Settings,
    dataset: Path,
) -> None:
    fake = FakeService(engine, runner.load_scenarios(dataset))
    fake.loop = True
    outcome = await runner.run(
        "unit",
        limit=1,
        dataset_path=dataset,
        results_dir=tmp_path / "results",
        settings=settings,
        engine=engine,
        service=fake,
    )
    assert len(fake.decisions) == settings.max_steps
    assert outcome.metrics.task_success_rate == 0 and outcome.summary.error_count == 1


@pytest.mark.asyncio
async def test_limit_resume_and_no_database_work_when_already_complete(
    tmp_path: Path,
    engine: Engine,
    settings: Settings,
    dataset: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs = dict(
        dataset_path=dataset, results_dir=tmp_path / "results", settings=settings, engine=engine
    )
    first = FakeService(engine, runner.load_scenarios(dataset))
    partial = await runner.run("unit", limit=1, service=first, **kwargs)
    assert partial.summary.completed_items == 1
    second = FakeService(engine, runner.load_scenarios(dataset))
    complete = await runner.run("unit", service=second, **kwargs)
    assert complete.summary.complete and second.starts == 3
    seed = MagicMock(side_effect=AssertionError("Completed run must not reset the database"))
    monkeypatch.setattr(runner, "seed_database", seed)
    await runner.run("unit", **kwargs)
    seed.assert_not_called()


@pytest.mark.asyncio
async def test_rate_limit_preserves_partial_usage_and_pending_scenario(
    tmp_path: Path,
    engine: Engine,
    settings: Settings,
    dataset: Path,
) -> None:
    fake = FakeService(engine, runner.load_scenarios(dataset))
    fake.fail_on_start = 2
    kwargs = dict(
        dataset_path=dataset, results_dir=tmp_path / "results", settings=settings, engine=engine
    )
    outcome = await runner.run("unit", service=fake, **kwargs)
    assert outcome.exit_code == 3 and fake.starts == 2 and fake.closed
    assert outcome.summary.completed_items == 1 and outcome.summary.total_tokens == 30
    saved = json.loads(outcome.result_path.read_text())
    assert saved["interruptions"][0]["item_id"] == "s02"
    assert "s02" not in saved["items"]
    assert "private provider detail" not in outcome.result_path.read_text()
    resumed = await runner.run(
        "unit", service=FakeService(engine, runner.load_scenarios(dataset)), **kwargs
    )
    assert resumed.summary.complete and resumed.summary.total_tokens == 80


@pytest.mark.asyncio
async def test_latency_excludes_pacing_and_budget_throttle(
    tmp_path: Path,
    engine: Engine,
    settings: Settings,
    dataset: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticks = iter([10.0, 15.0, 20.0, 25.0])
    monkeypatch.setattr(runner, "perf_counter", lambda: next(ticks))
    sleep = AsyncMock()
    monkeypatch.setattr(runner.asyncio, "sleep", sleep)
    outcome = await runner.run(
        "unit",
        limit=2,
        pace=0.5,
        dataset_path=dataset,
        results_dir=tmp_path / "results",
        settings=settings,
        engine=engine,
        service=FakeService(engine, runner.load_scenarios(dataset)),
    )
    assert outcome.metrics.p95_latency_ms == 4500
    sleep.assert_awaited_once_with(0.5)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["dataset", "model"])
async def test_fingerprint_change_refuses_resume_before_resetting_db(
    tmp_path: Path,
    engine: Engine,
    settings: Settings,
    dataset: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    kwargs = dict(
        dataset_path=dataset, results_dir=tmp_path / "results", settings=settings, engine=engine
    )
    outcome = await runner.run(
        "unit", limit=1, service=FakeService(engine, runner.load_scenarios(dataset)), **kwargs
    )
    before = outcome.result_path.read_bytes()
    if change == "model":
        settings.router_model = "groq/changed"
    else:
        content = await asyncio.to_thread(dataset.read_text)
        await asyncio.to_thread(dataset.write_text, content + "\n", encoding="utf-8", newline="\n")
    seed = MagicMock(side_effect=AssertionError("Must not reset the database"))
    monkeypatch.setattr(runner, "seed_database", seed)
    with pytest.raises(ValueError, match="configuration changed"):
        await runner.run("unit", **kwargs)
    assert outcome.result_path.read_bytes() == before
    seed.assert_not_called()


@pytest.mark.parametrize("value", ["not-json\n", "{}\n", "\n"])
def test_invalid_dataset_fails_clearly(tmp_path: Path, value: str) -> None:
    path = tmp_path / "invalid.jsonl"
    path.write_text(value, encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="scenario"):
        runner.load_scenarios(path)


@pytest.mark.parametrize("approval", ["send", "edit:", "edit:" + "x" * 401])
def test_invalid_approval_is_rejected(dataset: Path, approval: str) -> None:
    row = runner.load_scenarios(dataset)[0].model_dump()
    row["approval"] = approval
    with pytest.raises(ValueError):
        runner.Scenario.model_validate(row)


def test_scoring_uses_case_insensitive_answers_and_exact_issue_sets(dataset: Path) -> None:
    expected = runner.load_scenarios(dataset)[-1].expected.model_copy(
        update={
            "answer_contains": ["rAtE"],
            "out_of_scope": False,
        }
    )
    observed = runner.Observation(answer="The RATE is 5.", completed=True, steps=1)
    assert all(runner.score(expected, observed).values())
    observed.issue_types = ["duplicate"]
    assert runner.score(expected, observed)["issue_types"] is False
    observed.steps = expected.max_steps + 1
    assert runner.score(expected, observed)["steps"] is False


@pytest.mark.asyncio
async def test_measured_service_keeps_usage_when_a_request_fails(
    engine: Engine,
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    budget = RequestBudget(1000, 60, 0)

    @asynccontextmanager
    async def request(service: object, thread_id: str) -> AsyncIterator[object]:
        yield runner.RunContext(budget=budget, thread_id=thread_id)

    monkeypatch.setattr(runner.KiranaService, "_request", request)
    service = runner._MeasuredService(settings, lambda: Session(engine))
    with pytest.raises(LLMRateLimitError):
        async with service._request("unit") as context:
            context.budget.charge(Usage(prompt_tokens=4, completion_tokens=2, model="groq/test"))
            raise LLMRateLimitError("private detail")
    assert service.budgets == [budget] and budget.tokens_used == 6


@pytest.mark.asyncio
async def test_missing_dataset_does_not_create_or_reset_a_database(
    tmp_path: Path,
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    create = MagicMock(side_effect=AssertionError("No database should be created"))
    monkeypatch.setattr(runner, "create_engine", create)
    with pytest.raises(FileNotFoundError, match="Scenario dataset not found"):
        await runner.run(
            "unit",
            dataset_path=tmp_path / "missing.jsonl",
            results_dir=tmp_path / "results",
            settings=settings,
        )
    create.assert_not_called()


@pytest.mark.asyncio
async def test_saved_trace_spans_approval_resumes_and_multiple_turns(
    tmp_path: Path, engine: Engine, settings: Settings, dataset: Path
) -> None:
    row = runner.load_scenarios(dataset)[0].model_dump(mode="json")
    row["messages"] *= 2
    row["expected"]["outbox_count"] = 2
    await asyncio.to_thread(dataset.write_text, json.dumps(row) + "\n", encoding="utf-8")

    class TracingService(FakeService):
        async def send(self, thread_id: str, text: str) -> RunResult:
            result = await super().send(thread_id, text)
            self.state.route_history = [
                Route(next=worker, reason="Requested task")
                for worker in ("extractor", "reconciler", "comms")
            ]
            return result

        async def resume(self, thread_id: str, decision: ApprovalDecision) -> RunResult:
            result = await super().resume(thread_id, decision)
            self.state.route_history.append(Route(next="FINISH", reason="Action handled"))
            return result

    outcome = await runner.run(
        "unit_trace",
        dataset_path=dataset,
        results_dir=tmp_path / "results",
        settings=settings,
        engine=engine,
        service=TracingService(engine, runner.load_scenarios(dataset)),
    )
    saved = json.loads(outcome.result_path.read_text())
    observed = saved["items"][row["id"]]["data"]["observation"]
    assert [route["next"] for route in observed["route_sequence"]] == [
        "extractor",
        "reconciler",
        "comms",
        "FINISH",
    ] * 2
    assert observed["answer"].splitlines() == ["", "The Rate is 5.", "The Rate is 5."]
