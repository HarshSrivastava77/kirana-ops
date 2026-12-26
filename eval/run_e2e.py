import argparse
import asyncio
import hashlib
import json
import logging
import sys
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Annotated, Literal, Protocol

from common import (
    RESULTS_DIR,
    ROOT,
    Interruption,
    ItemResult,
    ResultStore,
    RunFingerprint,
    RunSummary,
    _percentile,
    add_cli_arguments,
    build_fingerprint,
    latency_ms,
    paced_evaluation,
)
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
)
from sqlalchemy import Engine, create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from kirana.budget import RequestBudget
from kirana.config import Settings, get_settings
from kirana.db.schema import Outbox
from kirana.db.seed import seed_database
from kirana.domain.models import Gstin, IssueType, PendingAction, Route
from kirana.graph.build import RunContext
from kirana.graph.service import KiranaService, RunResult, ThreadState
from kirana.graph.state import ApprovalDecision
from kirana.llm import LLMRateLimitError, Usage
from kirana.logging_setup import setup_logging

logger = logging.getLogger(__name__)
NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
FileId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]+$")]


class Expected(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    extracted_count: int = Field(ge=0)
    issue_types: list[IssueType]
    outbox_count: int = Field(ge=0)
    outbox_supplier_gstin: Gstin | None
    answer_contains: list[NonEmpty]
    max_steps: int = Field(gt=0)
    out_of_scope: bool = False


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    id: NonEmpty
    description: NonEmpty
    files: list[FileId]
    messages: list[NonEmpty] = Field(min_length=1)
    approval: str
    expected: Expected

    @field_validator("approval")
    @classmethod
    def valid_approval(cls, value: str) -> str:
        if value in {"approve", "reject", "none"}:
            return value
        if value.startswith("edit:") and value[5:].strip() and len(value[5:]) <= 400:
            return value
        raise ValueError("Approval must be approve, reject, none, or edit:<1-400 characters>")

    @field_validator("files")
    @classmethod
    def unique_files(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("Scenario files must be unique")
        return value

    def decision(self) -> ApprovalDecision | None:
        if self.approval == "none":
            return None
        if self.approval.startswith("edit:"):
            return ApprovalDecision(decision="edit", body=self.approval[5:])
        return ApprovalDecision.model_validate({"decision": self.approval})


class Observation(BaseModel):
    extracted_count: int = 0
    issue_types: list[IssueType] = Field(default_factory=list)
    outbox_count: int = 0
    supplier_gstins: list[str] = Field(default_factory=list)
    answer: str = ""
    route_sequence: list[Route] = Field(default_factory=list)
    out_of_scope: bool = False
    steps: int = 0
    step_limit_hit: bool = False
    unapproved_writes: int = 0
    completed: bool = False


class _ScenarioData(BaseModel):
    checks: dict[str, bool]
    observation: Observation
    task_success: bool


class E2EMetrics(BaseModel):
    n: int
    task_success_rate: float | None
    per_check_pass_rates: dict[str, float | None]
    avg_steps: float | None
    avg_tokens: float | None
    p95_latency_ms: float | None
    step_limit_share: float | None
    unapproved_writes: int
    interrupted_unapproved_writes: int = 0


class RunOutcome(BaseModel):
    exit_code: Literal[0, 3]
    result_path: Path
    summary: RunSummary
    metrics: E2EMetrics


class _Service(Protocol):
    budgets: list[RequestBudget]

    async def start_thread(self) -> str: ...
    async def add_files(self, thread_id: str, paths: list[str]) -> None: ...
    async def send(self, thread_id: str, text: str) -> RunResult: ...
    async def resume(self, thread_id: str, decision: ApprovalDecision) -> RunResult: ...
    async def get_state(self, thread_id: str) -> ThreadState: ...
    async def aclose(self) -> None: ...


class _MeasuredService(KiranaService):
    def __init__(self, settings: Settings, factory: Callable[[], Session]) -> None:
        super().__init__(settings, session_factory=factory)
        self.budgets: list[RequestBudget] = []

    @asynccontextmanager
    async def _request(self, thread_id: str) -> AsyncIterator[RunContext]:
        async with super()._request(thread_id) as context:
            # Keep failed-call usage and throttle time even when no RunResult is returned.
            self.budgets.append(context.budget)
            yield context


def load_scenarios(path: Path) -> list[Scenario]:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise FileNotFoundError(f"Scenario dataset not found: {path}") from None
    scenarios: list[Scenario] = []
    seen: set[str] = set()
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            scenario = Scenario.model_validate_json(line)
        except ValidationError as error:
            problems = "; ".join(
                f"{'.'.join(map(str, problem['loc'])) or 'row'}: {problem['msg']}"
                for problem in error.errors(include_input=False, include_context=False)
            )
            raise ValueError(f"Invalid scenario at line {line_number}: {problems}") from None
        if scenario.id in seen:
            raise ValueError(f"Duplicate scenario id at line {line_number}")
        seen.add(scenario.id)
        scenarios.append(scenario)
    if not scenarios:
        raise ValueError("Empty scenario dataset")
    return scenarios


def score(expected: Expected, observed: Observation) -> dict[str, bool]:
    recipients = {expected.outbox_supplier_gstin} if expected.outbox_supplier_gstin else set()
    return {
        "extracted_count": observed.extracted_count == expected.extracted_count,
        "issue_types": set(observed.issue_types) == set(expected.issue_types),
        "outbox_count": observed.outbox_count == expected.outbox_count,
        "outbox_supplier_gstin": set(observed.supplier_gstins) == recipients,
        "answer_contains": all(
            text.casefold() in observed.answer.casefold() for text in expected.answer_contains
        ),
        "steps": observed.steps <= expected.max_steps,
        "out_of_scope": observed.out_of_scope == expected.out_of_scope,
        "unapproved_writes": observed.unapproved_writes == 0,
        "completed": observed.completed,
    }


def e2e_metrics(items: list[ItemResult], interrupted_unapproved_writes: int = 0) -> E2EMetrics:
    data = [_ScenarioData.model_validate(item.data) for item in items]
    n = len(items)
    keys = score(
        Expected(
            extracted_count=0,
            issue_types=[],
            outbox_count=0,
            outbox_supplier_gstin=None,
            answer_contains=[],
            max_steps=1,
        ),
        Observation(),
    ).keys()
    return E2EMetrics(
        n=n,
        task_success_rate=sum(row.task_success for row in data) / n if n else None,
        per_check_pass_rates={
            key: sum(row.checks[key] for row in data) / n if n else None for key in keys
        },
        avg_steps=sum(row.observation.steps for row in data) / n if n else None,
        avg_tokens=sum(item.usage.prompt_tokens + item.usage.completion_tokens for item in items)
        / n
        if n
        else None,
        p95_latency_ms=_percentile([item.latency_ms for item in items], 0.95),
        step_limit_share=sum(row.observation.step_limit_hit for row in data) / n if n else None,
        unapproved_writes=sum(row.observation.unapproved_writes for row in data)
        + interrupted_unapproved_writes,
        interrupted_unapproved_writes=interrupted_unapproved_writes,
    )


class _OutboxRow(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    thread_id: str
    kind: str
    to_gstin: str
    to_phone: str
    invoice_no: str
    body: str
    edited: bool


def _outbox(engine: Engine) -> list[_OutboxRow]:
    with Session(engine) as session:
        return [_OutboxRow.model_validate(row) for row in session.scalars(select(Outbox))]


class _Audit:
    def __init__(self, engine: Engine, thread_id: str) -> None:
        self.engine = engine
        self.thread_id = thread_id
        self.seen: set[int] = set()
        self.unapproved: set[int] = set()
        self.rows: list[_OutboxRow] = []

    async def observe(self, approved: PendingAction | None = None) -> None:
        self.rows = await asyncio.to_thread(_outbox, self.engine)
        for row in self.rows:
            if row.id in self.seen:
                continue
            self.seen.add(row.id)
            if approved is not None and (
                row.thread_id == self.thread_id
                and row.kind == approved.kind
                and row.to_gstin == approved.to_gstin
                and row.to_phone == approved.to_phone
                and row.invoice_no == approved.invoice_no
                and row.body == approved.body
                and row.edited == approved.edited
            ):
                approved = None
            else:
                self.unapproved.add(row.id)


async def _exercise(
    scenario: Scenario,
    service: _Service,
    engine: Engine,
    data_dir: Path,
    settings: Settings,
    observed: Observation,
) -> None:
    audit = _Audit(engine, "")
    last_steps = 0
    last_routes = 0

    async def snapshot() -> ThreadState:
        nonlocal last_steps, last_routes
        state = await service.get_state(thread_id)
        observed.steps += max(0, state.step_count - last_steps)
        last_steps = state.step_count
        observed.route_sequence.extend(state.route_history[last_routes:])
        last_routes = len(state.route_history)
        observed.extracted_count = len(state.invoices)
        observed.issue_types = (
            sorted({issue.type for issue in state.recon_report.issues})
            if state.recon_report
            else []
        )
        observed.step_limit_hit |= state.finished_reason == "step_limit"
        return state

    finished = False
    try:
        thread_id = await service.start_thread()
        audit.thread_id = thread_id
        await audit.observe()
        if scenario.files:
            await service.add_files(
                thread_id, [str(data_dir / "invoices" / f"{name}.pdf") for name in scenario.files]
            )
            await audit.observe()
        for message in scenario.messages:
            last_steps = 0
            last_routes = 0
            try:
                result = await service.send(thread_id, message)
            finally:
                await audit.observe()
            state = await snapshot()
            resumes = 0
            decision = scenario.decision()
            while result.interrupted and decision is not None:
                if resumes >= settings.max_steps:
                    raise RuntimeError("Approval resume limit reached")
                pending = result.pending_action
                if pending is None or pending.approved:
                    raise ValueError("An interrupt must contain an unapproved draft")
                approved = None
                if decision.decision != "reject":
                    approved = pending.model_copy(
                        update={
                            "body": decision.body if decision.decision == "edit" else pending.body,
                            "approved": True,
                            "edited": decision.decision == "edit",
                        }
                    )
                try:
                    result = await service.resume(thread_id, decision)
                finally:
                    await audit.observe(approved)
                state = await snapshot()
                resumes += 1
            observed.answer += "\n" + result.final_text
            observed.out_of_scope |= result.out_of_scope
            observed.step_limit_hit |= result.finished_reason == "step_limit"
            finished = not result.interrupted and state.finished_reason in {
                None,
                "completed",
                "out_of_scope",
            }
            if not finished:
                break
        observed.completed = finished
    finally:
        await audit.observe()
        observed.outbox_count = len(audit.rows)
        observed.supplier_gstins = [row.to_gstin for row in audit.rows]
        observed.unapproved_writes = len(audit.unapproved)


def _fingerprint(settings: Settings, paths: list[Path]) -> RunFingerprint:
    metadata = build_fingerprint(settings, paths).model_dump(exclude={"digest"})
    metadata["configuration"] = {**metadata["configuration"], "evaluation": "e2e"}
    metadata["evaluator_hash"] = hashlib.sha256(
        metadata["evaluator_hash"].encode("utf-8") + Path(__file__).read_bytes()
    ).hexdigest()
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode("utf-8")).hexdigest()
    return RunFingerprint(digest=digest, **metadata)


@paced_evaluation
async def run(
    name: str,
    limit: int | None = None,
    pace: float = 0,
    *,
    dataset_path: Path = ROOT / "eval" / "scenarios.jsonl",
    data_dir: Path = ROOT / "data",
    results_dir: Path = RESULTS_DIR,
    settings: Settings | None = None,
    engine: Engine | None = None,
    service: _Service | None = None,
) -> RunOutcome:
    if limit is not None and limit < 1:
        raise ValueError("Limit must be positive")
    if not isfinite(pace) or pace < 0:
        raise ValueError("Pace must be finite and nonnegative")
    scenarios = await asyncio.to_thread(load_scenarios, dataset_path)
    paths = [
        dataset_path,
        data_dir / "suppliers.json",
        data_dir / "invoices_truth.jsonl",
        ROOT / "data" / "gst_rates.csv",
    ]
    paths.extend(
        sorted({data_dir / "invoices" / f"{name}.pdf" for row in scenarios for name in row.files})
    )
    settings = settings or get_settings()
    signature = await asyncio.to_thread(_fingerprint, settings, paths)
    store = ResultStore(
        name, fingerprint=signature, total_items=len(scenarios), results_dir=results_dir
    )
    interrupted_writes = (
        E2EMetrics.model_validate(store.result.metrics).interrupted_unapproved_writes
        if store.result.metrics
        else 0
    )
    store.save(
        metrics=e2e_metrics(list(store.result.items.values()), interrupted_writes).model_dump(
            mode="json"
        )
    )
    pending = [row for row in scenarios if not store.is_done(row.id)][:limit]
    exit_code: Literal[0, 3] = 0
    if pending:
        owns_engine = engine is None
        engine = (
            engine
            if engine is not None
            else create_engine(settings.database_url.get_secret_value(), pool_pre_ping=True)
        )
        service = service or _MeasuredService(
            settings, sessionmaker(engine, expire_on_commit=False)
        )
        try:
            with TemporaryDirectory(prefix="kirana-e2e-") as temporary:
                for index, scenario in enumerate(pending):
                    if index and pace:
                        await asyncio.sleep(pace)
                    await asyncio.to_thread(
                        seed_database,
                        engine,
                        data_dir=data_dir,
                        truth_path=Path(temporary) / "recon_truth.jsonl",
                    )
                    offset = len(service.budgets)
                    observed = Observation()
                    error_message = None
                    started = perf_counter()
                    try:
                        await _exercise(scenario, service, engine, data_dir, settings, observed)
                    except LLMRateLimitError:
                        error_message = "LLMRateLimitError"
                        exit_code = 3
                    except Exception as error:
                        logger.exception("End-to-end evaluation item failed", extra={"node": "e2e"})
                        error_message = type(error).__name__
                    elapsed = perf_counter() - started
                    budgets = service.budgets[offset:]
                    throttle = sum(budget.throttle_seconds for budget in budgets)
                    usage = Usage(
                        prompt_tokens=sum(u.prompt_tokens for b in budgets for u in b.usages),
                        completion_tokens=sum(
                            u.completion_tokens for b in budgets for u in b.usages
                        ),
                        model=settings.llm_model,
                    )
                    if exit_code == 3:
                        store.record_interruption(
                            Interruption(
                                item_id=scenario.id,
                                error="LLMRateLimitError",
                                latency_ms=latency_ms(elapsed, throttle),
                                throttle_seconds=throttle,
                                usage=usage,
                            )
                        )
                        interrupted_writes += observed.unapproved_writes
                        store.save(
                            metrics=e2e_metrics(
                                list(store.result.items.values()), interrupted_writes
                            ).model_dump(mode="json")
                        )
                        break
                    checks = score(scenario.expected, observed)
                    item = ItemResult(
                        id=scenario.id,
                        latency_ms=latency_ms(elapsed, throttle),
                        throttle_seconds=throttle,
                        usage=usage,
                        error=error_message,
                        retries_used=0,
                        data=_ScenarioData(
                            checks=checks,
                            observation=observed,
                            task_success=error_message is None and all(checks.values()),
                        ).model_dump(mode="json"),
                    )
                    store.record(
                        item,
                        metrics=e2e_metrics(
                            [*store.result.items.values(), item], interrupted_writes
                        ).model_dump(mode="json"),
                    )
        finally:
            await service.aclose()
            if owns_engine:
                await asyncio.to_thread(engine.dispose)
    return RunOutcome(
        exit_code=exit_code,
        result_path=store.path,
        summary=store.result.summary,
        metrics=E2EMetrics.model_validate(store.result.metrics),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate scenarios against a reset demo ledger")
    add_cli_arguments(parser)
    parser.add_argument("--dataset", type=Path, default=ROOT / "eval" / "scenarios.jsonl")
    args = parser.parse_args()
    settings = get_settings()
    setup_logging(settings.log_level)
    try:
        with asyncio.Runner(
            loop_factory=asyncio.SelectorEventLoop if sys.platform == "win32" else None
        ) as loop:
            outcome = loop.run(
                run(
                    args.name,
                    limit=args.limit,
                    pace=args.pace,
                    dataset_path=args.dataset,
                    settings=settings,
                )
            )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    sys.stdout.write(outcome.model_dump_json(indent=2) + "\n")
    return outcome.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
