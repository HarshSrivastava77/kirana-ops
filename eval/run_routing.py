import argparse
import asyncio
import hashlib
import json
import logging
import sys
from datetime import date
from decimal import Decimal
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import Literal, get_args

from common import (
    RESULTS_DIR,
    ROOT,
    Interruption,
    ItemResult,
    ResultStore,
    RunFingerprint,
    RunSummary,
    add_cli_arguments,
    build_fingerprint,
    latency_ms,
    paced_evaluation,
)
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from kirana.agents import supervisor
from kirana.budget import RequestBudget
from kirana.config import Settings, get_settings
from kirana.domain.gstin import make_gstin
from kirana.domain.models import InvoiceData, LineItem, ReconIssue, ReconReport, Route
from kirana.domain.rates import load_rates
from kirana.domain.tax import compute_tax, money
from kirana.graph.state import KiranaState
from kirana.llm import LLMRateLimitError, Usage
from kirana.logging_setup import setup_logging

logger = logging.getLogger(__name__)
RouteName = Literal["extractor", "reconciler", "gst_qa", "comms", "FINISH"]
Language = Literal["en", "hinglish"]
StateHint = Literal[
    "files_uploaded_not_extracted", "invoices_extracted", "recon_done_with_issues", "any"
]
ROUTES: tuple[RouteName, ...] = get_args(RouteName)


class RoutingRow(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    lang: Language
    state_hint: StateHint
    expected_agent: RouteName


class RoutingMiss(BaseModel):
    id: str
    lang: Language
    expected_agent: RouteName
    predicted_agent: RouteName | None
    reason: str
    error: str | None


class RoutingMetrics(BaseModel):
    n: int
    accuracy: float | None
    accuracy_by_lang: dict[Language, float | None]
    confusion_matrix: dict[RouteName, dict[RouteName, int]]
    misses: list[RoutingMiss]


class RunOutcome(BaseModel):
    exit_code: Literal[0, 3]
    result_path: Path
    summary: RunSummary
    metrics: RoutingMetrics


class _ScoreData(BaseModel):
    lang: Language
    state_hint: StateHint
    expected_agent: RouteName
    route: Route | None


def load_rows(path: Path) -> list[RoutingRow]:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise FileNotFoundError(f"Routing dataset not found: {path}") from None
    rows: list[RoutingRow] = []
    seen: set[str] = set()
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = RoutingRow.model_validate_json(line)
        except ValidationError as error:
            problems = "; ".join(
                f"{'.'.join(map(str, problem['loc'])) or 'row'}: {problem['msg']}"
                for problem in error.errors(include_input=False, include_context=False)
            )
            raise ValueError(
                f"Invalid routing row at line {line_number} in {path}: {problems}"
            ) from None
        if row.id in seen:
            raise ValueError(f"Duplicate routing id at line {line_number} in {path}")
        seen.add(row.id)
        rows.append(row)
    if not rows:
        raise ValueError(f"Empty routing dataset: {path}")
    return rows


def _context_invoice() -> InvoiceData:
    rates = load_rates()
    if not rates:
        raise ValueError("Routing context requires at least one sourced GST rate")
    rate = rates[0]
    taxable = money(100)
    tax = compute_tax(taxable, rate.rate, intra_state=True)
    return InvoiceData(
        invoice_no="ROUTING-CONTEXT",
        invoice_date=date(2026, 1, 1),
        supplier_name="Routing Context Traders",
        supplier_gstin=make_gstin("07", "ABCDE1234F"),
        buyer_gstin=make_gstin("07", "PQRST1234U"),
        place_of_supply_state_code="07",
        line_items=[
            LineItem(
                description=rate.description,
                hsn=rate.hsn,
                qty=Decimal(1),
                unit_price=taxable,
                taxable_value=taxable,
                gst_rate=rate.rate,
            )
        ],
        taxable_total=taxable,
        cgst=tax.cgst,
        sgst=tax.sgst,
        igst=tax.igst,
        grand_total=money(taxable + tax.total_tax),
    )


def build_state(row: RoutingRow) -> KiranaState:
    state = KiranaState(
        messages=[HumanMessage(content=row.text)],
        lang=row.lang,
        uploaded_files=[],
        invoices=[],
        extraction_errors=[],
        recon_report=None,
        recon_explanation=None,
        qa_result=None,
        pending_action=None,
        action_result=None,
        step_count=0,
        route_history=[],
        finished_reason=None,
    )
    if row.state_hint == "any":
        return state
    # This path describes state only; the routing evaluation never opens a PDF.
    state["uploaded_files"] = ["routing-context.pdf"]
    if row.state_hint == "files_uploaded_not_extracted":
        return state
    invoice = _context_invoice()
    state["invoices"] = [invoice]
    if row.state_hint == "recon_done_with_issues":
        state["recon_report"] = ReconReport(
            checked_count=1,
            matched_count=0,
            issues=[
                ReconIssue(
                    type="missing_in_ledger",
                    invoice_no=invoice.invoice_no,
                    supplier_gstin=invoice.supplier_gstin,
                    details="Routing context: no matching ledger entry",
                    expected="Matching ledger entry",
                    found="No matching ledger entry",
                )
            ],
        )
    return state


def routing_metrics(items: list[ItemResult]) -> RoutingMetrics:
    matrix = {expected: {predicted: 0 for predicted in ROUTES} for expected in ROUTES}
    totals: dict[Language, int] = {"en": 0, "hinglish": 0}
    correct: dict[Language, int] = {"en": 0, "hinglish": 0}
    misses: list[RoutingMiss] = []
    for item in items:
        data = _ScoreData.model_validate(item.data)
        predicted = data.route.next if data.route else None
        totals[data.lang] += 1
        if predicted is not None:
            matrix[data.expected_agent][predicted] += 1
        if item.error is None and predicted == data.expected_agent:
            correct[data.lang] += 1
        else:
            misses.append(
                RoutingMiss(
                    id=item.id,
                    lang=data.lang,
                    expected_agent=data.expected_agent,
                    predicted_agent=predicted,
                    reason=data.route.reason if data.route else "Routing failed",
                    error=item.error,
                )
            )
    n = len(items)
    return RoutingMetrics(
        n=n,
        accuracy=sum(correct.values()) / n if n else None,
        accuracy_by_lang={
            lang: correct[lang] / total if total else None for lang, total in totals.items()
        },
        confusion_matrix=matrix,
        misses=misses,
    )


def _fingerprint(settings: Settings, dataset_path: Path) -> RunFingerprint:
    metadata = build_fingerprint(
        settings, [dataset_path, ROOT / "data" / "gst_rates.csv"]
    ).model_dump(exclude={"digest"})
    metadata["configuration"] = {**metadata["configuration"], "evaluation": "routing"}
    metadata["evaluator_hash"] = hashlib.sha256(
        metadata["evaluator_hash"].encode("utf-8") + Path(__file__).read_bytes()
    ).hexdigest()
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode("utf-8")).hexdigest()
    return RunFingerprint(digest=digest, **metadata)


def _usage(budget: RequestBudget, model: str) -> Usage:
    return Usage(
        prompt_tokens=sum(usage.prompt_tokens for usage in budget.usages),
        completion_tokens=sum(usage.completion_tokens for usage in budget.usages),
        model=model,
    )


@paced_evaluation
async def run(
    name: str,
    limit: int | None = None,
    pace: float = 0,
    *,
    dataset_path: Path = ROOT / "eval" / "routing.jsonl",
    results_dir: Path = RESULTS_DIR,
    settings: Settings | None = None,
) -> RunOutcome:
    if limit is not None and limit < 1:
        raise ValueError("Limit must be positive")
    if not isfinite(pace) or pace < 0:
        raise ValueError("Pace must be finite and nonnegative")
    rows = await asyncio.to_thread(load_rows, dataset_path)
    settings = settings or get_settings()
    signature = await asyncio.to_thread(_fingerprint, settings, dataset_path)
    store = ResultStore(name, fingerprint=signature, total_items=len(rows), results_dir=results_dir)
    store.save(metrics=routing_metrics(list(store.result.items.values())).model_dump(mode="json"))
    pending = [row for row in rows if not store.is_done(row.id)]
    exit_code: Literal[0, 3] = 0
    for index, row in enumerate(pending[:limit]):
        if index and pace:
            await asyncio.sleep(pace)
        state = await asyncio.to_thread(build_state, row)
        budget = RequestBudget(
            settings.graph_token_budget,
            settings.request_timeout_seconds,
            settings.llm_min_interval_seconds,
        )
        started = perf_counter()
        route: Route | None = None
        error_message = None
        try:
            route = await asyncio.wait_for(
                supervisor.decide(state, budget), timeout=settings.request_timeout_seconds
            )
        except LLMRateLimitError:
            store.record_interruption(
                Interruption(
                    item_id=row.id,
                    error="LLMRateLimitError",
                    latency_ms=latency_ms(perf_counter() - started, budget.throttle_seconds),
                    throttle_seconds=budget.throttle_seconds,
                    usage=_usage(budget, settings.router_model),
                )
            )
            exit_code = 3
            break
        except Exception as error:
            logger.exception("Routing evaluation item failed", extra={"node": "supervisor"})
            error_message = type(error).__name__
        item = ItemResult(
            id=row.id,
            latency_ms=latency_ms(perf_counter() - started, budget.throttle_seconds),
            throttle_seconds=budget.throttle_seconds,
            usage=_usage(budget, settings.router_model),
            error=error_message,
            retries_used=max(0, len(budget.usages) - 1),
            data=_ScoreData(
                lang=row.lang,
                state_hint=row.state_hint,
                expected_agent=row.expected_agent,
                route=route,
            ).model_dump(mode="json"),
        )
        metrics = routing_metrics([*store.result.items.values(), item])
        store.record(item, metrics=metrics.model_dump(mode="json"))
    return RunOutcome(
        exit_code=exit_code,
        result_path=store.path,
        summary=store.result.summary,
        metrics=RoutingMetrics.model_validate(store.result.metrics),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the first supervisor route")
    add_cli_arguments(parser)
    parser.add_argument("--dataset", type=Path, default=ROOT / "eval" / "routing.jsonl")
    args = parser.parse_args()
    setup_logging(get_settings().log_level)
    try:
        outcome = asyncio.run(
            run(args.name, limit=args.limit, pace=args.pace, dataset_path=args.dataset)
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    sys.stdout.write(outcome.model_dump_json(indent=2) + "\n")
    return outcome.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
