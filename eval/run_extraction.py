import argparse
import asyncio
import logging
import sys
from decimal import Decimal
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import Literal

from common import (
    RESULTS_DIR,
    ROOT,
    Interruption,
    ItemResult,
    ResultStore,
    RunSummary,
    add_cli_arguments,
    build_fingerprint,
    latency_ms,
    paced_evaluation,
)
from pydantic import BaseModel, JsonValue

from kirana.agents.extractor import ExtractionResult, extract_invoice
from kirana.budget import RequestBudget
from kirana.config import Settings, get_settings
from kirana.domain.models import InvoiceData
from kirana.llm import LLMRateLimitError, Usage
from kirana.logging_setup import setup_logging

logger = logging.getLogger(__name__)
FIELDS = (
    "invoice_no",
    "invoice_date",
    "supplier_gstin",
    "buyer_gstin",
    "taxable_total",
    "cgst",
    "sgst",
    "igst",
    "grand_total",
)
MONEY_FIELDS = {"taxable_total", "cgst", "sgst", "igst", "grand_total"}


class TruthInvoice(InvoiceData):
    file_name: str
    layout: Literal["A", "B"]


class ExtractionMetrics(BaseModel):
    n: int
    field_accuracy: float | None
    exact_match_rate: float | None
    line_item_count_accuracy: float | None
    avg_retries: float | None
    field_accuracy_by_field: dict[str, float | None]


class RunOutcome(BaseModel):
    exit_code: Literal[0, 3]
    result_path: Path
    summary: RunSummary
    metrics: ExtractionMetrics


def score_invoice(expected: InvoiceData, predicted: InvoiceData | None) -> dict[str, JsonValue]:
    matches = {
        field: (
            abs(getattr(expected, field) - getattr(predicted, field)) <= Decimal("0.01")
            if predicted is not None and field in MONEY_FIELDS
            else predicted is not None and getattr(expected, field) == getattr(predicted, field)
        )
        for field in FIELDS
    }
    return {
        "field_matches": matches,
        "exact_match": all(matches.values()),
        "line_item_count_match": (
            predicted is not None and len(expected.line_items) == len(predicted.line_items)
        ),
    }


def _metrics(items: list[ItemResult]) -> ExtractionMetrics:
    n = len(items)
    correct = {field: 0 for field in FIELDS}
    for item in items:
        matches = item.data.get("field_matches", {})
        if not isinstance(matches, dict):
            raise ValueError("Saved extraction scores are invalid")
        for field in FIELDS:
            correct[field] += matches.get(field) is True
    return ExtractionMetrics(
        n=n,
        field_accuracy=sum(correct.values()) / (len(FIELDS) * n) if n else None,
        exact_match_rate=sum(item.data.get("exact_match") is True for item in items) / n
        if n
        else None,
        line_item_count_accuracy=sum(
            item.data.get("line_item_count_match") is True for item in items
        )
        / n
        if n
        else None,
        avg_retries=sum(item.retries_used for item in items) / n if n else None,
        field_accuracy_by_field={
            field: count / n if n else None for field, count in correct.items()
        },
    )


def _partial_usage(budget: RequestBudget, model: str) -> Usage:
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
    data_dir: Path = ROOT / "data",
    results_dir: Path = RESULTS_DIR,
    settings: Settings | None = None,
) -> RunOutcome:
    if limit is not None and limit < 1:
        raise ValueError("Limit must be positive")
    if not isfinite(pace) or pace < 0:
        raise ValueError("Pace must be finite and nonnegative")
    settings = settings or get_settings()
    truth_path = data_dir / "invoices_truth.jsonl"
    truth = [
        TruthInvoice.model_validate_json(line)
        for line in truth_path.read_text(encoding="utf-8").splitlines()
    ]
    if not truth or len({invoice.invoice_no for invoice in truth}) != len(truth):
        raise ValueError("Extraction truth must contain unique invoices")
    for invoice in truth:
        if Path(invoice.file_name).name != invoice.file_name or "\\" in invoice.file_name:
            raise ValueError("Invoice file name must not contain a path")
    paths = [data_dir / "invoices" / invoice.file_name for invoice in truth]
    signature = build_fingerprint(settings, [truth_path, *paths])
    store = ResultStore(
        name, fingerprint=signature, total_items=len(truth), results_dir=results_dir
    )
    store.save(metrics=_metrics(list(store.result.items.values())).model_dump(mode="json"))
    pending = [invoice for invoice in truth if not store.is_done(invoice.invoice_no)]
    exit_code: Literal[0, 3] = 0
    for index, invoice in enumerate(pending[:limit]):
        if index and pace:
            await asyncio.sleep(pace)
        budget = RequestBudget(
            settings.graph_token_budget,
            settings.request_timeout_seconds,
            settings.llm_min_interval_seconds,
        )
        started = perf_counter()
        try:
            result = await extract_invoice(data_dir / "invoices" / invoice.file_name, budget)
        except LLMRateLimitError:
            store.record_interruption(
                Interruption(
                    item_id=invoice.invoice_no,
                    error="LLMRateLimitError",
                    latency_ms=latency_ms(perf_counter() - started, budget.throttle_seconds),
                    throttle_seconds=budget.throttle_seconds,
                    usage=_partial_usage(budget, settings.llm_model),
                )
            )
            exit_code = 3
            break
        except Exception as error:
            logger.exception("Extraction evaluation item failed", extra={"node": "extractor"})
            result = ExtractionResult(
                invoice=None,
                retries_used=max(0, len(budget.usages) - 1),
                usage=_partial_usage(budget, settings.llm_model),
                error=type(error).__name__,
            )
        item = ItemResult(
            id=invoice.invoice_no,
            latency_ms=latency_ms(perf_counter() - started, budget.throttle_seconds),
            throttle_seconds=budget.throttle_seconds,
            usage=result.usage,
            error=result.error,
            retries_used=result.retries_used,
            data={
                **score_invoice(invoice, result.invoice),
                "invoice": result.invoice.model_dump(mode="json") if result.invoice else None,
            },
        )
        metrics = _metrics([*store.result.items.values(), item])
        store.record(item, metrics=metrics.model_dump(mode="json"))
    return RunOutcome(
        exit_code=exit_code,
        result_path=store.path,
        summary=store.result.summary,
        metrics=ExtractionMetrics.model_validate(store.result.metrics),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate GST invoice extraction")
    add_cli_arguments(parser)
    args = parser.parse_args()
    setup_logging(get_settings().log_level)
    outcome = asyncio.run(run(args.name, limit=args.limit, pace=args.pace))
    sys.stdout.write(outcome.model_dump_json(indent=2) + "\n")
    return outcome.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
