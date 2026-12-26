import argparse
import asyncio
import hashlib
import json
import logging
import re
import sys
from collections import Counter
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
    RunFingerprint,
    RunResult,
    RunSummary,
    add_cli_arguments,
    build_fingerprint,
    latency_ms,
    paced_evaluation,
)
from pydantic import BaseModel, ValidationError
from run_extraction import ExtractionMetrics, TruthInvoice

from kirana.agents.extractor import ExtractionResult, extract_invoice
from kirana.agents.reconciler import reconcile
from kirana.budget import RequestBudget
from kirana.config import Settings, get_settings
from kirana.db import repo
from kirana.db.seed import SeedIssue
from kirana.domain.models import InvoiceData, IssueType, ReconIssue, ReconReport
from kirana.llm import LLMRateLimitError, Usage
from kirana.logging_setup import setup_logging

logger = logging.getLogger(__name__)
ISSUE_TYPES: tuple[IssueType, ...] = (
    "missing_in_ledger",
    "amount_mismatch",
    "duplicate",
    "wrong_tax_slab",
    "gstin_mismatch",
)
IssueKey = tuple[str, str, IssueType, str | None]


class DetectionMetrics(BaseModel):
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float | None
    recall: float | None
    f1: float | None


class ReconciliationMetrics(BaseModel):
    n: int
    overall: DetectionMetrics
    per_issue_type: dict[IssueType, DetectionMetrics]
    false_positives: list[ReconIssue]


class RunOutcome(BaseModel):
    exit_code: Literal[0, 3]
    result_path: Path
    summary: RunSummary
    metrics: ReconciliationMetrics


class _IssueData(BaseModel):
    expected_issues: list[SeedIssue]
    detected_issues: list[ReconIssue]


def _issue_key(issue: SeedIssue | ReconIssue) -> IssueKey:
    hsn = None
    if issue.type == "wrong_tax_slab":
        if isinstance(issue, SeedIssue):
            hsn = issue.hsn
        else:
            match = re.search(r"\bHSN\s+([0-9]{4,8})\b", issue.details)
            hsn = match[1] if match else None
    return issue.invoice_no, issue.supplier_gstin, issue.type, hsn


def _detection_metrics(tp: int, fp: int, fn: int) -> DetectionMetrics:
    return DetectionMetrics(
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    )


def reconciliation_metrics(items: list[ItemResult]) -> ReconciliationMetrics:
    counts = {kind: [0, 0, 0] for kind in ISSUE_TYPES}
    false_positives: list[ReconIssue] = []
    for item in items:
        data = _IssueData.model_validate(item.data)
        remaining = Counter(_issue_key(issue) for issue in data.expected_issues)
        for detected in data.detected_issues:
            key = _issue_key(detected)
            if remaining[key]:
                counts[detected.type][0] += 1
                remaining[key] -= 1
            else:
                counts[detected.type][1] += 1
                false_positives.append(detected)
        for key, count in remaining.items():
            counts[key[2]][2] += count
    totals = [sum(values[index] for values in counts.values()) for index in range(3)]
    return ReconciliationMetrics(
        n=len(items),
        overall=_detection_metrics(*totals),
        per_issue_type={kind: _detection_metrics(*values) for kind, values in counts.items()},
        false_positives=false_positives,
    )


def _latest_extraction(
    results_dir: Path, signature: RunFingerprint, invoice_ids: set[str]
) -> tuple[Path, RunResult] | None:
    candidates = sorted(
        results_dir.glob("*.json"),
        key=lambda path: (path.stat().st_mtime_ns, path.name),
        reverse=True,
    )
    for path in candidates:
        try:
            result = RunResult.model_validate_json(path.read_text(encoding="utf-8"))
            ExtractionMetrics.model_validate(result.metrics)
        except (OSError, ValidationError):
            continue
        if (
            result.fingerprint == signature
            and result.total_items == len(invoice_ids)
            and set(result.items) <= invoice_ids
        ):
            return path, result
    return None


def _fingerprint(
    settings: Settings,
    dataset_paths: list[Path],
    invoices: list[TruthInvoice],
    cache: tuple[Path, RunResult] | None,
) -> RunFingerprint:
    ledger = [
        {
            "invoice_no": invoice.invoice_no,
            "entries": [
                entry.model_dump(mode="json")
                for entry in repo.find_ledger_entries_by_invoice_no(invoice.invoice_no)
            ],
        }
        for invoice in invoices
    ]
    ledger_hash = hashlib.sha256(json.dumps(ledger, sort_keys=True).encode("utf-8")).hexdigest()
    paths = [*dataset_paths, ROOT / "data" / "gst_rates.csv"]
    if cache is not None:
        paths.append(cache[0])
    metadata = build_fingerprint(settings, paths).model_dump(exclude={"digest"})
    metadata["configuration"] = {
        **metadata["configuration"],
        "evaluation": "reconciliation",
        "ledger_hash": ledger_hash,
        "extraction_run": cache[1].name if cache else None,
    }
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


def _cached_result(item: ItemResult, model: str) -> ExtractionResult:
    raw = item.data.get("invoice")
    invoice = InvoiceData.model_validate(raw) if raw is not None else None
    return ExtractionResult(
        invoice=invoice,
        retries_used=item.retries_used,
        usage=Usage(prompt_tokens=0, completion_tokens=0, model=model),
        error=item.error or ("Cached extraction failed" if invoice is None else None),
    )


@paced_evaluation
async def run(
    name: str,
    limit: int | None = None,
    pace: float = 0,
    *,
    data_dir: Path = ROOT / "data",
    truth_path: Path = ROOT / "eval" / "recon_truth.jsonl",
    results_dir: Path = RESULTS_DIR,
    settings: Settings | None = None,
) -> RunOutcome:
    if limit is not None and limit < 1:
        raise ValueError("Limit must be positive")
    if not isfinite(pace) or pace < 0:
        raise ValueError("Pace must be finite and nonnegative")
    settings = settings or get_settings()
    truth_text = await asyncio.to_thread(truth_path.read_text, encoding="utf-8")
    expected = [
        SeedIssue.model_validate_json(line) for line in truth_text.splitlines() if line.strip()
    ]
    invoice_truth = data_dir / "invoices_truth.jsonl"
    invoice_text = await asyncio.to_thread(invoice_truth.read_text, encoding="utf-8")
    invoices = [
        TruthInvoice.model_validate_json(line) for line in invoice_text.splitlines() if line.strip()
    ]
    identities = {invoice.invoice_no: invoice.supplier_gstin for invoice in invoices}
    if not invoices or len(identities) != len(invoices):
        raise ValueError("Extraction truth must contain unique invoices")
    for invoice in invoices:
        if Path(invoice.file_name).name != invoice.file_name or "\\" in invoice.file_name:
            raise ValueError("Invoice file name must not contain a path")
    if any(identities.get(issue.invoice_no) != issue.supplier_gstin for issue in expected):
        raise ValueError("Reconciliation truth references an unknown invoice or supplier")
    extraction_paths = [
        invoice_truth,
        *(data_dir / "invoices" / invoice.file_name for invoice in invoices),
    ]
    cache = _latest_extraction(
        results_dir, build_fingerprint(settings, extraction_paths), set(identities)
    )
    signature = _fingerprint(settings, [*extraction_paths, truth_path], invoices, cache)
    store = ResultStore(
        name, fingerprint=signature, total_items=len(invoices), results_dir=results_dir
    )
    store.save(
        metrics=reconciliation_metrics(list(store.result.items.values())).model_dump(mode="json")
    )
    pending = [invoice for invoice in invoices if not store.is_done(invoice.invoice_no)]
    exit_code: Literal[0, 3] = 0
    for index, invoice in enumerate(pending[:limit]):
        if index and pace:
            await asyncio.sleep(pace)
        budget = RequestBudget(
            settings.graph_token_budget,
            settings.request_timeout_seconds,
            settings.llm_min_interval_seconds,
        )
        cached = cache[1].items.get(invoice.invoice_no) if cache else None
        extracted: ExtractionResult | None = None
        report = ReconReport(issues=[], matched_count=0, checked_count=0)
        explanation = ""
        error_message = None
        started = perf_counter()
        try:
            if cached is not None:
                extracted = _cached_result(cached, settings.llm_model)
            else:
                extracted = await extract_invoice(data_dir / "invoices" / invoice.file_name, budget)
            if extracted.invoice is None or extracted.error is not None:
                error_message = extracted.error or "Extraction failed"
            else:
                report, explanation = await reconcile([extracted.invoice], budget)
        except LLMRateLimitError:
            store.record_interruption(
                Interruption(
                    item_id=invoice.invoice_no,
                    error="LLMRateLimitError",
                    latency_ms=latency_ms(perf_counter() - started, budget.throttle_seconds),
                    throttle_seconds=budget.throttle_seconds,
                    usage=_usage(budget, settings.llm_model),
                )
            )
            exit_code = 3
            break
        except Exception as error:
            logger.exception("Reconciliation evaluation item failed", extra={"node": "reconciler"})
            error_message = type(error).__name__
        item = ItemResult(
            id=invoice.invoice_no,
            latency_ms=latency_ms(perf_counter() - started, budget.throttle_seconds),
            throttle_seconds=budget.throttle_seconds,
            usage=_usage(budget, settings.llm_model),
            error=error_message,
            retries_used=extracted.retries_used if extracted else 0,
            data={
                "expected_issues": [
                    issue.model_dump(mode="json")
                    for issue in expected
                    if issue.invoice_no == invoice.invoice_no
                ],
                "detected_issues": [issue.model_dump(mode="json") for issue in report.issues],
                "report": report.model_dump(mode="json"),
                "explanation": explanation,
                "extraction_source": "cache" if cached is not None else "extractor",
                "extraction_run": cache[1].name if cached is not None and cache else None,
                "invoice": (
                    extracted.invoice.model_dump(mode="json")
                    if extracted is not None and extracted.invoice is not None
                    else None
                ),
            },
        )
        metrics = reconciliation_metrics([*store.result.items.values(), item])
        store.record(item, metrics=metrics.model_dump(mode="json"))
    return RunOutcome(
        exit_code=exit_code,
        result_path=store.path,
        summary=store.result.summary,
        metrics=ReconciliationMetrics.model_validate(store.result.metrics),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate ledger reconciliation")
    add_cli_arguments(parser)
    args = parser.parse_args()
    setup_logging(get_settings().log_level)
    outcome = asyncio.run(run(args.name, limit=args.limit, pace=args.pace))
    sys.stdout.write(outcome.model_dump_json(indent=2) + "\n")
    return outcome.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
