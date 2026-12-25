import argparse
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

from common import RESULTS_DIR, RunResult
from pydantic import BaseModel, ValidationError
from run_e2e import E2EMetrics
from run_extraction import ExtractionMetrics
from run_recon import ReconciliationMetrics
from run_routing import RoutingMetrics

METRICS: dict[str, type[BaseModel]] = {
    "extraction": ExtractionMetrics,
    "reconciliation": ReconciliationMetrics,
    "routing": RoutingMetrics,
    "e2e": E2EMetrics,
}


class TableRun(BaseModel):
    kind: str
    result: RunResult
    modified_ns: int
    date: str
    model: str
    metrics: str


def _cell(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("|", "&#124;")
        .replace("\r", " ")
        .replace("\n", " ")
    )


def _load(path: Path) -> TableRun | None:
    try:
        result = RunResult.model_validate_json(path.read_text(encoding="utf-8"))
        if (
            "smoke" in result.name.casefold()
            or "smoke" in path.stem.casefold()
            or not result.summary.complete
            or not result.total_items
            or len(result.items) != result.total_items
            or result.summary.completed_items != result.total_items
            or result.summary.total_items != result.total_items
            or result.name != path.stem
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", result.name) is None
        ):
            return None
        configuration = result.fingerprint.configuration
        kind = configuration.get("evaluation")
        if kind is None and "field_accuracy" in result.metrics:
            kind = "extraction"
        if not isinstance(kind, str) or kind not in METRICS:
            return None
        metrics = METRICS[kind].model_validate(result.metrics).model_dump(mode="json")
        if metrics.pop("n") != result.total_items:
            return None
        metrics.pop("misses", None)
        metrics.pop("false_positives", None)
        keys = ["router_model"] if kind == "routing" else ["llm_model"]
        if kind in {"reconciliation", "e2e"}:
            keys.append("router_model")
        models = list(
            dict.fromkeys(value for key in keys if isinstance(value := configuration.get(key), str))
        )
        stamp = path.stat()
        return TableRun(
            kind=kind,
            result=result,
            modified_ns=stamp.st_mtime_ns,
            date=datetime.fromtimestamp(stamp.st_mtime, UTC).date().isoformat(),
            model=", ".join(models) or "—",
            metrics=json.dumps(metrics, ensure_ascii=False, sort_keys=True),
        )
    except (OSError, ValueError, ValidationError):
        return None


def build_table(results_dir: Path = RESULTS_DIR) -> Path:
    latest: dict[str, TableRun] = {}
    for path in sorted(results_dir.glob("*.json")):
        candidate = _load(path)
        if candidate is not None and (
            candidate.kind not in latest
            or (candidate.modified_ns, candidate.result.name)
            > (latest[candidate.kind].modified_ns, latest[candidate.kind].result.name)
        ):
            latest[candidate.kind] = candidate
    lines = [
        "# Evaluation results",
        "",
        "Latest complete, non-smoke run per evaluation type. Dates use the saved file's UTC "
        "modification date.",
        "",
        "| Evaluation | Run | n | Metrics | Date (UTC) | Model |",
        "| --- | --- | ---: | --- | --- | --- |",
    ]
    for kind in METRICS:
        if kind in latest:
            row = latest[kind]
            lines.append(
                "| "
                + " | ".join(
                    map(
                        _cell,
                        [
                            row.kind,
                            row.result.name,
                            str(row.result.total_items),
                            row.metrics,
                            row.date,
                            row.model,
                        ],
                    )
                )
                + " |"
            )
    if not latest:
        lines.extend(["", "No complete non-smoke evaluation runs found."])
    results_dir.mkdir(parents=True, exist_ok=True)
    output = results_dir / "TABLE.md"
    temporary = results_dir / "TABLE.md.tmp"
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    temporary.replace(output)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a table from saved evaluation results")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    sys.stdout.write(str(build_table(args.results_dir)) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
