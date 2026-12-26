import argparse
import hashlib
import json
import re
from collections.abc import Awaitable, Callable, Sequence
from functools import wraps
from inspect import signature
from math import ceil, floor, isfinite
from pathlib import Path
from typing import ParamSpec, TypeVar

from pydantic import BaseModel, Field, JsonValue

from kirana.budget import model_call_pacing
from kirana.config import Settings, get_settings
from kirana.llm import Usage

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "eval" / "results"
P = ParamSpec("P")
T = TypeVar("T")


def paced_evaluation(function: Callable[P, Awaitable[T]]) -> Callable[P, Awaitable[T]]:
    parameters = signature(function)

    @wraps(function)
    async def wrapped(*args: P.args, **kwargs: P.kwargs) -> T:
        bound = parameters.bind(*args, **kwargs)
        bound.apply_defaults()
        settings = bound.arguments.get("settings") or get_settings()
        bound.arguments["settings"] = settings
        interval = max(settings.eval_min_interval_seconds, settings.llm_min_interval_seconds)
        with model_call_pacing(interval):
            return await function(*bound.args, **bound.kwargs)

    return wrapped


class RunFingerprint(BaseModel):
    digest: str
    configuration: dict[str, JsonValue]
    source_hash: str
    prompts_hash: str
    dataset_hash: str
    evaluator_hash: str


def _hash_files(paths: Sequence[Path], base: Path | None = None) -> str:
    entries = [
        (
            path.relative_to(base).as_posix() if base is not None else path.name,
            hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        for path in sorted(paths, key=lambda path: path.as_posix())
    ]
    return hashlib.sha256(json.dumps(entries, sort_keys=True).encode("utf-8")).hexdigest()


def build_fingerprint(
    settings: Settings,
    dataset_paths: Sequence[Path],
    *,
    source_dir: Path = ROOT / "src" / "kirana",
    prompts_path: Path = ROOT / "src" / "kirana" / "graph" / "prompts.py",
) -> RunFingerprint:
    relevant = {
        "llm_model",
        "router_model",
        "llm_timeout_seconds",
        "llm_max_attempts",
        "llm_min_interval_seconds",
        "eval_min_interval_seconds",
        "llm_prices_inr_per_million",
        "graph_token_budget",
        "request_timeout_seconds",
        "max_retries_extract",
        "max_steps",
    }
    metadata = dict(
        configuration=settings.model_dump(mode="json", include=relevant),
        source_hash=_hash_files(list(source_dir.rglob("*.py")), source_dir),
        prompts_hash=hashlib.sha256(prompts_path.read_bytes()).hexdigest(),
        dataset_hash=_hash_files(dataset_paths),
        evaluator_hash=_hash_files(
            [Path(__file__), Path(__file__).with_name("run_extraction.py")],
            Path(__file__).parent,
        ),
    )
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode("utf-8")).hexdigest()
    return RunFingerprint(digest=digest, **metadata)


def latency_ms(elapsed_seconds: float, throttle_seconds: float) -> float:
    return max(0.0, (elapsed_seconds - throttle_seconds) * 1000)


class ItemResult(BaseModel):
    id: str = Field(min_length=1)
    latency_ms: float = Field(ge=0, allow_inf_nan=False)
    throttle_seconds: float = Field(ge=0, allow_inf_nan=False)
    usage: Usage
    error: str | None
    retries_used: int = Field(ge=0)
    data: dict[str, JsonValue] = Field(default_factory=dict)


class Interruption(BaseModel):
    item_id: str
    error: str
    latency_ms: float = Field(ge=0, allow_inf_nan=False)
    throttle_seconds: float = Field(ge=0, allow_inf_nan=False)
    usage: Usage


class RunSummary(BaseModel):
    completed_items: int = 0
    total_items: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    error_count: int = 0
    rate_limit_stops: int = 0
    p50_ms: float | None = None
    p95_ms: float | None = None
    throttle_seconds: float = 0
    complete: bool = False


class RunResult(BaseModel):
    name: str
    fingerprint: RunFingerprint
    total_items: int = Field(ge=0)
    items: dict[str, ItemResult] = Field(default_factory=dict)
    interruptions: list[Interruption] = Field(default_factory=list)
    metrics: dict[str, JsonValue] = Field(default_factory=dict)
    summary: RunSummary = Field(default_factory=RunSummary)


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    low, high = floor(index), ceil(index)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


class ResultStore:
    def __init__(
        self,
        name: str,
        *,
        fingerprint: RunFingerprint,
        total_items: int,
        results_dir: Path = RESULTS_DIR,
    ) -> None:
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) is None:
            raise ValueError("Run name must contain only letters, digits, underscores or hyphens")
        self.path = results_dir / f"{name}.json"
        if self.path.exists():
            self.result = RunResult.model_validate_json(self.path.read_text(encoding="utf-8"))
            if (
                self.result.fingerprint != fingerprint
                or self.result.total_items != total_items
                or self.result.name != name
            ):
                raise ValueError("configuration changed; choose a new --name")
        else:
            self.result = RunResult(name=name, fingerprint=fingerprint, total_items=total_items)
            self.save()

    def is_done(self, item_id: str) -> bool:
        return item_id in self.result.items

    def record(self, item: ItemResult, *, metrics: dict[str, JsonValue] | None = None) -> None:
        if self.is_done(item.id):
            raise ValueError("Item already completed")
        if len(self.result.items) >= self.result.total_items:
            raise ValueError("Result count exceeds dataset size")
        self.result.items[item.id] = item
        self.save(metrics=metrics)

    def record_interruption(self, interruption: Interruption) -> None:
        self.result.interruptions.append(interruption)
        self.save()

    def save(self, *, metrics: dict[str, JsonValue] | None = None) -> None:
        if metrics is not None:
            self.result.metrics = metrics
        items = list(self.result.items.values())
        attempts = [*items, *self.result.interruptions]
        prompt = sum(attempt.usage.prompt_tokens for attempt in attempts)
        completion = sum(attempt.usage.completion_tokens for attempt in attempts)
        latencies = [item.latency_ms for item in items]
        self.result.summary = RunSummary(
            completed_items=len(items),
            total_items=self.result.total_items,
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
            error_count=sum(item.error is not None for item in items),
            rate_limit_stops=len(self.result.interruptions),
            p50_ms=_percentile(latencies, 0.5),
            p95_ms=_percentile(latencies, 0.95),
            throttle_seconds=sum(attempt.throttle_seconds for attempt in attempts),
            complete=len(items) == self.result.total_items,
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".json.tmp")
        temporary.write_text(
            self.result.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        temporary.replace(self.path)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("Must be positive")
    return parsed


def _nonnegative_float(value: str) -> float:
    parsed = float(value)
    if not isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("Must be finite and nonnegative")
    return parsed


def add_cli_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--name", required=True)
    parser.add_argument("--limit", type=_positive_int)
    parser.add_argument(
        "--pace",
        type=_nonnegative_float,
        default=0.0,
        metavar="SECONDS",
        help="Extra seconds between items; model-call spacing uses "
        "EVAL_MIN_INTERVAL_SECONDS (12 by default)",
    )
