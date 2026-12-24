import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import AsyncMock

import pytest

from kirana.agents.extractor import ExtractionResult
from kirana.config import Settings
from kirana.domain.models import InvoiceData
from kirana.llm import LLMRateLimitError, Usage

ROOT = Path(__file__).resolve().parents[1]


def load_eval_module(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "eval" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


common = load_eval_module("common")
runner = load_eval_module("run_extraction")


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        llm_model="groq/test-model",
        router_model="groq/test-router",
        groq_api_key="private-test-key",
        session_secret="private-session-key",
    )


@pytest.fixture
def fingerprint_inputs(tmp_path: Path) -> tuple[Path, Path, list[Path]]:
    source = tmp_path / "src"
    source.mkdir()
    (source / "logic.py").write_text("VALUE = 1\n", encoding="utf-8")
    prompt = source / "prompts.py"
    prompt.write_text("PROMPT = 'read'\n", encoding="utf-8")
    dataset = tmp_path / "truth.jsonl"
    dataset.write_text('{"id":"one"}\n', encoding="utf-8", newline="\n")
    return source, prompt, [dataset]


def fingerprint(settings: Settings, inputs: tuple[Path, Path, list[Path]]) -> object:
    source, prompt, dataset = inputs
    return common.build_fingerprint(settings, dataset, source_dir=source, prompts_path=prompt)


def item(item_id: str, latency: float = 100.0) -> object:
    return common.ItemResult(
        id=item_id,
        latency_ms=latency,
        throttle_seconds=0.5,
        usage=Usage(prompt_tokens=10, completion_tokens=5, model="groq/test-model"),
        error=None,
        retries_used=0,
        data={},
    )


def test_result_store_saves_each_item_and_resumes(
    tmp_path: Path, settings: Settings, fingerprint_inputs: tuple[Path, Path, list[Path]]
) -> None:
    signature = fingerprint(settings, fingerprint_inputs)
    store = common.ResultStore(
        "unit_run", fingerprint=signature, total_items=2, results_dir=tmp_path / "results"
    )
    store.record(item("one"))
    saved = common.RunResult.model_validate_json(store.path.read_text(encoding="utf-8"))
    assert list(saved.items) == ["one"]
    assert not saved.summary.complete
    assert b"\r" not in store.path.read_bytes()
    resumed = common.ResultStore(
        "unit_run", fingerprint=signature, total_items=2, results_dir=tmp_path / "results"
    )
    assert resumed.is_done("one") and not resumed.is_done("two")
    resumed.record(item("two", 300.0))
    assert resumed.result.summary.complete
    assert resumed.result.summary.p50_ms == 200.0
    assert resumed.result.summary.p95_ms == 290.0
    assert resumed.result.summary.prompt_tokens == 20
    assert resumed.result.summary.completion_tokens == 10
    assert resumed.result.summary.total_tokens == 30
    with pytest.raises(ValueError):
        resumed.record(item("one"))


@pytest.mark.parametrize("changed", ["model", "router", "limits", "source", "prompt", "dataset"])
def test_changed_fingerprint_refuses_resume_without_overwriting(
    tmp_path: Path,
    settings: Settings,
    fingerprint_inputs: tuple[Path, Path, list[Path]],
    changed: str,
) -> None:
    signature = fingerprint(settings, fingerprint_inputs)
    store = common.ResultStore(
        "unit_run", fingerprint=signature, total_items=1, results_dir=tmp_path / "results"
    )
    store.record(item("one"))
    before = store.path.read_bytes()
    source, prompt, dataset = fingerprint_inputs
    if changed == "model":
        settings.llm_model = "groq/other"
    elif changed == "router":
        settings.router_model = "groq/other"
    elif changed == "limits":
        settings.max_retries_extract += 1
    elif changed == "source":
        (source / "logic.py").write_text("VALUE = 2\n", encoding="utf-8")
    elif changed == "prompt":
        prompt.write_text("PROMPT = 'changed'\n", encoding="utf-8")
    else:
        dataset[0].write_text('{"id":"two"}\n', encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="configuration changed; choose a new --name"):
        common.ResultStore(
            "unit_run",
            fingerprint=fingerprint(settings, fingerprint_inputs),
            total_items=1,
            results_dir=tmp_path / "results",
        )
    assert store.path.read_bytes() == before


def test_fingerprint_excludes_secrets(
    settings: Settings, fingerprint_inputs: tuple[Path, Path, list[Path]]
) -> None:
    original = fingerprint(settings, fingerprint_inputs)
    assert "private-test-key" not in original.model_dump_json()
    assert "private-session-key" not in original.model_dump_json()
    changed = settings.model_copy(update={"groq_api_key": "another-key"})
    assert fingerprint(changed, fingerprint_inputs) == original


@pytest.mark.parametrize("name", ["../escape", "a/b", "a\\b", "", ".hidden"])
def test_result_store_rejects_path_tricks(
    tmp_path: Path,
    settings: Settings,
    fingerprint_inputs: tuple[Path, Path, list[Path]],
    name: str,
) -> None:
    with pytest.raises(ValueError):
        common.ResultStore(
            name,
            fingerprint=fingerprint(settings, fingerprint_inputs),
            total_items=1,
            results_dir=tmp_path / "results",
        )


def test_latency_excludes_throttle() -> None:
    assert common.latency_ms(5.0, 2.0) == 3000.0
    assert common.latency_ms(1.0, 2.0) == 0.0


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    destination = tmp_path / "data"
    (destination / "invoices").mkdir(parents=True)
    rows = (ROOT / "data" / "invoices_truth.jsonl").read_text().splitlines()[:3]
    (destination / "invoices_truth.jsonl").write_text(
        "\n".join(rows) + "\n", encoding="utf-8", newline="\n"
    )
    for row in rows:
        name = json.loads(row)["file_name"]
        shutil.copyfile(ROOT / "data" / "invoices" / name, destination / "invoices" / name)
    return destination


def prediction(path: Path, dataset: Path, retries: int = 0) -> ExtractionResult:
    rows = (dataset / "invoices_truth.jsonl").read_text().splitlines()
    invoice = next(
        InvoiceData.model_validate_json(row)
        for row in rows
        if json.loads(row)["file_name"] == path.name
    )
    return ExtractionResult(
        invoice=invoice,
        retries_used=retries,
        error=None,
        usage=Usage(prompt_tokens=10, completion_tokens=5, model="groq/test-model"),
    )


@pytest.mark.asyncio
async def test_extraction_limit_and_resume_skip_completed_items(
    tmp_path: Path, dataset: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    mocked = AsyncMock(side_effect=lambda path, budget: prediction(path, dataset))
    monkeypatch.setattr(runner, "extract_invoice", mocked)
    kwargs = dict(data_dir=dataset, results_dir=tmp_path / "results", settings=settings)
    first = await runner.run("unit_run", limit=1, **kwargs)
    assert not first.summary.complete and mocked.await_count == 1
    second = await runner.run("unit_run", limit=1, **kwargs)
    assert not second.summary.complete and mocked.await_count == 2
    last = await runner.run("unit_run", **kwargs)
    assert last.exit_code == 0 and last.summary.complete
    assert mocked.await_count == 3
    assert len({call.args[0].name for call in mocked.await_args_list}) == 3
    assert last.metrics.field_accuracy == 1.0
    saved = common.RunResult.model_validate_json(last.result_path.read_text())
    assert saved.items["INV-1001"].data["invoice"]["invoice_no"] == "INV-1001"


@pytest.mark.asyncio
async def test_rate_limit_saves_partial_usage_and_leaves_item_pending(
    tmp_path: Path, dataset: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    async def limited(path: Path, budget: object) -> ExtractionResult:
        nonlocal calls
        calls += 1
        if calls == 2:
            budget.charge(Usage(prompt_tokens=4, completion_tokens=2, model=settings.llm_model))
            raise LLMRateLimitError("rate limit")
        return prediction(path, dataset)

    monkeypatch.setattr(runner, "extract_invoice", limited)
    outcome = await runner.run(
        "unit_run", data_dir=dataset, results_dir=tmp_path / "results", settings=settings
    )
    assert outcome.exit_code == 3 and not outcome.summary.complete
    saved = common.RunResult.model_validate_json(outcome.result_path.read_text())
    assert list(saved.items) == ["INV-1001"]
    assert saved.interruptions[0].item_id == "INV-1002"
    assert saved.summary.total_tokens == 21
    mocked = AsyncMock(side_effect=lambda path, budget: prediction(path, dataset))
    monkeypatch.setattr(runner, "extract_invoice", mocked)
    resumed = await runner.run(
        "unit_run", data_dir=dataset, results_dir=tmp_path / "results", settings=settings
    )
    assert resumed.summary.complete and mocked.await_count == 2
    assert resumed.summary.total_tokens == 51


@pytest.mark.asyncio
async def test_extraction_latency_removes_budget_throttle(
    tmp_path: Path, dataset: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    ticks = iter([10.0, 15.0])
    monkeypatch.setattr(runner, "perf_counter", lambda: next(ticks))

    async def paced(path: Path, budget: object) -> ExtractionResult:
        budget.throttle_seconds = 2.0
        return prediction(path, dataset)

    monkeypatch.setattr(runner, "extract_invoice", paced)
    outcome = await runner.run(
        "unit_run",
        limit=1,
        data_dir=dataset,
        results_dir=tmp_path / "results",
        settings=settings,
    )
    assert outcome.summary.p50_ms == 3000.0


def test_scoring_money_tolerance_and_failed_prediction(dataset: Path) -> None:
    expected = prediction(dataset / "invoices" / "INV-1001.pdf", dataset).invoice
    assert expected is not None
    from decimal import Decimal

    near = expected.model_copy(update={"grand_total": expected.grand_total + Decimal("0.01")})
    far = expected.model_copy(update={"grand_total": expected.grand_total + Decimal("0.02")})
    assert runner.score_invoice(expected, near)["exact_match"] is True
    assert runner.score_invoice(expected, far)["field_matches"]["grand_total"] is False
    failed = runner.score_invoice(expected, None)
    assert failed["exact_match"] is False and failed["line_item_count_match"] is False
    assert not any(failed["field_matches"].values())


@pytest.mark.asyncio
async def test_failed_extractions_count_in_accuracy_denominator(
    tmp_path: Path, dataset: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    good = prediction(dataset / "invoices" / "INV-1001.pdf", dataset, retries=2)
    bad = ExtractionResult(invoice=None, retries_used=0, usage=good.usage, error="Invalid invoice")
    monkeypatch.setattr(runner, "extract_invoice", AsyncMock(side_effect=[good, bad]))
    outcome = await runner.run(
        "unit_run",
        limit=2,
        data_dir=dataset,
        results_dir=tmp_path / "results",
        settings=settings,
    )
    assert outcome.metrics.field_accuracy == 0.5
    assert outcome.metrics.exact_match_rate == 0.5
    assert outcome.metrics.line_item_count_accuracy == 0.5
    assert outcome.metrics.avg_retries == 1.0
    assert outcome.summary.error_count == 1
