import importlib.util
import json
import os
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import Engine, create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from kirana.agents import reconciler
from kirana.agents.extractor import ExtractionResult
from kirana.budget import RequestBudget
from kirana.config import Settings
from kirana.db import repo
from kirana.db.schema import LedgerEntry
from kirana.db.seed import seed_database
from kirana.domain.models import InvoiceData, ReconIssue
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
recon_runner = load_eval_module("run_recon")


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


@pytest.fixture
def recon_database(
    tmp_path: Path, dataset: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[Engine, Path]]:
    engine = create_engine("sqlite+pysqlite:///:memory:")
    truth_path = tmp_path / "recon_truth.jsonl"
    issues = seed_database(engine, truth_path=truth_path)
    truth_path.write_text(
        "".join(
            issue.model_dump_json(exclude_none=True) + "\n"
            for issue in issues
            if issue.invoice_no in {"INV-1001", "INV-1002", "INV-1003"}
        ),
        encoding="utf-8",
        newline="\n",
    )
    factory = sessionmaker(bind=engine)
    monkeypatch.setattr(repo, "get_session_factory", lambda: factory)
    monkeypatch.setattr(reconciler, "get_settings", lambda: settings)
    yield engine, truth_path
    engine.dispose()


async def mocked_explanation(
    messages: list[object], model: str, *, budget: RequestBudget
) -> tuple[str, Usage]:
    usage = Usage(prompt_tokens=2, completion_tokens=1, model=model)
    budget.charge(usage)
    return "- Please check the reported difference.", usage


@pytest.fixture
def recon_calls(dataset: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[AsyncMock, AsyncMock]:
    async def extract(path: Path, budget: RequestBudget) -> ExtractionResult:
        result = prediction(path, dataset)
        budget.charge(result.usage)
        return result

    extracted = AsyncMock(side_effect=extract)
    explained = AsyncMock(side_effect=mocked_explanation)
    monkeypatch.setattr(recon_runner, "extract_invoice", extracted)
    monkeypatch.setattr(reconciler.llm, "chat", explained)
    return extracted, explained


def extraction_cache(
    dataset: Path,
    results_dir: Path,
    settings: Settings,
    name: str,
    count: int = 3,
) -> Path:
    rows = (dataset / "invoices_truth.jsonl").read_text().splitlines()
    paths = [
        dataset / "invoices_truth.jsonl",
        *(dataset / "invoices" / json.loads(row)["file_name"] for row in rows),
    ]
    store = common.ResultStore(
        name,
        fingerprint=common.build_fingerprint(settings, paths),
        total_items=3,
        results_dir=results_dir,
    )
    for row in rows[:count]:
        invoice = InvoiceData.model_validate_json(row)
        record = common.ItemResult(
            id=invoice.invoice_no,
            latency_ms=1,
            throttle_seconds=0,
            usage=Usage(prompt_tokens=10, completion_tokens=5, model=settings.llm_model),
            error=None,
            retries_used=0,
            data={
                **runner.score_invoice(invoice, invoice),
                "invoice": invoice.model_dump(mode="json"),
            },
        )
        metrics = runner._metrics([*store.result.items.values(), record])
        store.record(record, metrics=metrics.model_dump(mode="json"))
    return store.path


@pytest.mark.asyncio
async def test_recon_runner_extracts_and_scores_seeded_issues(
    tmp_path: Path,
    dataset: Path,
    settings: Settings,
    recon_database: tuple[Engine, Path],
    recon_calls: tuple[AsyncMock, AsyncMock],
) -> None:
    outcome = await recon_runner.run(
        "recon_unit",
        data_dir=dataset,
        truth_path=recon_database[1],
        results_dir=tmp_path / "results",
        settings=settings,
    )
    assert outcome.exit_code == 0 and outcome.summary.complete
    assert outcome.metrics.n == 3
    assert outcome.metrics.overall.true_positives == 2
    assert outcome.metrics.overall.precision == outcome.metrics.overall.recall == 1
    assert outcome.metrics.overall.f1 == 1
    assert outcome.metrics.per_issue_type["gstin_mismatch"].true_positives == 1
    assert outcome.metrics.per_issue_type["wrong_tax_slab"].true_positives == 1
    assert outcome.metrics.false_positives == []
    assert recon_calls[0].await_count == 3 and recon_calls[1].await_count == 2
    assert outcome.summary.total_tokens == 51
    assert b"\r" not in outcome.result_path.read_bytes()


@pytest.mark.asyncio
async def test_recon_reuses_latest_compatible_cache_and_extracts_missing_items(
    tmp_path: Path,
    dataset: Path,
    settings: Settings,
    recon_database: tuple[Engine, Path],
    recon_calls: tuple[AsyncMock, AsyncMock],
) -> None:
    results_dir = tmp_path / "results"
    older = extraction_cache(dataset, results_dir, settings, "extraction_old")
    newer = extraction_cache(dataset, results_dir, settings, "extraction_new", count=1)
    os.utime(older, (10, 10))
    os.utime(newer, (20, 20))
    outcome = await recon_runner.run(
        "recon_unit",
        data_dir=dataset,
        truth_path=recon_database[1],
        results_dir=results_dir,
        settings=settings,
    )
    assert recon_calls[0].await_count == 2
    assert outcome.summary.total_tokens == 36
    saved = common.RunResult.model_validate_json(outcome.result_path.read_text())
    assert saved.items["INV-1001"].data["extraction_run"] == "extraction_new"
    assert saved.items["INV-1001"].data["extraction_source"] == "cache"
    assert saved.items["INV-1002"].data["extraction_source"] == "extractor"


@pytest.mark.asyncio
async def test_recon_does_not_reuse_another_models_cache(
    tmp_path: Path,
    dataset: Path,
    settings: Settings,
    recon_database: tuple[Engine, Path],
    recon_calls: tuple[AsyncMock, AsyncMock],
) -> None:
    old = settings.model_copy(update={"llm_model": "groq/other-model"})
    extraction_cache(dataset, tmp_path / "results", old, "extraction_old")
    await recon_runner.run(
        "recon_unit",
        data_dir=dataset,
        truth_path=recon_database[1],
        results_dir=tmp_path / "results",
        settings=settings,
    )
    assert recon_calls[0].await_count == 3


@pytest.mark.asyncio
async def test_recon_limit_and_resume_skip_completed_invoices(
    tmp_path: Path,
    dataset: Path,
    settings: Settings,
    recon_database: tuple[Engine, Path],
    recon_calls: tuple[AsyncMock, AsyncMock],
) -> None:
    kwargs = dict(
        data_dir=dataset,
        truth_path=recon_database[1],
        results_dir=tmp_path / "results",
        settings=settings,
    )
    first = await recon_runner.run("recon_unit", limit=1, **kwargs)
    assert first.summary.completed_items == 1 and not first.summary.complete
    resumed = await recon_runner.run("recon_unit", **kwargs)
    assert resumed.summary.complete and recon_calls[0].await_count == 3
    assert len({call.args[0].name for call in recon_calls[0].await_args_list}) == 3


@pytest.mark.asyncio
async def test_recon_rate_limit_leaves_pending_item_and_saves_usage(
    tmp_path: Path,
    dataset: Path,
    settings: Settings,
    recon_database: tuple[Engine, Path],
    recon_calls: tuple[AsyncMock, AsyncMock],
) -> None:
    recon_calls[1].side_effect = LLMRateLimitError("rate limited")
    kwargs = dict(
        data_dir=dataset,
        truth_path=recon_database[1],
        results_dir=tmp_path / "results",
        settings=settings,
    )
    outcome = await recon_runner.run("recon_unit", **kwargs)
    assert outcome.exit_code == 3 and not outcome.summary.complete
    saved = common.RunResult.model_validate_json(outcome.result_path.read_text())
    assert list(saved.items) == ["INV-1001"]
    assert saved.interruptions[0].item_id == "INV-1002"
    assert saved.summary.total_tokens == 30
    recon_calls[1].side_effect = mocked_explanation
    resumed = await recon_runner.run("recon_unit", **kwargs)
    assert resumed.summary.complete and resumed.summary.total_tokens == 66


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", ["truth", "ledger"])
async def test_recon_resume_refuses_changed_inputs(
    tmp_path: Path,
    dataset: Path,
    settings: Settings,
    changed: str,
    recon_database: tuple[Engine, Path],
    recon_calls: tuple[AsyncMock, AsyncMock],
) -> None:
    kwargs = dict(
        data_dir=dataset,
        truth_path=recon_database[1],
        results_dir=tmp_path / "results",
        settings=settings,
    )
    first = await recon_runner.run("recon_unit", limit=1, **kwargs)
    original = first.result_path.read_bytes()
    if changed == "truth":
        text = recon_database[1].read_text()
        recon_database[1].write_text(text + "\n", encoding="utf-8", newline="\n")
    else:
        with Session(recon_database[0]) as session, session.begin():
            entry = session.scalars(select(LedgerEntry)).first()
            assert entry is not None
            entry.total += 1
    with pytest.raises(ValueError, match="configuration changed"):
        await recon_runner.run("recon_unit", **kwargs)
    assert first.result_path.read_bytes() == original
    assert recon_calls[0].await_count == 1


@pytest.mark.asyncio
async def test_recon_missing_truth_stops_before_extraction(
    tmp_path: Path,
    dataset: Path,
    settings: Settings,
    recon_database: tuple[Engine, Path],
    recon_calls: tuple[AsyncMock, AsyncMock],
) -> None:
    with pytest.raises(FileNotFoundError):
        await recon_runner.run(
            "recon_unit",
            data_dir=dataset,
            truth_path=tmp_path / "missing.jsonl",
            results_dir=tmp_path / "results",
            settings=settings,
        )
    recon_calls[0].assert_not_awaited()


@pytest.mark.parametrize("wrong_hsn", [False, True])
def test_recon_scores_false_positives_without_crediting_wrong_hsns(
    tmp_path: Path, recon_database: tuple[Engine, Path], wrong_hsn: bool
) -> None:
    expected = next(
        json.loads(line)
        for line in recon_database[1].read_text().splitlines()
        if json.loads(line)["type"] == "wrong_tax_slab"
    )
    detected = ReconIssue(
        type="wrong_tax_slab",
        invoice_no=expected["invoice_no"],
        supplier_gstin=expected["supplier_gstin"],
        details=f"HSN {'9999' if wrong_hsn else expected['hsn']} has a GST rate mismatch",
        expected=expected["expected"],
        found=expected["found"],
    )
    record = common.ItemResult(
        id=expected["invoice_no"],
        latency_ms=0,
        throttle_seconds=0,
        usage=Usage(prompt_tokens=0, completion_tokens=0, model="groq/test-model"),
        error=None,
        retries_used=0,
        data={
            "expected_issues": [expected],
            "detected_issues": [detected.model_dump(mode="json")] * (1 if wrong_hsn else 2),
        },
    )
    metrics = recon_runner.reconciliation_metrics([record])
    assert len(metrics.false_positives) == 1
    assert metrics.overall.false_positives == 1
    assert metrics.overall.true_positives == (0 if wrong_hsn else 1)
    assert metrics.overall.false_negatives == (1 if wrong_hsn else 0)


@pytest.mark.asyncio
async def test_recon_failed_extraction_counts_as_false_negative(
    tmp_path: Path,
    dataset: Path,
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    recon_database: tuple[Engine, Path],
    recon_calls: tuple[AsyncMock, AsyncMock],
) -> None:
    original = recon_calls[0].side_effect

    async def fail_one(path: Path, budget: RequestBudget) -> ExtractionResult:
        result = await original(path, budget)
        if path.stem == "INV-1002":
            return result.model_copy(update={"invoice": None, "error": "Extraction failed"})
        return result

    recon_calls[0].side_effect = fail_one
    outcome = await recon_runner.run(
        "recon_unit",
        data_dir=dataset,
        truth_path=recon_database[1],
        results_dir=tmp_path / "results",
        settings=settings,
    )
    assert outcome.metrics.overall.true_positives == 1
    assert outcome.metrics.overall.false_negatives == 1
    assert outcome.metrics.overall.recall == 0.5
    assert outcome.summary.error_count == 1


@pytest.mark.asyncio
async def test_recon_latency_excludes_throttle(
    tmp_path: Path,
    dataset: Path,
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    recon_database: tuple[Engine, Path],
    recon_calls: tuple[AsyncMock, AsyncMock],
) -> None:
    original = recon_calls[0].side_effect
    ticks = iter([10.0, 15.0])
    monkeypatch.setattr(recon_runner, "perf_counter", lambda: next(ticks))

    async def paced(path: Path, budget: RequestBudget) -> ExtractionResult:
        budget.throttle_seconds = 2
        return await original(path, budget)

    recon_calls[0].side_effect = paced
    outcome = await recon_runner.run(
        "recon_unit",
        limit=1,
        data_dir=dataset,
        truth_path=recon_database[1],
        results_dir=tmp_path / "results",
        settings=settings,
    )
    assert outcome.summary.p50_ms == 3000
