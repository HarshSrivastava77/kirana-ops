import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import get_args
from unittest.mock import AsyncMock, MagicMock

import pytest

from kirana import llm
from kirana.agents import supervisor
from kirana.budget import RequestBudget
from kirana.config import Settings
from kirana.domain.models import InvoiceData, Route
from kirana.llm import LLMRateLimitError, Usage

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "fixtures" / "routing.jsonl"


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
runner = load_module("run_routing")


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    config = Settings(_env_file=None, router_model="groq/test-router", groq_api_key="")
    monkeypatch.setattr(supervisor, "get_settings", lambda: config)
    monkeypatch.setattr(
        llm, "get_client", MagicMock(side_effect=AssertionError("Network forbidden"))
    )
    return config


@pytest.fixture
def structured(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    rows = runner.load_rows(FIXTURE)
    labels = {row.text: row.expected_agent for row in rows}

    async def predict(
        messages: list[llm.Message], schema: type[Route], model: str, *, budget: RequestBudget
    ) -> tuple[Route, Usage]:
        assert schema is Route and model == settings.router_model
        text = messages[-1].content.split("Latest user message:\n", 1)[1]
        usage = Usage(prompt_tokens=7, completion_tokens=3, model=model)
        budget.charge(usage)
        return Route(next=labels[text], reason="Mock route reason"), usage

    mocked = AsyncMock(side_effect=predict)
    monkeypatch.setattr(llm, "chat_json", mocked)
    return mocked


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n")


def test_schema_and_state_hints_use_graph_route_names() -> None:
    assert get_args(runner.RouteName) == get_args(Route.model_fields["next"].annotation)
    rows = runner.load_rows(FIXTURE)
    assert len(rows) == 5
    assert {row.lang for row in rows} == {"en", "hinglish"}
    for row in rows:
        state = runner.build_state(row)
        assert state["messages"][-1].content == row.text
        assert state["route_history"] == [] and state["step_count"] == 0
        assert state["pending_action"] is None
        if row.state_hint == "any":
            assert state["uploaded_files"] == [] and state["invoices"] == []
        elif row.state_hint == "files_uploaded_not_extracted":
            assert len(state["uploaded_files"]) == 1 and state["invoices"] == []
        else:
            invoice = state["invoices"][0]
            assert InvoiceData.model_validate_json(invoice.model_dump_json()) == invoice
            assert len(state["uploaded_files"]) == len(state["invoices"]) == 1
            if row.state_hint == "recon_done_with_issues":
                assert state["recon_report"].issues
            else:
                assert state["recon_report"] is None
    assert runner.build_state(rows[0])["invoices"] is not runner.build_state(rows[0])["invoices"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        {"expected_agent": "gstqa"},
        {"expected_agent": "finish"},
        {"state_hint": "ready"},
        {"lang": "de"},
        {"text": " "},
        {"text": 42},
        {"id": ""},
        {"extra": True},
        {"expected_agent": None},
    ],
)
async def test_invalid_rows_fail_before_calls_even_with_limit(
    tmp_path: Path, settings: Settings, structured: AsyncMock, change: dict[str, object]
) -> None:
    rows = [row.model_dump() for row in runner.load_rows(FIXTURE)]
    rows[-1].update(change)
    path = tmp_path / "invalid.jsonl"
    write_rows(path, rows)
    with pytest.raises(ValueError, match=r"Invalid routing row at line 5"):
        await runner.run(
            "unit", limit=1, dataset_path=path, results_dir=tmp_path / "results", settings=settings
        )
    structured.assert_not_awaited()
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("contents", ["not-json\n", "[]\n", "{}\n", "\n", ""])
def test_invalid_json_and_empty_dataset_are_clear(tmp_path: Path, contents: str) -> None:
    path = tmp_path / "invalid.jsonl"
    path.write_text(contents, encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="routing"):
        runner.load_rows(path)


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    rows = [row.model_dump() for row in runner.load_rows(FIXTURE)]
    rows[1]["id"] = rows[0]["id"]
    path = tmp_path / "duplicate.jsonl"
    write_rows(path, rows)
    with pytest.raises(ValueError, match="Duplicate routing id at line 2"):
        runner.load_rows(path)


@pytest.mark.asyncio
async def test_missing_dataset_stops_before_calls(
    tmp_path: Path, settings: Settings, structured: AsyncMock
) -> None:
    with pytest.raises(FileNotFoundError, match="Routing dataset not found"):
        await runner.run(
            "unit",
            dataset_path=tmp_path / "missing.jsonl",
            results_dir=tmp_path / "results",
            settings=settings,
        )
    structured.assert_not_awaited()
    assert not (tmp_path / "results").exists()


@pytest.mark.asyncio
async def test_metrics_include_misses_and_language_breakdown(
    tmp_path: Path, settings: Settings, structured: AsyncMock
) -> None:
    original = structured.side_effect

    async def miss_rate(*args: object, **kwargs: object) -> tuple[Route, Usage]:
        route, usage = await original(*args, **kwargs)
        if route.next == "gst_qa":
            route = Route(next="FINISH", reason="Mock missed rate intent")
        return route, usage

    structured.side_effect = miss_rate
    outcome = await runner.run(
        "unit", dataset_path=FIXTURE, results_dir=tmp_path / "results", settings=settings
    )
    assert outcome.metrics.n == 5 and outcome.metrics.accuracy == 4 / 5
    assert outcome.metrics.accuracy_by_lang == {"en": 2 / 3, "hinglish": 1}
    assert outcome.metrics.confusion_matrix["gst_qa"]["FINISH"] == 1
    assert outcome.metrics.confusion_matrix["extractor"]["extractor"] == 1
    miss = outcome.metrics.misses[0]
    assert miss.id == "unit-rate" and miss.reason == "Mock missed rate intent"
    assert miss.expected_agent == "gst_qa" and miss.predicted_agent == "FINISH"
    assert outcome.summary.complete and outcome.summary.total_tokens == 50
    assert b"\r" not in outcome.result_path.read_bytes()


@pytest.mark.asyncio
async def test_limit_resume_and_save_after_each_item(
    tmp_path: Path, settings: Settings, structured: AsyncMock
) -> None:
    kwargs = dict(dataset_path=FIXTURE, results_dir=tmp_path / "results", settings=settings)
    first = await runner.run("unit", limit=1, **kwargs)
    assert not first.summary.complete and structured.await_count == 1
    before = json.loads(first.result_path.read_text(encoding="utf-8"))
    assert list(before["items"]) == ["unit-read"]
    original = structured.side_effect

    async def check_saved(*args: object, **kwargs: object) -> tuple[Route, Usage]:
        saved = json.loads(first.result_path.read_text(encoding="utf-8"))
        assert len(saved["items"]) == structured.await_count - 1
        return await original(*args, **kwargs)

    structured.side_effect = check_saved
    last = await runner.run("unit", **kwargs)
    assert last.summary.complete and last.metrics.accuracy == 1 and structured.await_count == 5
    structured.reset_mock()
    await runner.run("unit", **kwargs)
    structured.assert_not_awaited()


@pytest.mark.asyncio
async def test_supervisor_rules_are_applied(
    tmp_path: Path, settings: Settings, structured: AsyncMock
) -> None:
    structured.side_effect = None
    structured.return_value = (
        Route(next="comms", reason="Proposed too early"),
        Usage(prompt_tokens=0, completion_tokens=0, model=settings.router_model),
    )
    outcome = await runner.run(
        "unit", limit=1, dataset_path=FIXTURE, results_dir=tmp_path / "results", settings=settings
    )
    assert outcome.metrics.accuracy == 1
    saved = json.loads(outcome.result_path.read_text(encoding="utf-8"))
    assert saved["items"]["unit-read"]["data"]["route"]["reason"].startswith("Override:")


@pytest.mark.asyncio
async def test_rate_limit_stops_cleanly_and_resume_retries_pending_item(
    tmp_path: Path, settings: Settings, structured: AsyncMock
) -> None:
    original = structured.side_effect

    async def limited(*args: object, **kwargs: object) -> tuple[Route, Usage]:
        result = await original(*args, **kwargs)
        if structured.await_count == 2:
            raise LLMRateLimitError("private provider response")
        return result

    structured.side_effect = limited
    kwargs = dict(dataset_path=FIXTURE, results_dir=tmp_path / "results", settings=settings)
    first = await runner.run("unit", **kwargs)
    assert first.exit_code == 3 and first.summary.completed_items == 1
    assert first.summary.total_tokens == 20 and structured.await_count == 2
    saved = json.loads(first.result_path.read_text(encoding="utf-8"))
    assert saved["interruptions"][0]["item_id"] == "unit-match"
    assert "unit-match" not in saved["items"]
    assert "private provider response" not in first.result_path.read_text()
    structured.side_effect = original
    last = await runner.run("unit", **kwargs)
    assert last.exit_code == 0 and last.summary.complete and structured.await_count == 6
    assert last.summary.total_tokens == 60


@pytest.mark.asyncio
async def test_failures_count_as_misses_without_inventing_a_route(
    tmp_path: Path, settings: Settings, structured: AsyncMock
) -> None:
    structured.side_effect = RuntimeError("private response")
    outcome = await runner.run(
        "unit", limit=1, dataset_path=FIXTURE, results_dir=tmp_path / "results", settings=settings
    )
    assert outcome.metrics.accuracy == 0 and outcome.summary.error_count == 1
    assert outcome.metrics.misses[0].predicted_agent is None
    assert outcome.metrics.misses[0].error == "RuntimeError"
    assert sum(sum(row.values()) for row in outcome.metrics.confusion_matrix.values()) == 0
    assert "private response" not in outcome.result_path.read_text()


@pytest.mark.asyncio
async def test_latency_excludes_throttle_and_pacing_is_between_items(
    tmp_path: Path, settings: Settings, structured: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    ticks = iter([10.0, 15.0, 20.0, 25.0])
    monkeypatch.setattr(runner, "perf_counter", lambda: next(ticks))
    sleep = AsyncMock()
    monkeypatch.setattr(runner.asyncio, "sleep", sleep)
    original = structured.side_effect

    async def throttled(*args: object, **kwargs: object) -> tuple[Route, Usage]:
        kwargs["budget"].throttle_seconds = 2
        return await original(*args, **kwargs)

    structured.side_effect = throttled
    outcome = await runner.run(
        "unit",
        limit=2,
        pace=0.5,
        dataset_path=FIXTURE,
        results_dir=tmp_path / "results",
        settings=settings,
    )
    assert outcome.summary.p50_ms == 3000 and outcome.summary.throttle_seconds == 4
    sleep.assert_awaited_once_with(0.5)


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", ["dataset", "router", "evaluator"])
async def test_changed_fingerprint_refuses_resume_without_overwriting(
    tmp_path: Path,
    settings: Settings,
    structured: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
    changed: str,
) -> None:
    path = tmp_path / "routing.jsonl"
    path.write_text(FIXTURE.read_text(), encoding="utf-8", newline="\n")
    kwargs = dict(dataset_path=path, results_dir=tmp_path / "results", settings=settings)
    outcome = await runner.run("unit", limit=1, **kwargs)
    before = outcome.result_path.read_bytes()
    if changed == "router":
        settings.router_model = "groq/other-router"
    elif changed == "evaluator":
        source = tmp_path / "evaluator.py"
        source.write_text("VERSION = 2\n", encoding="utf-8", newline="\n")
        monkeypatch.setattr(runner, "__file__", str(source))
    else:
        rows = [row.model_dump() for row in runner.load_rows(path)]
        rows[0]["text"] = "A changed request"
        write_rows(path, rows)
    with pytest.raises(ValueError, match="configuration changed; choose a new --name"):
        await runner.run("unit", **kwargs)
    assert outcome.result_path.read_bytes() == before and structured.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("options", [{"limit": 0}, {"pace": -1}, {"pace": float("nan")}])
async def test_invalid_options_stop_before_calls(
    tmp_path: Path, settings: Settings, structured: AsyncMock, options: dict[str, object]
) -> None:
    with pytest.raises(ValueError):
        await runner.run(
            "unit",
            dataset_path=FIXTURE,
            results_dir=tmp_path / "results",
            settings=settings,
            **options,
        )
    structured.assert_not_awaited()
