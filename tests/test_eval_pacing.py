import argparse
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from kirana import budget as budget_module
from kirana.budget import DeadlineExceeded, RequestBudget
from kirana.config import Settings

ROOT = Path(__file__).resolve().parents[1]


def load_common() -> ModuleType:
    if "common" in sys.modules:
        return sys.modules["common"]
    spec = importlib.util.spec_from_file_location("common", ROOT / "eval" / "common.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["common"] = module
    spec.loader.exec_module(module)
    return module


common = load_common()


class Clock:
    def __init__(self) -> None:
        self.now = 100.0
        self.sleeps: list[float] = []

    async def sleep(self, delay: float) -> None:
        self.sleeps.append(delay)
        self.now += delay


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(budget_module, "monotonic", lambda: clock.now)
    monkeypatch.setattr(budget_module.asyncio, "sleep", clock.sleep)
    return clock


def test_eval_default_is_twelve_seconds_and_item_pace_is_separate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(_env_file=None)
    assert settings.eval_min_interval_seconds == 12
    parser = argparse.ArgumentParser()
    common.add_cli_arguments(parser)
    assert parser.parse_args(["--name", "unit"]).pace == 0
    assert parser.parse_args(["--name", "unit", "--pace", "2"]).pace == 2
    monkeypatch.setenv("EVAL_MIN_INTERVAL_SECONDS", "18")
    assert Settings(_env_file=None).eval_min_interval_seconds == 18


@pytest.mark.asyncio
async def test_eval_default_spans_new_budgets_and_counts_throttle(clock: Clock) -> None:
    @common.paced_evaluation
    async def workload(settings: Settings | None = None) -> list[RequestBudget]:
        budgets = []
        for _ in range(3):
            budget = RequestBudget(1000, 120, 0)
            await budget.reserve()
            budgets.append(budget)
        return budgets

    budgets = await workload(settings=Settings(_env_file=None))
    assert clock.sleeps == [12, 12]
    assert [budget.throttle_seconds for budget in budgets] == [0, 12, 12]
    await RequestBudget(1000, 120, 0).reserve()
    assert clock.sleeps == [12, 12]


@pytest.mark.asyncio
async def test_eval_retry_and_new_item_use_the_same_pacer(clock: Clock) -> None:
    @common.paced_evaluation
    async def workload(settings: Settings | None = None) -> None:
        first = RequestBudget(1000, 120, 0)
        await first.reserve()
        clock.now += 2
        await first.reserve()
        await RequestBudget(1000, 120, 0).reserve()

    await workload(settings=Settings(_env_file=None))
    assert clock.sleeps == [10, 12]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "eval_interval,llm_interval,expected", [(18, 0, 18), (12, 20, 20), (0, 0, 0)]
)
async def test_eval_pacing_respects_configured_intervals(
    clock: Clock,
    eval_interval: int,
    llm_interval: int,
    expected: int,
) -> None:
    @common.paced_evaluation
    async def workload(settings: Settings | None = None) -> None:
        await RequestBudget(1000, 120, 0).reserve()
        await RequestBudget(1000, 120, 0).reserve()

    await workload(
        settings=Settings(
            _env_file=None,
            eval_min_interval_seconds=eval_interval,
            llm_min_interval_seconds=llm_interval,
        )
    )
    assert clock.sleeps == ([expected] if expected else [])


@pytest.mark.asyncio
async def test_eval_pacing_preserves_deadlines_and_restores_context(clock: Clock) -> None:
    @common.paced_evaluation
    async def workload(settings: Settings | None = None) -> None:
        await RequestBudget(1000, 120, 0).reserve()
        await RequestBudget(1000, 5, 0).reserve()

    with pytest.raises(DeadlineExceeded):
        await workload(settings=Settings(_env_file=None))
    await RequestBudget(1000, 120, 0).reserve()
    assert clock.sleeps == []


def test_eval_interval_changes_fingerprint(tmp_path: Path) -> None:
    path = tmp_path / "unit.jsonl"
    path.write_text("{}\n", encoding="utf-8", newline="\n")
    first = Settings(_env_file=None, eval_min_interval_seconds=12)
    second = first.model_copy(update={"eval_min_interval_seconds": 18})
    assert common.build_fingerprint(first, [path]) != common.build_fingerprint(second, [path])
