from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from math import isfinite
from time import monotonic
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kirana.llm import Usage


class BudgetExceeded(RuntimeError):
    pass


class DeadlineExceeded(RuntimeError):
    pass


class _CallPacer:
    def __init__(self, interval: float) -> None:
        self.interval = interval
        self.last_started: float | None = None


_evaluation_pacer: ContextVar[_CallPacer | None] = ContextVar("evaluation_pacer", default=None)


@contextmanager
def model_call_pacing(interval: float) -> Iterator[None]:
    if not isfinite(interval) or interval < 0:
        raise ValueError("Model-call interval must be finite and nonnegative")
    token = _evaluation_pacer.set(_CallPacer(interval))
    try:
        yield
    finally:
        _evaluation_pacer.reset(token)


class RequestBudget:
    def __init__(self, token_budget: int, deadline_s: float, min_interval_s: float) -> None:
        if token_budget <= 0:
            raise ValueError("Token budget must be positive")
        if not isfinite(deadline_s) or deadline_s <= 0:
            raise ValueError("Deadline must be finite and positive")
        if not isfinite(min_interval_s) or min_interval_s < 0:
            raise ValueError("Pacing interval must be finite and nonnegative")
        self.token_budget = token_budget
        self.min_interval_s = min_interval_s
        self.tokens_used = 0
        self.throttle_seconds = 0.0
        self.usages: list[Usage] = []
        self._deadline = monotonic() + deadline_s
        self._last_reserved: float | None = None

    @property
    def remaining_seconds(self) -> float:
        return max(0.0, self._deadline - monotonic())

    async def reserve(self) -> None:
        pacer = _evaluation_pacer.get()
        while True:
            if self.tokens_used >= self.token_budget:
                raise BudgetExceeded("Request token budget exhausted")
            now = monotonic()
            earliest = max(
                now,
                self._last_reserved + self.min_interval_s
                if self._last_reserved is not None
                else now,
                pacer.last_started + pacer.interval
                if pacer is not None and pacer.last_started is not None
                else now,
            )
            if earliest >= self._deadline:
                raise DeadlineExceeded("Request deadline exceeded")
            delay = earliest - now
            if not delay:
                # No await between checking and reserving: concurrent tasks recheck after sleeping.
                self._last_reserved = now
                if pacer is not None:
                    pacer.last_started = now
                return
            started = monotonic()
            try:
                await asyncio.sleep(delay)
            finally:
                self.throttle_seconds += monotonic() - started

    def charge(self, usage: Usage) -> None:
        self.usages.append(usage)
        self.tokens_used += usage.prompt_tokens + usage.completion_tokens
        if self.tokens_used > self.token_budget:
            raise BudgetExceeded("Request token budget exceeded")
        if self.remaining_seconds <= 0:
            raise DeadlineExceeded("Request deadline exceeded")
