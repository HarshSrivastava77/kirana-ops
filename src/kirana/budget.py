from __future__ import annotations

import asyncio
from math import isfinite
from time import monotonic
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kirana.llm import Usage


class BudgetExceeded(RuntimeError):
    pass


class DeadlineExceeded(RuntimeError):
    pass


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
        if self.tokens_used >= self.token_budget:
            raise BudgetExceeded("Request token budget exhausted")
        now = monotonic()
        delay = (
            max(0.0, self.min_interval_s - (now - self._last_reserved))
            if self._last_reserved is not None
            else 0.0
        )
        if now + delay >= self._deadline:
            raise DeadlineExceeded("Request deadline exceeded")
        if delay:
            started = monotonic()
            try:
                await asyncio.sleep(delay)
            finally:
                self.throttle_seconds += monotonic() - started
        if self.remaining_seconds <= 0:
            raise DeadlineExceeded("Request deadline exceeded")
        self._last_reserved = monotonic()

    def charge(self, usage: Usage) -> None:
        self.usages.append(usage)
        self.tokens_used += usage.prompt_tokens + usage.completion_tokens
        if self.tokens_used > self.token_budget:
            raise BudgetExceeded("Request token budget exceeded")
        if self.remaining_seconds <= 0:
            raise DeadlineExceeded("Request deadline exceeded")
