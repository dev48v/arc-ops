"""A retry BUDGET is not a retry COUNT, and the difference is a system property.

``max_retries=3`` is a per-call limit. It bounds what one call does and says
nothing whatsoever about what the fleet does, because the quantity the
dependency feels is the *sum* over callers. N callers with ``max_retries=3``
offer up to ``4N`` requests, and 4N is a number nobody chose: it fell out of a
per-call setting multiplied by a client count that changes when someone
autoscales.

A budget is expressed as a fraction of *successful* traffic instead -- the shape
Google SRE and the Envoy ``retry_budget`` both use. Retries are funded by
successes: each success mints ``ratio`` tokens, each retry spends one. Two
consequences follow, and both are measurable:

* the fleet-wide ceiling becomes ``(1 + ratio) * N`` regardless of client count
  and regardless of ``max_retries``;
* during a **total** outage there are no successes, so the budget drains to
  zero and retries stop *by construction*. A retry count cannot do this: with no
  successes at all it still permits three retries per call, forever.

That second one is the whole reason a budget is not a nicer spelling of a count.
``min_tokens`` is the deliberate hole in it: a small floor so that a service with
genuinely low traffic can still retry at all, which is also exactly the knob that
lets a little amplification back in. It is a parameter here, never a constant.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class BudgetDecision:
    allowed: bool
    tokens_before: float
    tokens_after: float
    reason: str


class Budget:
    """Interface. ``allow_retry`` spends, ``on_success`` funds."""

    name = "budget"

    def allow_retry(self) -> BudgetDecision:  # pragma: no cover - interface
        raise NotImplementedError

    def on_success(self, count: int = 1) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def ceiling(self, offered_per_tick: float, max_retries: int) -> float:
        """The most this configuration can ever offer per tick, per unit load."""
        raise NotImplementedError  # pragma: no cover - interface


@dataclass
class NoBudget(Budget):
    """THE CONTROL. Every retry the per-call limit permits is permitted.

    Selectable from ``config.yaml`` on purpose (``use: none``), in the same
    spirit as L0 ``unsafe`` store: the repo will happily show you the
    amplification, because that is the only way the budget is proved to be
    doing something.
    """

    name: str = "none"
    granted: int = 0
    denied: int = 0

    def allow_retry(self) -> BudgetDecision:
        self.granted += 1
        return BudgetDecision(True, float("inf"), float("inf"), "no budget configured")

    def on_success(self, count: int = 1) -> None:
        return None

    def ceiling(self, offered_per_tick: float, max_retries: int) -> float:
        # The per-call limit is the ONLY limit, so it multiplies the fleet.
        return offered_per_tick * (1 + max_retries)


@dataclass
class TokenBucketBudget(Budget):
    """Retries funded by successes. The SRE / Envoy shape.

    ``ratio`` is the fraction of successful traffic that may be spent on
    retries: 0.1 means at most one retry per ten successes. ``min_tokens`` is the
    floor the bucket is initialised to and never refills above when idle, so a
    low-traffic caller is not locked out of retrying entirely.
    """

    ratio: float
    min_tokens: float = 10.0
    burst: Optional[float] = None
    name: str = "token_bucket"
    tokens: float = field(init=False)
    granted: int = 0
    denied: int = 0
    minted: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.ratio < 1.0:
            raise ValueError("budget_ratio is a fraction of successful traffic, below 1")
        if self.min_tokens < 0:
            raise ValueError("min_tokens cannot be negative")
        self.tokens = float(self.min_tokens)

    @property
    def cap(self) -> float:
        return float(self.burst) if self.burst is not None else max(self.min_tokens, 1.0) * 10.0

    def allow_retry(self) -> BudgetDecision:
        before = self.tokens
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            self.granted += 1
            return BudgetDecision(True, before, self.tokens, "spent one token")
        self.denied += 1
        return BudgetDecision(False, before, self.tokens, "budget exhausted -- fail fast")

    def on_success(self, count: int = 1) -> None:
        minted = self.ratio * count
        self.minted += minted
        self.tokens = min(self.cap, self.tokens + minted)

    def ceiling(self, offered_per_tick: float, max_retries: int) -> float:
        """``(1 + ratio) * load``. ``max_retries`` does not appear, which is the point."""
        return offered_per_tick * (1.0 + self.ratio)


@dataclass
class RetryCountOnly(Budget):
    """A per-call limit dressed up as a budget, to make the confusion explicit.

    Behaviourally identical to :class:`NoBudget`; it exists so a table can put
    "max_retries=3" and "budget_ratio=0.1" side by side with the SAME per-call
    limit and different fleet ceilings, which is the claim this level makes.
    """

    max_retries: int = 3
    name: str = "count_only"
    granted: int = 0
    denied: int = 0

    def allow_retry(self) -> BudgetDecision:
        self.granted += 1
        return BudgetDecision(True, float("inf"), float("inf"), "per-call limit only")

    def on_success(self, count: int = 1) -> None:
        return None

    def ceiling(self, offered_per_tick: float, max_retries: int) -> float:
        return offered_per_tick * (1 + max_retries)


BUDGETS = {
    "token_bucket": TokenBucketBudget,
    "count_only": RetryCountOnly,
    "none": NoBudget,
}


def total_outage_retries(budget: Budget, calls: int, max_retries: int) -> dict[str, int]:
    """Nothing succeeds, ever. How many retries does each policy still allow?

    This is the measurement that separates the two ideas. It is not a simulation
    of anything subtle: the dependency returns a retryable error to every single
    attempt, so no success is ever recorded, so no token is ever minted.
    """
    allowed = 0
    for _ in range(calls):
        for _attempt in range(max_retries):
            if budget.allow_retry().allowed:
                allowed += 1
            else:
                break
    return {
        "calls": calls,
        "max_retries": max_retries,
        "retries_allowed": allowed,
        "per_call_limit_would_allow": calls * max_retries,
        "attempts_total": calls + allowed,
    }
