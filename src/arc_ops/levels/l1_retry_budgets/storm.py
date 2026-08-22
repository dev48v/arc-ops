"""The retry storm, simulated tick by tick so the amplification is a number.

The shape being reproduced here is **metastable failure**: a system that stays
down after the thing that knocked it over has gone away. It needs three
ingredients and nothing else, and every one of them is ordinary:

1. a dependency with finite capacity;
2. a trigger that briefly reduces that capacity;
3. clients that retry what failed.

The retries generated during the dip arrive *after* the dip, on top of the
ordinary new traffic, so the offered load exceeds capacity again -- which
generates more retries, which exceed capacity again. The original cause is gone
and the outage continues, sustained entirely by the recovery attempts.

The number that makes this concrete is not the amplification factor, which is
modest. It is ``collateral_retried``: requests that **first arrived after the
dependency was already healthy** and were failed anyway. Those requests had
nothing whatsoever to do with the incident. They are the difference between a
ten-tick dip and an outage, and ``damage_multiple`` prices it -- total failed
requests over the failures the dip alone was capable of causing.

There is no randomness in the traffic. Capacity, arrival rate and the degradation
window are all fixed, so the amplification factor printed by ``demo.py``, the one
asserted in the tests and the one drawn on the level page are the same number or
the build is wrong. The only generator in the file is the jitter one, seeded per
intent and per attempt.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .backoff import BACKOFFS, Backoff
from .breaker import CircuitBreaker
from .budget import Budget, NoBudget, TokenBucketBudget
from .rng import Lcg


@dataclass(frozen=True)
class CapacityPlan:
    """A dependency that is fine, then briefly is not, then is fine again."""

    normal: int = 120
    degraded: int = 40
    start: int = 10
    end: int = 20

    def at(self, tick: int) -> int:
        return self.degraded if self.start <= tick < self.end else self.normal

    @property
    def duration(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class RetryConfig:
    """One client-side retry policy, as a fleet would be configured."""

    name: str
    max_retries: int = 3
    backoff: Backoff = field(default_factory=lambda: BACKOFFS["exponential_full_jitter"])
    budget_ratio: Optional[float] = None  # None = no budget: THE CONTROL
    min_tokens: float = 10.0
    breaker_threshold: Optional[int] = None
    breaker_cooldown: int = 5

    def make_budget(self) -> Budget:
        if self.budget_ratio is None:
            return NoBudget()
        return TokenBucketBudget(ratio=self.budget_ratio, min_tokens=self.min_tokens)

    def make_breaker(self) -> Optional[CircuitBreaker]:
        if self.breaker_threshold is None:
            return None
        return CircuitBreaker(
            failure_threshold=self.breaker_threshold, cooldown=self.breaker_cooldown
        )

    def ceiling(self, offered_per_tick: float) -> float:
        """The fleet-wide offered-load ceiling this configuration permits."""
        return self.make_budget().ceiling(offered_per_tick, self.max_retries)


@dataclass
class TickRow:
    tick: int
    capacity: int
    new: int
    retries: int
    offered: int
    shed: int
    served: int
    failed: int
    denied: int
    completed: int
    tokens: float

    @property
    def amplification(self) -> float:
        return self.offered / self.new if self.new else 0.0

    def as_dict(self) -> dict[str, object]:
        return {
            "tick": self.tick,
            "capacity": self.capacity,
            "new": self.new,
            "retries": self.retries,
            "offered": self.offered,
            "shed": self.shed,
            "served": self.served,
            "failed": self.failed,
            "denied": self.denied,
            "completed": self.completed,
            "tokens": -1.0 if self.tokens == float("inf") else round(self.tokens, 3),
            "amplification": round(self.amplification, 3),
        }


@dataclass
class StormReport:
    config: str
    plan: CapacityPlan
    new_per_tick: int
    horizon: int
    rows: list[TickRow] = field(default_factory=list)
    intents: int = 0
    attempts: int = 0
    completed: int = 0
    lost: int = 0
    shed: int = 0
    retries_denied: int = 0
    ceiling: float = 0.0
    #: intents whose FIRST attempt happened at or after the dip ended
    collateral_intents: int = 0
    collateral_lost: int = 0
    collateral_retried: int = 0

    # -- the headline numbers ---------------------------------------------
    @property
    def amplification(self) -> float:
        """Attempts per intent, over the whole run."""
        return self.attempts / self.intents if self.intents else 0.0

    @property
    def peak_offered(self) -> int:
        return max((r.offered for r in self.rows), default=0)

    @property
    def peak_amplification(self) -> float:
        """Worst instantaneous multiple of normal load the dependency saw."""
        return self.peak_offered / self.new_per_tick if self.new_per_tick else 0.0

    @property
    def unavoidable_failures(self) -> int:
        """What the dip costs before anybody retries anything."""
        return max(0, (self.new_per_tick - self.plan.degraded) * self.plan.duration)

    @property
    def recovery_tick(self) -> Optional[int]:
        """First tick at or after the dip ends with nothing failing or shed."""
        for row in self.rows:
            if row.tick >= self.plan.end and row.failed == 0 and row.shed == 0:
                return row.tick
        return None

    @property
    def recovery_lag(self) -> Optional[int]:
        """Ticks the outage outlived its own cause. THE metastable number."""
        rt = self.recovery_tick
        return None if rt is None else rt - self.plan.end

    @property
    def failing_ticks_after_cause_cleared(self) -> int:
        return sum(1 for r in self.rows if r.tick >= self.plan.end and (r.failed or r.shed))

    @property
    def total_failures(self) -> int:
        """Every request that got an error, from anywhere: the real blast radius."""
        return sum(r.failed + r.shed for r in self.rows)

    @property
    def failures_after_cause_cleared(self) -> int:
        """Errors served after the dependency was already healthy again."""
        return sum(r.failed + r.shed for r in self.rows if r.tick >= self.plan.end)

    @property
    def damage_multiple(self) -> float:
        """Total failures divided by the failures the dip alone could cause.

        1.0 would mean the retry policy added nothing to the incident. It is the
        cleanest single number for what amplification actually costs, because it
        is denominated in failed requests rather than in load.
        """
        return self.total_failures / self.unavoidable_failures if self.unavoidable_failures else 0.0

    @property
    def completion_rate(self) -> float:
        return self.completed / self.intents if self.intents else 0.0

    @property
    def collateral_rate(self) -> float:
        """Share of post-incident arrivals that the incident failed anyway."""
        if not self.collateral_intents:
            return 0.0
        return self.collateral_retried / self.collateral_intents

    def as_dict(self) -> dict[str, object]:
        return {
            "config": self.config,
            "intents": self.intents,
            "attempts": self.attempts,
            "amplification": round(self.amplification, 4),
            "peak_offered": self.peak_offered,
            "peak_amplification": round(self.peak_amplification, 4),
            "completed": self.completed,
            "lost": self.lost,
            "unavoidable_failures": self.unavoidable_failures,
            "completion_rate": round(self.completion_rate, 4),
            "shed": self.shed,
            "retries_denied": self.retries_denied,
            "recovery_tick": self.recovery_tick,
            "recovery_lag": self.recovery_lag,
            "failing_ticks_after_cause_cleared": self.failing_ticks_after_cause_cleared,
            "total_failures": self.total_failures,
            "failures_after_cause_cleared": self.failures_after_cause_cleared,
            "damage_multiple": round(self.damage_multiple, 4),
            "collateral_intents": self.collateral_intents,
            "collateral_retried": self.collateral_retried,
            "collateral_lost": self.collateral_lost,
            "collateral_rate": round(self.collateral_rate, 4),
            "ceiling": round(self.ceiling, 2),
        }


@dataclass
class _Attempt:
    intent: int
    number: int  # 1 = the original call
    previous_delay: float
    first_tick: int


def simulate(
    config: RetryConfig,
    *,
    plan: Optional[CapacityPlan] = None,
    new_per_tick: int = 100,
    horizon: int = 60,
    seed: int = 20260823,
) -> StormReport:
    """Run one retry policy against one capacity plan under steady load.

    New work keeps arriving for the whole horizon, because that is the condition
    metastability needs: a system with no new arrivals always drains eventually
    and the interesting failure disappears.

    Queue discipline is FIFO -- retries scheduled for this tick are offered
    before this tick new work -- because that is what a plain queue does. It is
    also the discipline that starves new work first, which is why LIFO and CoDel
    exist; that is a different level, and this one only has to be honest about
    the choice it made.
    """
    plan = plan or CapacityPlan()
    budget = config.make_budget()
    breaker = config.make_breaker()

    report = StormReport(
        config=config.name,
        plan=plan,
        new_per_tick=new_per_tick,
        horizon=horizon,
        ceiling=config.ceiling(new_per_tick),
    )

    scheduled: dict[int, list[_Attempt]] = {}
    completed: set[int] = set()
    first_tick: dict[int, int] = {}
    retried: set[int] = set()
    next_intent = 0

    for tick in range(horizon):
        capacity = plan.at(tick)
        retries = scheduled.pop(tick, [])
        fresh: list[_Attempt] = []
        for _ in range(new_per_tick):
            fresh.append(_Attempt(next_intent, 1, 0.0, tick))
            first_tick[next_intent] = tick
            next_intent += 1
        offered = retries + fresh  # FIFO: what was scheduled earlier goes first

        admitted: list[_Attempt] = []
        shed_now = 0
        denied_before = report.retries_denied
        for item in offered:
            if breaker is not None and not breaker.allow(tick):
                shed_now += 1
                # A shed request is a failure the client saw, so the retry loop
                # still runs: the breaker suppresses the CALL, not the policy.
                _schedule_retry(item, tick, config, budget, scheduled, report, retried, seed)
                continue
            admitted.append(item)

        served = min(len(admitted), capacity)
        completed_now = 0
        for i, item in enumerate(admitted):
            report.attempts += 1
            if i < served:
                if item.intent not in completed:
                    completed.add(item.intent)
                    completed_now += 1
                if breaker is not None:
                    breaker.record(True, tick)
            else:
                if breaker is not None:
                    breaker.record(False, tick)
                _schedule_retry(item, tick, config, budget, scheduled, report, retried, seed)
        budget.on_success(served)

        report.shed += shed_now
        report.rows.append(
            TickRow(
                tick=tick,
                capacity=capacity,
                new=len(fresh),
                retries=len(retries),
                offered=len(offered),
                shed=shed_now,
                served=served,
                failed=len(admitted) - served,
                denied=report.retries_denied - denied_before,
                completed=completed_now,
                tokens=getattr(budget, "tokens", float("inf")),
            )
        )

    report.intents = next_intent
    report.completed = len(completed)
    report.lost = report.intents - report.completed
    collateral = [i for i, t in first_tick.items() if t >= plan.end]
    report.collateral_intents = len(collateral)
    report.collateral_lost = sum(1 for i in collateral if i not in completed)
    report.collateral_retried = sum(1 for i in collateral if i in retried)
    return report


def _schedule_retry(
    item: _Attempt,
    tick: int,
    config: RetryConfig,
    budget: Budget,
    scheduled: dict[int, list[_Attempt]],
    report: StormReport,
    retried: set[int],
    seed: int,
) -> None:
    """One failure, one decision: retry, or stop and take the loss."""
    if item.number > config.max_retries:  # the per-call limit
        return
    decision = budget.allow_retry()  # the fleet-wide limit
    if not decision.allowed:
        report.retries_denied += 1
        return
    rng = Lcg(seed + item.intent * 7919 + item.number)
    delay = config.backoff.delay(item.number, rng, item.previous_delay)
    when = tick + max(1, int(delay))
    retried.add(item.intent)
    scheduled.setdefault(when, []).append(
        _Attempt(item.intent, item.number + 1, delay, item.first_tick)
    )


def default_configs() -> dict[str, RetryConfig]:
    """The four configurations the level compares.

    The first three share an identical per-call limit -- ``max_retries=3`` in
    every one of them -- which is the point: the per-call limit is not what
    separates them.
    """
    return {
        "no_budget": RetryConfig(
            name="no_budget",
            max_retries=3,
            backoff=BACKOFFS["exponential_full_jitter"],
            budget_ratio=None,
        ),
        "no_budget_no_jitter": RetryConfig(
            name="no_budget_no_jitter",
            max_retries=3,
            backoff=BACKOFFS["exponential"],
            budget_ratio=None,
        ),
        "budget": RetryConfig(
            name="budget",
            max_retries=3,
            backoff=BACKOFFS["exponential_full_jitter"],
            budget_ratio=0.1,
        ),
        "budget_and_breaker": RetryConfig(
            name="budget_and_breaker",
            max_retries=3,
            backoff=BACKOFFS["exponential_full_jitter"],
            budget_ratio=0.1,
            breaker_threshold=5,
            breaker_cooldown=5,
        ),
    }


def compare_configs(
    *,
    plan: Optional[CapacityPlan] = None,
    new_per_tick: int = 100,
    horizon: int = 60,
    seed: int = 20260823,
) -> dict[str, StormReport]:
    return {
        name: simulate(cfg, plan=plan, new_per_tick=new_per_tick, horizon=horizon, seed=seed)
        for name, cfg in default_configs().items()
    }


def sweep_max_retries(
    values: tuple[int, ...] = (0, 1, 2, 3, 5, 8),
    *,
    budget_ratio: Optional[float] = None,
    new_per_tick: int = 100,
    horizon: int = 60,
) -> list[StormReport]:
    """Turn the per-call limit up with and without a budget.

    Without a budget the recovery lag tracks ``max_retries``, which is what makes
    the setting feel like a safety control. With a budget it stops mattering,
    which is what shows it never was one.
    """
    out = []
    for k in values:
        cfg = RetryConfig(
            name="max_retries=%d%s" % (k, "" if budget_ratio is None else " + budget"),
            max_retries=k,
            backoff=BACKOFFS["exponential_full_jitter"],
            budget_ratio=budget_ratio,
        )
        out.append(simulate(cfg, new_per_tick=new_per_tick, horizon=horizon))
    return out
