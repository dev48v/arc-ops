"""A circuit breaker changes the failure mode. It does not remove one.

Open the breaker and the dependency stops being overloaded. It does not start
working, and the requests that were failing at the dependency now fail at the
client instead -- faster, cheaper, and still failed. That is a genuinely better
failure and it is a *different* failure, which is why this module measures both
halves rather than the flattering half.

The half that gets left out is the cost, and it is not mainly about false trips
on a healthy dependency. It is about **partial** failure, which is what most real
degradations are: one shard of three, one bad host in a pool, one region. The
dependency is returning 30% errors and 70% correct answers. A breaker has exactly
one lever and it is all-or-nothing: it trips, and now 100% of that traffic fails,
including the 70% that was working. :func:`score_breaker` counts those requests
exactly rather than estimating them -- the ground-truth outcome is drawn for every
request, including the ones the breaker refused to send, so ``shed_successes`` is
a count of answers that existed and were thrown away.

The breaker never sees whether the dependency was healthy. That label belongs to
the scorer, exactly as L0 keeps its answer key out of the handlers: a mechanism
that can see the ground truth is measuring nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .rng import Lcg

CLOSED = "closed"
OPEN = "open"
HALF_OPEN = "half_open"


@dataclass
class CircuitBreaker:
    """Consecutive-failure breaker with a cooldown and a half-open probe.

    ``failure_threshold`` consecutive failures open it. After ``cooldown`` ticks
    it goes half-open and lets ``probes`` attempts through -- no more, because the
    half-open state exists to ask one question with one request, not to re-run the
    storm. One probe success closes it; one probe failure re-opens it for another
    cooldown.
    """

    failure_threshold: int = 5
    cooldown: int = 5
    probes: int = 1

    state: str = CLOSED
    consecutive_failures: int = 0
    opened_at: Optional[int] = None
    probes_in_flight: int = 0

    # counters -- everything the scorer needs, and nothing it is not allowed
    trips: int = 0
    shed: int = 0
    admitted: int = 0
    probe_successes: int = 0
    probe_failures: int = 0
    transitions: list[tuple[int, str, str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.failure_threshold < 1:
            raise ValueError("a breaker that trips on zero failures is always open")
        if self.cooldown < 1:
            raise ValueError("a zero cooldown makes half-open meaningless")
        if self.probes < 1:
            raise ValueError("half-open has to let at least one probe through")

    def _go(self, state: str, now: int) -> None:
        if state != self.state:
            self.transitions.append((now, self.state, state))
        self.state = state

    def allow(self, now: int) -> bool:
        """May a request go to the dependency at tick ``now``?"""
        if self.state == OPEN:
            assert self.opened_at is not None
            if now - self.opened_at >= self.cooldown:
                self._go(HALF_OPEN, now)
                self.probes_in_flight = 0
            else:
                self.shed += 1
                return False
        if self.state == HALF_OPEN:
            if self.probes_in_flight >= self.probes:
                self.shed += 1
                return False
            self.probes_in_flight += 1
            self.admitted += 1
            return True
        self.admitted += 1
        return True

    def record(self, ok: bool, now: int) -> None:
        """Feed the outcome back. The breaker learns from results, not from time."""
        if self.state == HALF_OPEN:
            self.probes_in_flight = max(0, self.probes_in_flight - 1)
            if ok:
                self.probe_successes += 1
                self.consecutive_failures = 0
                self._go(CLOSED, now)
            else:
                self.probe_failures += 1
                self.opened_at = now
                self._go(OPEN, now)
            return
        if ok:
            self.consecutive_failures = 0
            return
        self.consecutive_failures += 1
        if self.state == CLOSED and self.consecutive_failures >= self.failure_threshold:
            self.trips += 1
            self.opened_at = now
            self._go(OPEN, now)

    def as_dict(self) -> dict[str, object]:
        return {
            "state": self.state,
            "trips": self.trips,
            "shed": self.shed,
            "admitted": self.admitted,
            "probe_successes": self.probe_successes,
            "probe_failures": self.probe_failures,
            "transitions": list(self.transitions),
        }


@dataclass
class PhaseResult:
    """One phase of the workload, from the scorer point of view."""

    name: str
    error_rate: float
    requests: int
    sent: int
    shed: int
    successes: int
    #: answers that existed and were thrown away, counted not estimated
    shed_successes: int
    trips: int

    @property
    def shed_waste(self) -> float:
        return self.shed_successes / self.shed if self.shed else 0.0

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "error_rate": self.error_rate,
            "requests": self.requests,
            "sent": self.sent,
            "shed": self.shed,
            "successes": self.successes,
            "shed_successes": self.shed_successes,
            "trips": self.trips,
            "shed_waste": round(self.shed_waste, 4),
        }


@dataclass
class BreakerScore:
    """Both halves of the trade, on one workload."""

    threshold: int
    cooldown: int
    healthy: PhaseResult
    partial: PhaseResult
    outage: PhaseResult
    #: ticks into the outage before the breaker stopped sending
    detect_lag: Optional[int]
    #: ticks after the dependency healed before the breaker closed again
    recover_lag: Optional[int]

    @property
    def saved(self) -> int:
        """Attempts the broken dependency did not have to reject."""
        return self.outage.shed

    @property
    def cost(self) -> int:
        """Answers thrown away. The currency that is not load."""
        return self.healthy.shed_successes + self.partial.shed_successes

    @property
    def worth_it(self) -> bool:
        return self.saved > self.cost

    def as_dict(self) -> dict[str, object]:
        return {
            "threshold": self.threshold,
            "cooldown": self.cooldown,
            "healthy": self.healthy.as_dict(),
            "partial": self.partial.as_dict(),
            "outage": self.outage.as_dict(),
            "saved": self.saved,
            "cost": self.cost,
            "worth_it": self.worth_it,
            "detect_lag": self.detect_lag,
            "recover_lag": self.recover_lag,
        }


def _run_phase(
    breaker: CircuitBreaker,
    rng: Lcg,
    *,
    name: str,
    error_rate: float,
    ticks: int,
    per_tick: int,
    start_tick: int,
) -> tuple[PhaseResult, int, Optional[int]]:
    """Run one phase. Draw the ground truth for EVERY request, sent or not."""
    trips_before = breaker.trips
    shed_before = breaker.shed
    sent = successes = shed_successes = 0
    now = start_tick
    first_shed: Optional[int] = None
    for _ in range(ticks):
        shed_this_tick = 0
        for _ in range(per_tick):
            # The outcome the dependency WOULD have produced. Drawn first and
            # unconditionally, so shedding cannot change the ground truth.
            would_succeed = rng.next_float() >= error_rate
            if breaker.allow(now):
                sent += 1
                breaker.record(would_succeed, now)
                if would_succeed:
                    successes += 1
            else:
                shed_this_tick += 1
                if would_succeed:
                    shed_successes += 1
        if first_shed is None and shed_this_tick:
            first_shed = now - start_tick
        now += 1
    result = PhaseResult(
        name=name,
        error_rate=error_rate,
        requests=ticks * per_tick,
        sent=sent,
        shed=breaker.shed - shed_before,
        successes=successes,
        shed_successes=shed_successes,
        trips=breaker.trips - trips_before,
    )
    return result, now, first_shed


def score_breaker(
    *,
    threshold: int,
    cooldown: int,
    healthy_ticks: int = 500,
    partial_ticks: int = 60,
    outage_ticks: int = 40,
    per_tick: int = 4,
    healthy_error_rate: float = 0.02,
    partial_error_rate: float = 0.30,
    seed: int = 20260823,
) -> BreakerScore:
    """Four phases: healthy, partially degraded, down, and healed.

    Phase 1 -- **healthy**: 2% errors, which is what a working dependency looks
    like. Every trip here is a false trip.

    Phase 2 -- **partially degraded**: 30% errors, one shard of three. Every
    request shed here that would have succeeded is the breaker cost, and it is
    counted exactly.

    Phase 3 -- **down**: everything fails. This is where the breaker earns its
    keep, and ``saved`` is the number.

    Phase 4 -- **healed**: the dependency works again and nothing tells the
    breaker. ``recover_lag`` is how long the half-open probe took to notice.
    """
    breaker = CircuitBreaker(failure_threshold=threshold, cooldown=cooldown)
    rng = Lcg(seed)
    now = 0

    healthy, now, _ = _run_phase(
        breaker, rng, name="healthy", error_rate=healthy_error_rate,
        ticks=healthy_ticks, per_tick=per_tick, start_tick=now,
    )
    partial, now, _ = _run_phase(
        breaker, rng, name="partial", error_rate=partial_error_rate,
        ticks=partial_ticks, per_tick=per_tick, start_tick=now,
    )
    outage, now, detect_lag = _run_phase(
        breaker, rng, name="outage", error_rate=1.0,
        ticks=outage_ticks, per_tick=per_tick, start_tick=now,
    )

    # phase 4: healed, and nobody told the breaker
    healed_at = now
    recover_lag: Optional[int] = None
    for _ in range(cooldown * 4 + 8):
        closed_this_tick = False
        for _ in range(per_tick):
            if breaker.allow(now):
                breaker.record(True, now)
                if breaker.state == CLOSED:
                    closed_this_tick = True
        if recover_lag is None and closed_this_tick:
            recover_lag = now - healed_at
        now += 1

    return BreakerScore(
        threshold=threshold,
        cooldown=cooldown,
        healthy=healthy,
        partial=partial,
        outage=outage,
        detect_lag=detect_lag,
        recover_lag=recover_lag,
    )


def sweep_thresholds(
    thresholds: tuple[int, ...] = (2, 3, 5, 10, 20),
    *,
    cooldown: int = 5,
    seed: int = 20260823,
) -> list[BreakerScore]:
    """The same workload against a range of thresholds.

    There is no correct threshold, only a trade you make on purpose -- the same
    shape as L0 dedup window, and the same reason it is a required parameter
    rather than a default hidden in a library.
    """
    return [score_breaker(threshold=t, cooldown=cooldown, seed=seed) for t in thresholds]


def sweep_healthy_error_rate(
    rates: tuple[float, ...] = (0.02, 0.05, 0.10, 0.20, 0.35),
    *,
    threshold: int = 3,
    cooldown: int = 5,
    seed: int = 20260823,
) -> list[tuple[float, int, int]]:
    """Where does a *healthy* dependency start tripping the breaker?

    A consecutive-failure breaker is far more robust to background noise than the
    folklore suggests, and that is worth measuring rather than asserting: the
    answer decides whether "false trips" is the right thing to worry about at
    all. Returns ``(error_rate, trips, answers_thrown_away)`` per rate.
    """
    out: list[tuple[float, int, int]] = []
    for rate in rates:
        s = score_breaker(
            threshold=threshold,
            cooldown=cooldown,
            healthy_error_rate=rate,
            partial_ticks=0,
            outage_ticks=0,
            seed=seed,
        )
        out.append((rate, s.healthy.trips, s.healthy.shed_successes))
    return out


def half_open_trace(
    *, threshold: int = 3, cooldown: int = 4, heal_at: int = 12, ticks: int = 30
) -> list[dict[str, object]]:
    """Tick-by-tick states across one outage and one recovery, for printing.

    The interesting rows are the ones just after ``heal_at``: the breaker is
    still open, because being open is exactly the state in which it learns
    nothing. Only the probe can end it, so the recovery lag is a property of the
    cooldown and not of the dependency.
    """
    breaker = CircuitBreaker(failure_threshold=threshold, cooldown=cooldown)
    rows: list[dict[str, object]] = []
    for now in range(ticks):
        healthy = now >= heal_at
        before = breaker.state
        allowed = breaker.allow(now)
        outcome = "shed"
        if allowed:
            breaker.record(healthy, now)
            outcome = "success" if healthy else "failure"
        rows.append(
            {
                "tick": now,
                "dependency": "healthy" if healthy else "down",
                "state_before": before,
                "sent": allowed,
                "outcome": outcome,
                "state_after": breaker.state,
            }
        )
    return rows
