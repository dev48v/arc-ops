"""A dashboard is not a cap, and this file prices the difference.

Enforcement needs three things and a dashboard supplies one of them. It supplies
a **number**. What it does not supply is *when you learn it* and *how often you
look*, and both of those are denominated in money rather than in seconds.

Three delays sit between a budget being exceeded and anything reacting, and they
compose rather than overlap:

* **reporting granularity** -- the meter publishes at boundaries. A per-step
  meter simply does not have a value for the middle of a step, so an enforcer
  reading it cannot act inside one however fast it reads.
* **aggregation lag** -- the published value is about the past. Metrics pipelines
  measure this in tens of seconds and agent runs are minutes long.
* **poll interval** -- the enforcer reads on its own clock, not on the event.

The measured claim is the one that makes "we have a spend dashboard" not an
answer: **the cost of a fixed delay is not fixed.** One tick of lag is worth
whatever the run happens to be doing at that instant, and on the reference run
the same one-tick lag costs between a few cents and four hundred, because a
uniform delay applied to a wildly non-uniform burn rate produces a wildly
non-uniform overrun. Time is the wrong unit for this and cents are the right one.

The control here is ``poll_every = 0``, an observer that reads once, at the end:
perfect accounting, arriving after every decision it could have informed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from .run import REFERENCE_RUN, Run

#: Where the meter is allowed to publish a value.
PUBLISH_POINTS: tuple[str, ...] = ("chunk", "call", "step", "run_end")


@dataclass(frozen=True)
class Timeline:
    """The run flattened into billing ticks, with the boundaries marked.

    Tick numbering is 1-based: ``cumulative[t - 1]`` is the spend after tick
    ``t``. ``spend_after(0)`` is zero, which is the only sane value for "before
    anything happened" and is the one an observer sees at the start.
    """

    units: tuple[int, ...]
    cumulative: tuple[int, ...]
    call_ends: tuple[int, ...]
    step_ends: tuple[int, ...]
    call_of: tuple[str, ...]
    step_of: tuple[str, ...]

    @property
    def ticks(self) -> int:
        return len(self.units)

    @property
    def total(self) -> int:
        return self.cumulative[-1] if self.cumulative else 0

    def spend_after(self, tick: int) -> int:
        if tick <= 0:
            return 0
        return self.cumulative[min(tick, self.ticks) - 1]

    def boundaries(self, publish_at: str) -> tuple[int, ...]:
        if publish_at == "chunk":
            return tuple(range(1, self.ticks + 1))
        if publish_at == "call":
            return self.call_ends
        if publish_at == "step":
            return self.step_ends
        if publish_at == "run_end":
            return (self.ticks,)
        raise KeyError("publish_at = %r; options are %s" % (publish_at, ", ".join(PUBLISH_POINTS)))

    def crossing_tick(self, cap: int) -> int:
        """The first tick at which the true meter stands at or above the cap."""
        for i, value in enumerate(self.cumulative, start=1):
            if value >= cap:
                return i
        return -1


def timeline(run: Run = REFERENCE_RUN) -> Timeline:
    units: list[int] = []
    call_ends: list[int] = []
    step_ends: list[int] = []
    call_of: list[str] = []
    step_of: list[str] = []
    for step in run.steps:
        for call in step.calls:
            for unit in call.units:
                units.append(unit)
                call_of.append(call.name)
                step_of.append(step.name)
            call_ends.append(len(units))
        step_ends.append(len(units))
    cumulative: list[int] = []
    total = 0
    for unit in units:
        total += unit
        cumulative.append(total)
    return Timeline(
        tuple(units), tuple(cumulative), tuple(call_ends), tuple(step_ends),
        tuple(call_of), tuple(step_of),
    )


@dataclass(frozen=True)
class Observer:
    """How the enforcer finds out. Not how it decides -- that is :mod:`.meter`.

    ``poll_every = 0`` is the control: one read, at the end of the run.
    """

    poll_every: int = 1
    lag_ticks: int = 0
    publish_at: str = "chunk"

    @property
    def name(self) -> str:
        if self.poll_every <= 0:
            return "after the run (the control)"
        return "poll %d, lag %d, publish per %s" % (self.poll_every, self.lag_ticks,
                                                    self.publish_at)


@dataclass
class Reaction:
    """When the cap fired, and what had already been billed by then."""

    cap: int
    observer: Observer
    #: tick at which the true meter first stood at or above the cap
    crossed_tick: int
    #: tick at which the enforcer actually reacted, or -1 for never
    reacted_tick: int
    spend: int
    total: int

    @property
    def overrun(self) -> int:
        return max(0, self.spend - self.cap)

    @property
    def ticks_late(self) -> int:
        if self.reacted_tick < 0 or self.crossed_tick < 0:
            return -1
        return self.reacted_tick - self.crossed_tick

    @property
    def cents_per_tick_late(self) -> float:
        late = self.ticks_late
        return self.overrun / late if late > 0 else float(self.overrun)

    def as_dict(self) -> dict[str, Any]:
        return {
            "cap": self.cap,
            "observer": self.observer.name,
            "crossed_tick": self.crossed_tick,
            "reacted_tick": self.reacted_tick,
            "ticks_late": self.ticks_late,
            "spend": self.spend,
            "overrun": self.overrun,
            "overrun_ratio": round(self.overrun / self.cap, 4) if self.cap else 0.0,
        }


def react(cap: int, observer: Observer, tl: Optional[Timeline] = None) -> Reaction:
    """Run the observer against the timeline and find out when the cap fires.

    The run stops at the end of the tick during which the enforcer read a visible
    value at or above the cap. Everything billed up to and including that tick is
    already spent, because the money left when the request did.
    """
    tl = tl if tl is not None else timeline()
    boundaries = tl.boundaries(observer.publish_at)
    if observer.poll_every <= 0:
        polls: tuple[int, ...] = (tl.ticks,)
    else:
        polls = tuple(range(observer.poll_every, tl.ticks + 1, observer.poll_every))
        if not polls or polls[-1] != tl.ticks:
            polls = polls + (tl.ticks,)

    def visible(tick: int) -> int:
        """Latest published value that has finished arriving by ``tick``."""
        horizon = tick - observer.lag_ticks
        best = 0
        for b in boundaries:
            if b <= horizon:
                best = tl.spend_after(b)
            else:
                break
        return best

    reacted = -1
    for t in polls:
        if visible(t) >= cap:
            reacted = t
            break
    spend = tl.spend_after(reacted if reacted > 0 else tl.ticks)
    return Reaction(cap, observer, tl.crossing_tick(cap), reacted, spend, tl.total)


#: The observers the level compares. The first is the control.
DEFAULT_OBSERVERS: tuple[Observer, ...] = (
    Observer(poll_every=0),                                   # the dashboard-only control
    Observer(poll_every=10, lag_ticks=5, publish_at="step"),  # a real metrics pipeline
    Observer(poll_every=10, lag_ticks=0, publish_at="chunk"),
    Observer(poll_every=1, lag_ticks=5, publish_at="chunk"),
    Observer(poll_every=1, lag_ticks=1, publish_at="chunk"),
    Observer(poll_every=1, lag_ticks=0, publish_at="step"),
    Observer(poll_every=1, lag_ticks=0, publish_at="call"),
    Observer(poll_every=1, lag_ticks=0, publish_at="chunk"),  # the best case there is
)


def compare_observers(
    cap: int = 250, observers: tuple[Observer, ...] = DEFAULT_OBSERVERS,
    run: Run = REFERENCE_RUN,
) -> list[Reaction]:
    tl = timeline(run)
    return [react(cap, o, tl) for o in observers]


def poll_lag_matrix(
    cap: int = 250,
    polls: tuple[int, ...] = (1, 2, 5, 10, 20),
    lags: tuple[int, ...] = (0, 1, 2, 5, 10),
    run: Run = REFERENCE_RUN,
) -> list[dict[str, Any]]:
    """Overrun for every combination of poll interval and aggregation lag."""
    tl = timeline(run)
    rows: list[dict[str, Any]] = []
    for poll in polls:
        for lag in lags:
            r = react(cap, Observer(poll, lag, "chunk"), tl)
            rows.append({"poll": poll, "lag": lag, "overrun": r.overrun, "spend": r.spend,
                         "ticks_late": r.ticks_late})
    return rows


def lag_is_not_a_time(lag: int = 1, run: Run = REFERENCE_RUN) -> dict[str, Any]:
    """THE measurement: what one fixed delay costs, across every possible cap.

    The observer never changes. The lag never changes. The only thing that moves
    is where in the run the ceiling happens to fall -- and the marginal cost of
    that identical delay moves with it by two orders of magnitude, because a
    uniform delay applied to a non-uniform burn rate produces a non-uniform bill.

    ``marginal`` is the honest figure: overrun with the lag minus overrun with no
    lag at all, at the same cap and the same poll interval. It isolates the delay
    from the cap being badly chosen. Caps that only cross on the final tick have
    nothing left to burn and are reported separately rather than averaged in.
    """
    tl = timeline(run)
    slow, fast = Observer(1, lag, "chunk"), Observer(1, 0, "chunk")
    rows: list[dict[str, Any]] = []
    for cap in range(1, tl.total + 1):
        a, b = react(cap, slow, tl), react(cap, fast, tl)
        crossed = b.crossed_tick
        burnt = tl.units[crossed:a.reacted_tick] if a.reacted_tick > crossed > 0 else ()
        rows.append({
            "cap": cap,
            "overrun": a.overrun,
            "overrun_no_lag": b.overrun,
            "marginal": a.overrun - b.overrun,
            "ticks_late": a.reacted_tick - b.reacted_tick,
            "crossed_tick": crossed,
            "room": crossed >= 0 and crossed < tl.ticks,
            "burnt_units": list(burnt),
        })
    live = [r for r in rows if r["room"] and r["marginal"] > 0]
    marginals = [r["marginal"] for r in live]
    worst = max(live, key=lambda r: r["marginal"])
    best = min(live, key=lambda r: r["marginal"])
    overruns = [r["overrun"] for r in rows]
    return {
        "lag_ticks": lag,
        "caps": len(rows),
        "caps_with_room": len(live),
        "caps_with_no_room": len(rows) - len(live),
        "min_overrun": min(overruns),
        "max_overrun": max(overruns),
        "mean_overrun": round(sum(overruns) / len(overruns), 2),
        "min_marginal": min(marginals),
        "max_marginal": max(marginals),
        "mean_marginal": round(sum(marginals) / len(marginals), 2),
        #: the whole point: one delay, two orders of magnitude of money
        "spread_multiple": round(max(marginals) / min(marginals), 2),
        "worst_cap": worst["cap"],
        "worst_marginal": worst["marginal"],
        "worst_burnt": worst["burnt_units"],
        "best_cap": best["cap"],
        "best_marginal": best["marginal"],
        "best_burnt": best["burnt_units"],
        "rows": rows,
    }


def poll_swallows_lag(cap: int = 250, run: Run = REFERENCE_RUN) -> dict[str, Any]:
    """How much of a telemetry improvement survives the poll interval.

    A second measurement people get backwards: at a slow poll the aggregation lag
    is free, because the enforcer was not going to look during it anyway. Buying
    faster metrics changes nothing at all until the read loop is faster than the
    lag you removed.
    """
    tl = timeline(run)
    out: list[dict[str, Any]] = []
    for poll in (1, 2, 5, 10, 20):
        zero = react(cap, Observer(poll, 0, "chunk"), tl).overrun
        row = {"poll": poll, "lag0": zero}
        for lag in (1, 2, 5):
            row["lag%d" % lag] = react(cap, Observer(poll, lag, "chunk"), tl).overrun - zero
        row["lag5_costs_nothing"] = row["lag5"] == 0
        out.append(row)
    return {"cap": cap, "rows": out,
            "polls_where_lag5_is_free": sum(1 for r in out if r["lag5_costs_nothing"])}


def dashboard_versus_cap(cap: int = 250, run: Run = REFERENCE_RUN) -> dict[str, Any]:
    """The control against the best observer money can buy, on one ceiling."""
    tl = timeline(run)
    control = react(cap, Observer(poll_every=0), tl)
    best = react(cap, Observer(1, 0, "chunk"), tl)
    realistic = react(cap, Observer(10, 5, "step"), tl)
    return {
        "cap": cap,
        "dashboard_only_spend": control.spend,
        "dashboard_only_overrun": control.overrun,
        "best_case_spend": best.spend,
        "best_case_overrun": best.overrun,
        "realistic_spend": realistic.spend,
        "realistic_overrun": realistic.overrun,
        "worth_of_enforcing": control.overrun - best.overrun,
        "worth_of_fast_telemetry": realistic.overrun - best.overrun,
    }
