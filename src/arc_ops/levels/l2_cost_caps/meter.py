"""Where the cap is checked, and what each place is able to stop.

A cap is not one thing. It is a number *and* a location, and the location is the
half nobody writes down. The same ceiling checked at four different places
produces four different bills over identical work:

* ``run_end`` -- **the control.** The accounting is perfect and it arrives after
  the last call has already been paid for. This is what a spend dashboard is: a
  correct number about a decision you can no longer make. Selectable from
  ``config.yaml`` as ``use: soft_warn`` on purpose, because the repo should be
  willing to show you what it costs.
* ``step`` -- checked between turns of the agent loop. Cannot see inside a step.
* ``call`` -- checked before each request leaves the process.
* ``chunk`` -- checked between billing units, the finest granularity a client can
  actually have.

The rule at every one of them is the same and it is the honest one: **admit the
next unit if the spend so far is inside the cap.** That is accounting, not
estimation -- the enforcer knows what has been billed and knows nothing about
what the next call will cost, which is the situation you are really in unless you
build the estimator that :mod:`.estimate` measures. Two consequences fall out and
both are numbers rather than opinions:

1. even the finest cap overruns, by up to one billing unit, always;
2. per-chunk granularity buys **exactly nothing** whenever the unit that crosses
   the line is uninterruptible -- and the uninterruptible calls are the expensive
   ones, so the region where fine granularity helps is the cheap region.

The second one is the point of the level. It is measured by
:func:`sweep_caps`, which runs every cap from 1 to the full price of the run
through all four check points and counts how often the two finest ones agree.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from .run import REFERENCE_RUN, Run

#: In order from useless to finest. ``run_end`` is first because it is the one
#: most systems actually have.
CHECK_POINTS: tuple[str, ...] = ("run_end", "step", "call", "chunk")


@dataclass
class RunReport:
    """One run, one cap, one check point. Everything the level counts is here."""

    run: str
    cap: Optional[int]
    check_at: str
    enforced: bool
    cost: int
    spend: int = 0
    steps_done: int = 0
    calls_done: int = 0
    units_done: int = 0
    #: cents of real-world effect committed by the calls that completed
    effects_done: int = 0
    completed: bool = False
    aborted_at: str = ""
    #: index of the billing unit after which the meter first stood at or above
    #: the cap. The moment a perfect observer would have known.
    crossed_at_unit: int = -1
    crossed_at_step: int = -1

    @property
    def overrun(self) -> int:
        """Cents spent above the ceiling. The number a cap exists to make zero."""
        if self.cap is None:
            return 0
        return max(0, self.spend - self.cap)

    @property
    def overrun_ratio(self) -> float:
        return self.overrun / self.cap if self.cap else 0.0

    @property
    def bill_multiple(self) -> float:
        """Final bill as a multiple of the ceiling. 1.0 is a cap that worked."""
        return self.spend / self.cap if self.cap else 0.0

    @property
    def wasted(self) -> int:
        """Spend on a run that delivered nothing. Half a task is worth nothing."""
        return 0 if self.completed else self.spend

    @property
    def progress(self) -> float:
        return self.spend / self.cost if self.cost else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "run": self.run,
            "cap": self.cap,
            "check_at": self.check_at,
            "enforced": self.enforced,
            "cost": self.cost,
            "spend": self.spend,
            "overrun": self.overrun,
            "overrun_ratio": round(self.overrun_ratio, 4),
            "bill_multiple": round(self.bill_multiple, 4),
            "completed": self.completed,
            "aborted_at": self.aborted_at,
            "steps_done": self.steps_done,
            "calls_done": self.calls_done,
            "units_done": self.units_done,
            "effects_done": self.effects_done,
            "wasted": self.wasted,
            "progress": round(self.progress, 4),
        }


def execute(
    run: Run,
    *,
    cap: Optional[int] = None,
    check_at: str = "call",
    enforce: bool = True,
) -> RunReport:
    """Run one task under one cap checked at one place.

    ``cap=None`` is the unbounded control: no accounting at all, which is what
    most agent loops ship with. ``enforce=False`` is the softer control: perfect
    accounting, no authority to act on it.
    """
    if check_at not in CHECK_POINTS:
        raise KeyError(
            "check_at = %r; options are %s -- where a cap is checked decides what it "
            "can stop, so this level refuses to pick one for you"
            % (check_at, ", ".join(CHECK_POINTS))
        )
    report = RunReport(
        run=run.name,
        cap=cap,
        check_at=check_at,
        enforced=enforce and cap is not None and check_at != "run_end",
        cost=run.cost,
    )
    active = enforce and cap is not None
    spend = 0
    unit_index = 0
    stopped = False

    for step_index, step in enumerate(run.steps):
        if active and check_at == "step" and spend >= cap:
            report.aborted_at = "step:%s" % step.name
            stopped = True
            break
        for call in step.calls:
            if active and check_at in ("call", "chunk") and spend >= cap:
                report.aborted_at = "call:%s" % call.name
                stopped = True
                break
            for offset, unit in enumerate(call.units):
                if active and check_at == "chunk" and spend >= cap:
                    report.aborted_at = "chunk:%s#%d" % (call.name, offset)
                    stopped = True
                    break
                spend += unit
                unit_index += 1
                report.units_done += 1
                if cap is not None and spend >= cap and report.crossed_at_unit < 0:
                    report.crossed_at_unit = unit_index - 1
                    report.crossed_at_step = step_index
            if stopped:
                break
            report.calls_done += 1
            report.effects_done += call.effect_cents
        if stopped:
            break
        report.steps_done += 1

    report.spend = spend
    report.completed = not stopped
    return report


def compare_check_points(run: Run = REFERENCE_RUN, cap: int = 250) -> dict[str, RunReport]:
    """The same run and the same ceiling, checked in all four places."""
    return {point: execute(run, cap=cap, check_at=point) for point in CHECK_POINTS}


def unbounded(run: Run = REFERENCE_RUN) -> RunReport:
    """THE CONTROL: no cap, no accounting, nothing to react to."""
    return execute(run, cap=None, check_at="run_end", enforce=False)


@dataclass
class CapSweep:
    """Every cap from 1 to the full price of the run, at one check point."""

    check_at: str
    caps: tuple[int, ...] = ()
    overruns: tuple[int, ...] = ()
    spends: tuple[int, ...] = ()
    completed: tuple[bool, ...] = ()
    rows: list[dict[str, Any]] = field(default_factory=list)

    @property
    def max_overrun(self) -> int:
        return max(self.overruns) if self.overruns else 0

    @property
    def mean_overrun(self) -> float:
        return sum(self.overruns) / len(self.overruns) if self.overruns else 0.0

    @property
    def zero_overrun_caps(self) -> int:
        return sum(1 for o in self.overruns if o == 0)

    @property
    def worst_bill_multiple(self) -> float:
        """The largest ``bill / cap``. How far past a ceiling one call can carry you."""
        best = 0.0
        for cap, spend in zip(self.caps, self.spends):
            if cap:
                best = max(best, spend / cap)
        return best

    @property
    def worst_cap(self) -> int:
        best, at = 0.0, 0
        for cap, spend in zip(self.caps, self.spends):
            if cap and spend / cap > best:
                best, at = spend / cap, cap
        return at

    def as_dict(self) -> dict[str, Any]:
        return {
            "check_at": self.check_at,
            "caps": len(self.caps),
            "max_overrun": self.max_overrun,
            "mean_overrun": round(self.mean_overrun, 2),
            "zero_overrun_caps": self.zero_overrun_caps,
            "worst_bill_multiple": round(self.worst_bill_multiple, 3),
            "worst_cap": self.worst_cap,
        }


def sweep_caps(run: Run = REFERENCE_RUN, *, step: int = 1) -> dict[str, CapSweep]:
    """Price all four check points across every ceiling the run can be given.

    One sweep instead of one anecdote, because a single chosen cap can be made to
    flatter any granularity. The interesting output is not the mean -- it is
    :func:`granularity_agreement`, the share of ceilings at which the finest cap
    you can buy behaves exactly like a coarser one.
    """
    out: dict[str, CapSweep] = {}
    caps = tuple(range(step, run.cost + 1, step))
    for point in CHECK_POINTS:
        overruns: list[int] = []
        spends: list[int] = []
        done: list[bool] = []
        rows: list[dict[str, Any]] = []
        for cap in caps:
            r = execute(run, cap=cap, check_at=point)
            overruns.append(r.overrun)
            spends.append(r.spend)
            done.append(r.completed)
            rows.append({"cap": cap, "spend": r.spend, "overrun": r.overrun,
                         "completed": r.completed})
        out[point] = CapSweep(point, caps, tuple(overruns), tuple(spends), tuple(done), rows)
    return out


def granularity_agreement(run: Run = REFERENCE_RUN) -> dict[str, Any]:
    """How often the finest check point is indistinguishable from a coarser one.

    THE measurement of the panel. ``chunk`` is the granularity people pay
    engineering time for; ``call`` is the one you get for free. They differ only
    where the crossing lands inside an interruptible call, and the interruptible
    calls are the cheap ones.
    """
    sweeps = sweep_caps(run)
    chunk, call, step = sweeps["chunk"], sweeps["call"], sweeps["step"]
    same_as_call = sum(1 for a, b in zip(chunk.overruns, call.overruns) if a == b)
    same_as_step = sum(1 for a, b in zip(chunk.overruns, step.overruns) if a == b)
    saved = sum(b - a for a, b in zip(chunk.overruns, call.overruns))
    return {
        "caps": len(chunk.caps),
        "chunk_equals_call": same_as_call,
        "chunk_equals_call_pct": round(100.0 * same_as_call / len(chunk.caps), 2),
        "chunk_equals_step": same_as_step,
        "cents_saved_by_chunking": saved,
        "mean_saved_per_cap": round(saved / len(chunk.caps), 2),
        "chunk_max_overrun": chunk.max_overrun,
        "call_max_overrun": call.max_overrun,
        "step_max_overrun": step.max_overrun,
        "largest_unit": run.largest_unit,
        "atomic_share": round(run.atomic_cost / run.cost, 4),
    }


def best_possible_overrun(run: Run = REFERENCE_RUN) -> int:
    """No cap on this run can ever do better than one billing unit of overshoot."""
    return run.largest_unit
