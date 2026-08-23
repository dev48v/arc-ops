"""You cannot refuse a call whose price you only learn from the reply.

:mod:`.meter` measures caps that work by accounting: admit the next unit if what
has already been billed is inside the ceiling. That is the honest version of what
most systems do and it overruns by construction, because the decision is taken
with the wrong number -- the spend *before* the call, when what matters is the
spend *after* it.

The fix is a pre-flight estimate, and the estimate is the new problem. It is
wrong in both directions and the two directions cost completely different things:

* **under-estimate** -- the call is admitted, the cap is breached, and the money
  is gone. Counted in cents.
* **over-estimate** -- the call is refused although it would have fitted, and the
  task dies for no reason. Counted in refusals and in runs.

A false refusal is a real cost. It is the one that never appears on the invoice,
which is exactly why a level about invoices has to count it: the cap looks
perfect on the finance dashboard and the work simply did not happen. Both curves
are measured here, over the same fleet, with the same estimation errors, sweeping
only the safety multiplier the operator chose.

Two boundary cases pin the ends of the argument. An **oracle** estimator (zero
spread, safety 100) produces zero overrun *and* zero false refusals, which proves
the overruns in :mod:`.meter` are an information problem rather than an
enforcement one. And no safety multiplier whatsoever drives both to zero once the
estimator has any error at all -- that is the trade, and it is a measurement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from ..l1_retry_budgets.rng import Lcg
from .run import Call, Run, make_fleet

#: Safety multipliers, in percent, applied to the estimate before comparing it
#: to the remaining budget. 100 means "trust the estimate".
SAFETY_STEPS: tuple[int, ...] = (50, 75, 100, 125, 150, 200, 300)


def noise_table(fleet: tuple[Run, ...], *, spread: int = 60, seed: int = 20260824) -> tuple[tuple[int, ...], ...]:
    """One estimation error per call, in percent, drawn once for the whole level.

    Drawn per run from a prime-strided seed so no two runs share a stream, and
    drawn **independently of the safety multiplier** -- sweeping safety must move
    the policy, not the workload, or the two curves are not comparable.
    """
    if spread < 0 or spread > 99:
        raise ValueError("spread is a percentage error below 100")
    out: list[tuple[int, ...]] = []
    for index, run in enumerate(fleet):
        rng = Lcg(seed + index * 7919)
        row = []
        for _ in range(run.n_calls):
            row.append(100 - spread + rng.next_below(2 * spread + 1) if spread else 100)
        out.append(tuple(row))
    return tuple(out)


def estimate_for(call: Call, noise_pct: int) -> int:
    """What the pre-flight estimator believes this call will cost, in cents."""
    return call.cost * noise_pct // 100


@dataclass
class EstimateReport:
    """One run under an estimating cap. Both error directions counted separately."""

    run: str
    cap: int
    safety_pct: int
    cost: int
    spend: int = 0
    completed: bool = False
    calls_done: int = 0
    refused_at: str = ""
    #: the refusal was wrong: the call would have fitted inside the cap
    false_refusal: bool = False
    #: cents the estimator under-called on admitted calls
    under_estimated: int = 0
    over_estimated: int = 0
    #: overrun attributable to uninterruptible calls
    atomic_overrun: int = 0

    @property
    def overrun(self) -> int:
        return max(0, self.spend - self.cap)

    @property
    def wasted(self) -> int:
        return 0 if self.completed else self.spend

    def as_dict(self) -> dict[str, Any]:
        return {
            "run": self.run,
            "cap": self.cap,
            "safety_pct": self.safety_pct,
            "cost": self.cost,
            "spend": self.spend,
            "overrun": self.overrun,
            "completed": self.completed,
            "calls_done": self.calls_done,
            "refused_at": self.refused_at,
            "false_refusal": self.false_refusal,
            "under_estimated": self.under_estimated,
            "over_estimated": self.over_estimated,
            "wasted": self.wasted,
        }


def run_with_estimates(
    run: Run, noises: tuple[int, ...], *, cap: int, safety_pct: int
) -> EstimateReport:
    """A hard cap with a pre-flight estimate in front of it and accounting behind.

    Both halves are needed and neither is sufficient. The estimate is what lets a
    call be refused *before* the money leaves; the accounting is the backstop for
    when the estimate was wrong, and it is the thing that stops the run.
    """
    report = EstimateReport(run=run.name, cap=cap, safety_pct=safety_pct, cost=run.cost)
    spend = 0
    index = 0
    for step in run.steps:
        for call in step.calls:
            estimate = estimate_for(call, noises[index])
            index += 1
            guarded = estimate * safety_pct // 100
            if spend + guarded > cap:
                report.refused_at = call.name
                report.false_refusal = spend + call.cost <= cap
                report.spend = spend
                report.completed = False
                return report
            if estimate < call.cost:
                report.under_estimated += call.cost - estimate
            else:
                report.over_estimated += estimate - call.cost
            spend += call.cost
            report.calls_done += 1
            if spend > cap and not call.interruptible:
                report.atomic_overrun += min(call.cost, spend - cap)
            if spend >= cap:
                # the accounting backstop: the estimate was wrong, stop now
                report.refused_at = "accounting:%s" % call.name
                report.spend = spend
                report.completed = False
                return report
    report.spend = spend
    report.completed = True
    return report


@dataclass
class EstimateSweep:
    """The two curves, over the whole fleet, at one spread."""

    spread: int
    cap: int
    rows: list[dict[str, Any]] = field(default_factory=list)

    @property
    def zero_overrun_safety(self) -> Optional[int]:
        """The cheapest safety multiplier that removes the overrun entirely."""
        for row in self.rows:
            if row["overrun_cents"] == 0:
                return int(row["safety_pct"])
        return None

    @property
    def zero_refusal_safety(self) -> Optional[int]:
        for row in reversed(self.rows):
            if row["false_refusals"] == 0:
                return int(row["safety_pct"])
        return None

    @property
    def both_zero(self) -> bool:
        return any(r["overrun_cents"] == 0 and r["false_refusals"] == 0 for r in self.rows)

    def row_at(self, safety_pct: int) -> dict[str, Any]:
        for row in self.rows:
            if row["safety_pct"] == safety_pct:
                return row
        raise KeyError("no row at safety %d" % safety_pct)

    def as_dict(self) -> dict[str, Any]:
        return {
            "spread": self.spread,
            "cap": self.cap,
            "zero_overrun_safety": self.zero_overrun_safety,
            "zero_refusal_safety": self.zero_refusal_safety,
            "both_zero": self.both_zero,
            "rows": self.rows,
        }


def sweep_safety(
    *,
    cap: int = 1200,
    spread: int = 60,
    fleet: Optional[tuple[Run, ...]] = None,
    safeties: tuple[int, ...] = SAFETY_STEPS,
) -> EstimateSweep:
    """Both error directions, at every safety multiplier, over one fleet.

    The cap is deliberately above the median run cost, so a competent estimator
    would let most runs finish and the numbers below are the price of the
    estimator being wrong rather than the price of a mean ceiling.
    """
    fleet = fleet if fleet is not None else make_fleet()
    noises = noise_table(fleet, spread=spread)
    #: what a perfect estimator would have completed, so "runs lost to caution"
    #: is a count of tasks rather than a count of refusals
    oracle_completed = sum(1 for r in fleet if r.cost < cap)
    sweep = EstimateSweep(spread=spread, cap=cap)
    for safety in safeties:
        reports = [
            run_with_estimates(run, noises[i], cap=cap, safety_pct=safety)
            for i, run in enumerate(fleet)
        ]
        would_fit = [r for r in reports if r.false_refusal]
        sweep.rows.append({
            "safety_pct": safety,
            "completed": sum(1 for r in reports if r.completed),
            "runs_lost_to_caution": oracle_completed - sum(1 for r in reports if r.completed),
            "spend_cents": sum(r.spend for r in reports),
            "overrun_cents": sum(r.overrun for r in reports),
            "overrun_runs": sum(1 for r in reports if r.overrun),
            "atomic_overrun_cents": sum(r.atomic_overrun for r in reports),
            "false_refusals": len(would_fit),
            "false_refusal_waste": sum(r.spend for r in would_fit),
            "wasted_cents": sum(r.wasted for r in reports),
            "under_estimated_cents": sum(r.under_estimated for r in reports),
            "over_estimated_cents": sum(r.over_estimated for r in reports),
        })
    return sweep


def oracle_row(*, cap: int = 1200, fleet: Optional[tuple[Run, ...]] = None) -> dict[str, Any]:
    """A perfect estimator, to prove the overrun is an information problem.

    Zero spread, safety 100: every call is priced exactly, so the cap admits
    exactly the runs that fit and refuses exactly the ones that do not. No
    overrun, no false refusal. This row is not achievable and that is the point --
    it separates "the cap is badly built" from "the future is not known".
    """
    fleet = fleet if fleet is not None else make_fleet()
    noises = noise_table(fleet, spread=0)
    reports = [
        run_with_estimates(run, noises[i], cap=cap, safety_pct=100)
        for i, run in enumerate(fleet)
    ]
    return {
        "spread": 0,
        "safety_pct": 100,
        "completed": sum(1 for r in reports if r.completed),
        "spend_cents": sum(r.spend for r in reports),
        "overrun_cents": sum(r.overrun for r in reports),
        "false_refusals": sum(1 for r in reports if r.false_refusal),
        "wasted_cents": sum(r.wasted for r in reports),
        "runs_that_fit": sum(1 for r in fleet if r.cost < cap),
    }


def spread_matrix(
    *,
    cap: int = 1200,
    spreads: tuple[int, ...] = (0, 10, 20, 40, 60, 80),
    safeties: tuple[int, ...] = SAFETY_STEPS,
    fleet: Optional[tuple[Run, ...]] = None,
) -> list[dict[str, Any]]:
    """How much estimator quality is worth, held against how much caution is worth.

    Read it as two ways of spending the same budget: make the estimator better, or
    make the multiplier bigger. Only one of them is free of false refusals.
    """
    fleet = fleet if fleet is not None else make_fleet()
    out: list[dict[str, Any]] = []
    for spread in spreads:
        sweep = sweep_safety(cap=cap, spread=spread, fleet=fleet, safeties=safeties)
        out.append({
            "spread": spread,
            "zero_overrun_safety": sweep.zero_overrun_safety,
            "both_zero": sweep.both_zero,
            "at_100": sweep.row_at(100),
            "rows": sweep.rows,
        })
    return out
