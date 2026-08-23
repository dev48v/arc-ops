"""L2 -- Cost caps. BUILT.

    Can a run be stopped mid-flight, or do I only find out on the invoice?

A ceiling that actually stops a run, not a bill you read afterwards. The whole
level is one sentence: **a cap is a number and a place, and the place is the half
nobody writes down.** ``max_cost = $5`` says nothing about what happens when the
fifth dollar is spent halfway through a tool call that cannot be interrupted.

Five things are measured rather than asserted, each with a control:

* :mod:`.observe` -- a dashboard is not a cap. Reporting granularity, aggregation
  lag and poll interval each cost money, and the cost of a *fixed* delay is not
  fixed: the same one-tick lag is worth 3 cents or 400 depending on what the run
  was doing. The control is an observer that reads once, at the end.
* :mod:`.meter` -- where you check decides what you can stop. Per-step, per-call
  and per-chunk caps are priced across every possible ceiling, and the finest one
  turns out to have the *same worst case* as the cheapest one, because the
  expensive call is the one that cannot be interrupted.
* :mod:`.estimate` -- accounting after the call cannot refuse the call. A
  pre-flight estimate can, and it is wrong in both directions: under-estimating
  admits an overrun, over-estimating refuses work that would have fitted. Both
  curves are measured, and no safety multiplier zeroes both.
* :mod:`.abort` -- a hard abort leaves partial work. Cost *per completed task*,
  the waste share, restart against a checkpointed resume, and the breakeven
  overhead. This is where L2 touches L0: a resumed run replays the step that was
  in flight, and its committed effects fire twice without an idempotency key.
* :mod:`.race` -- N workers checking one shared budget with check-then-act all
  pass, which is L0 claim race denominated in money. It also leaves the counter
  wrong, so the overspend is invisible on the meter that caused it.

Two controls ship, both selectable from ``config.yaml``:

* ``use: none`` -- :func:`arc_ops.levels.l2_cost_caps.meter.unbounded`, no cap and
  no accounting at all, which is what most agent loops actually run.
* ``use: soft_warn`` -- perfect accounting with no authority to act on it. The
  dashboard. It is not a straw man: identical work, identical prices, and a
  measured overrun.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

from .. import LevelSpec
from .meter import CHECK_POINTS, RunReport, execute, unbounded
from .run import REFERENCE_RUN, Call, Run, Step, make_fleet

SPEC = LevelSpec(
    index=2,
    slug="cost_caps",
    title="Cost caps",
    question="Can a run be stopped mid-flight, or do I only find out on the invoice?",
    teaser=(
        "A ceiling that stops a run against a dashboard that describes one. Where "
        "the cap is checked, what a pre-flight estimate costs when it is wrong, and "
        "what a hard abort throws away."
    ),
    control=(
        "soft_warn and none: the identical run with perfect accounting and no "
        "authority, and with no accounting at all, both of which produce a measured "
        "overrun on the same work."
    ),
    built=True,
    options=("hard_abort", "soft_warn", "none"),
    default="hard_abort",
)

#: ``use`` values, and what each one wires up.
USES: tuple[str, ...] = ("hard_abort", "soft_warn", "none")

#: How an aborted run is dealt with afterwards. Measured in :mod:`.abort`.
RECOVERIES: tuple[str, ...] = ("drop", "restart", "resume")

#: How a shared budget is guarded across workers. Measured in :mod:`.race`.
CONCURRENCY: tuple[str, ...] = ("check_then_act", "atomic", "sharded")


@dataclass
class CostPolicy:
    """A live cost policy: a ceiling, a place to check it, and what happens next.

    Four parts, and only the first is the thing people configure. ``max_cost_cents``
    on its own is the setting every harness has and the least load-bearing of the
    four -- it is ``check_at`` that decides what the number can actually stop.
    """

    use: str
    max_cost_cents: int
    check_at: str
    estimate_safety: Optional[int] = None
    recovery: str = "resume"
    checkpoint_overhead_cents: int = 0
    concurrency: str = "atomic"

    @property
    def enforcing(self) -> bool:
        return self.use == "hard_abort"

    @property
    def cap(self) -> Optional[int]:
        """``None`` for the unbounded control, which has no accounting at all."""
        return None if self.use == "none" else self.max_cost_cents

    def execute(self, run: Run = REFERENCE_RUN) -> RunReport:
        return execute(run, cap=self.cap, check_at=self.check_at, enforce=self.enforcing)

    def worst_case_bill(self, run: Run = REFERENCE_RUN) -> int:
        """The most this policy can ever bill on this run. Not the cap.

        For an enforcing policy it is the ceiling plus the largest indivisible
        billing unit, because that unit cannot be stopped once it has started.
        For either control it is simply the whole price of the run.
        """
        if not self.enforcing:
            return run.cost
        return min(run.cost, self.max_cost_cents + run.largest_unit)

    def as_dict(self) -> dict[str, Any]:
        return {
            "use": self.use,
            "max_cost_cents": self.max_cost_cents,
            "check_at": self.check_at,
            "estimate_safety": self.estimate_safety,
            "recovery": self.recovery,
            "checkpoint_overhead_cents": self.checkpoint_overhead_cents,
            "concurrency": self.concurrency,
            "enforcing": self.enforcing,
        }


def build(config: Mapping[str, Any]) -> CostPolicy:
    """Turn the ``l2_cost_caps`` block of the config into a live policy.

    Two settings are required and have **no default anywhere in the stack**:
    ``max_cost_cents`` and ``check_at``. The first is somebody money and the
    second is a policy decision with a bill on one side and refused work on the
    other -- exactly like L0 ``window_seconds`` and L1 ``budget_ratio``, and a
    library that picks either for you has spent your budget on your behalf.

    Both controls still have to state the ceiling they are ignoring, so a control
    row and an enforcing row are comparable numbers rather than two different
    experiments.
    """
    block = dict(config.get("l2_cost_caps", {}) or {})
    use = str(block.get("use", SPEC.default))
    if use not in USES:
        raise KeyError("l2_cost_caps.use = %r; options are %s" % (use, ", ".join(USES)))
    settings = dict(block.get("settings", {}) or {})

    ceiling = settings.get("max_cost_cents")
    if ceiling is None:
        raise KeyError(
            "l2_cost_caps.settings.max_cost_cents is required -- the ceiling is "
            "somebody money and this project refuses to pick a number for you. The "
            "controls need it too, so that ignoring it is measurable"
        )
    ceiling = int(ceiling)
    if ceiling <= 0:
        raise ValueError("max_cost_cents must be positive; a cap of zero runs nothing")

    check_at = settings.get("check_at")
    if check_at is None:
        raise KeyError(
            "l2_cost_caps.settings.check_at is required -- 'run_end' is a valid and "
            "measured answer (it is what a spend dashboard is), but it has to be "
            "chosen out loud because it decides what the cap can stop"
        )
    check_at = str(check_at)
    if check_at not in CHECK_POINTS:
        raise KeyError("check_at = %r; options are %s" % (check_at, ", ".join(CHECK_POINTS)))

    safety = settings.get("estimate_safety")
    if use == "hard_abort" and safety is None:
        raise KeyError(
            "l2_cost_caps.settings.estimate_safety is required when use = hard_abort "
            "-- a hard cap has to decide before the call, so it needs a pre-flight "
            "estimate, and how much to inflate that estimate is the trade this level "
            "measures in both directions"
        )
    if safety is not None:
        safety = int(safety)
        if safety <= 0:
            raise ValueError("estimate_safety is a percentage multiplier above zero")

    recovery = str(settings.get("recovery", "resume"))
    if recovery not in RECOVERIES:
        raise KeyError("recovery = %r; options are %s" % (recovery, ", ".join(RECOVERIES)))
    concurrency = str(settings.get("concurrency", "atomic"))
    if concurrency not in CONCURRENCY:
        raise KeyError(
            "concurrency = %r; options are %s" % (concurrency, ", ".join(CONCURRENCY))
        )
    overhead = int(settings.get("checkpoint_overhead_cents", 0))
    if overhead < 0:
        raise ValueError("a checkpoint cannot cost a negative amount")

    return CostPolicy(
        use=use,
        max_cost_cents=ceiling,
        check_at=check_at,
        estimate_safety=safety,
        recovery=recovery,
        checkpoint_overhead_cents=overhead,
        concurrency=concurrency,
    )


__all__ = [
    "SPEC",
    "USES",
    "RECOVERIES",
    "CONCURRENCY",
    "CHECK_POINTS",
    "CostPolicy",
    "build",
    "execute",
    "unbounded",
    "Call",
    "Step",
    "Run",
    "REFERENCE_RUN",
    "make_fleet",
]
