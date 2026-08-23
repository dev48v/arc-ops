"""A hard abort is not free, and this file prices what it destroys.

Stopping a run mid-flight converts money into nothing. The invoice goes down and
the work does not get done, so the honest question is not "how much did the cap
save" but **cost per completed task** -- and on a heavy-tailed workload there is a
whole band of ceilings where the cap makes that number *worse* than having no cap
at all. The fleet spends less and gets less, and the ratio moves the wrong way.

Who absorbs it is the part worth saying out loud, because it is not the budget
owner. It is whoever asked for the task that died at ninety per cent, and their
loss does not appear anywhere in the spend report that the cap was installed to
improve.

Then there is the thing that makes an abort recoverable or not:

* **restart** -- run it again from the beginning. Under the same ceiling this
  never finishes, no matter how many attempts you allow, because the second
  attempt fails in exactly the same place as the first. It is not slow recovery;
  it is a loop that bills.
* **resume** -- run it again from the last checkpoint. Every attempt makes
  progress, so a run larger than the cap completes across several windows. The
  price is a checkpoint write per step, and the breakeven is measured rather than
  assumed: resume beats restart exactly when the per-step overhead is below the
  average cost of the steps it saves.

And resume is where this level opens the L0 door. Replaying the step that was
in flight re-executes the calls inside it that had **already committed their
effects** before the abort. That is a duplicate effect caused by a cost control,
which is not a sentence you can fix at L2: it needs an idempotency key. The
measurement below imports L0 real :class:`~arc_ops.levels.l0_idempotency.effects.Ledger`
and :class:`~arc_ops.levels.l0_idempotency.handlers.GuardedHandler` and counts the
duplicate money in cents, with the key and without it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from ..l0_idempotency.effects import Ledger
from ..l0_idempotency.handlers import GuardedHandler, charge_without_key
from ..l0_idempotency.store import MemoryIdempotencyStore
from .meter import execute
from .run import Call, Run, make_fleet

WINDOW = 24 * 3600.0

#: How an aborted run is dealt with. ``drop`` is what most harnesses do.
RECOVERY_MODES: tuple[str, ...] = ("drop", "restart", "resume")


# ---------------------------------------------------------------------------
# the economics of aborting
# ---------------------------------------------------------------------------
@dataclass
class FleetOutcome:
    """One ceiling applied to the whole fleet, with the control alongside."""

    cap: Optional[int]
    check_at: str
    runs: int = 0
    completed: int = 0
    spend: int = 0
    wasted: int = 0
    overrun: int = 0
    delivered_cost: int = 0

    @property
    def aborted(self) -> int:
        return self.runs - self.completed

    @property
    def cost_per_completed(self) -> float:
        """Total spend divided by tasks actually delivered. THE number.

        Not spend, and not completion rate. A cap moves both of those in the
        direction it was installed for; this is the one that can move against it.
        """
        return self.spend / self.completed if self.completed else float("inf")

    @property
    def waste_share(self) -> float:
        return self.wasted / self.spend if self.spend else 0.0

    def as_dict(self) -> dict[str, Any]:
        cpc = self.cost_per_completed
        return {
            "cap": self.cap,
            "check_at": self.check_at,
            "runs": self.runs,
            "completed": self.completed,
            "aborted": self.aborted,
            "spend": self.spend,
            "wasted": self.wasted,
            "waste_share": round(self.waste_share, 4),
            "overrun": self.overrun,
            "cost_per_completed": -1.0 if cpc == float("inf") else round(cpc, 2),
        }


def fleet_under_cap(
    fleet: Optional[tuple[Run, ...]] = None, *, cap: Optional[int], check_at: str = "call"
) -> FleetOutcome:
    """Run every task in the fleet under one ceiling. ``cap=None`` is the control."""
    fleet = fleet if fleet is not None else make_fleet()
    out = FleetOutcome(cap=cap, check_at=check_at, runs=len(fleet))
    for run in fleet:
        report = execute(run, cap=cap, check_at=check_at)
        out.spend += report.spend
        out.overrun += report.overrun
        if report.completed:
            out.completed += 1
            out.delivered_cost += report.spend
        else:
            out.wasted += report.spend
    return out


def sweep_fleet_caps(
    caps: tuple[int, ...] = (400, 600, 800, 1000, 1200, 1500, 2000, 2500, 3000),
    *,
    fleet: Optional[tuple[Run, ...]] = None,
    check_at: str = "call",
) -> dict[str, Any]:
    """The inversion, measured: where does a cap make cost-per-task worse?

    The control is the same fleet with no ceiling at all, which completes
    everything and therefore has the cheapest possible cost per completed task on
    this workload. Every capped row is compared against it.
    """
    fleet = fleet if fleet is not None else make_fleet()
    control = fleet_under_cap(fleet, cap=None, check_at=check_at)
    rows = []
    worse = []
    for cap in caps:
        outcome = fleet_under_cap(fleet, cap=cap, check_at=check_at)
        row = outcome.as_dict()
        row["cpc_vs_control"] = round(
            outcome.cost_per_completed / control.cost_per_completed, 4
        ) if outcome.completed else -1.0
        row["spend_saved"] = control.spend - outcome.spend
        row["tasks_lost"] = control.completed - outcome.completed
        row["cents_wasted_per_task_lost"] = (
            round(outcome.wasted / row["tasks_lost"], 2) if row["tasks_lost"] else 0.0
        )
        rows.append(row)
        if outcome.completed and outcome.cost_per_completed > control.cost_per_completed:
            worse.append(cap)
    return {
        "control": control.as_dict(),
        "rows": rows,
        "caps_where_the_cap_costs_more_per_task": worse,
        "worst_cap": max(rows, key=lambda r: r["cost_per_completed"])["cap"] if rows else 0,
    }


# ---------------------------------------------------------------------------
# recovery: restart against resume
# ---------------------------------------------------------------------------
@dataclass
class Recovery:
    """One aborted run, carried to completion or not, with the bill."""

    run: str
    cap: int
    mode: str
    overhead_per_step: int
    attempts: int = 0
    spend: int = 0
    checkpoint_spend: int = 0
    completed: bool = False
    stuck: bool = False
    steps_at_first_abort: int = 0
    #: what each attempt billed. For a restart these are all the same number,
    #: which is the proof that more attempts is not slow progress but no progress.
    attempt_spends: list[int] = field(default_factory=list)

    @property
    def attempts_identical(self) -> bool:
        return len(set(self.attempt_spends)) <= 1

    @property
    def total(self) -> int:
        return self.spend + self.checkpoint_spend

    def as_dict(self) -> dict[str, Any]:
        return {
            "run": self.run,
            "cap": self.cap,
            "mode": self.mode,
            "overhead_per_step": self.overhead_per_step,
            "attempts": self.attempts,
            "spend": self.spend,
            "checkpoint_spend": self.checkpoint_spend,
            "total": self.total,
            "completed": self.completed,
            "stuck": self.stuck,
        }


def recover(
    run: Run,
    *,
    cap: int,
    mode: str,
    overhead_per_step: int = 0,
    max_attempts: int = 12,
    check_at: str = "call",
    refuse_known_oversize: bool = False,
) -> Recovery:
    """Try to finish one run under a per-attempt ceiling.

    The ceiling is per attempt, which is what a per-run or per-window budget
    actually is. Checkpoint writes are charged to ``checkpoint_spend`` and are
    deliberately **not** charged against the cap: a state write is a storage
    operation, not a model call. Saying so out loud rather than hiding it, because
    charging it both ways would flatter the resume row.

    ``refuse_known_oversize`` is the smarter resume loop: after the first attempt
    the harness *knows* what the next step costs, so it can decline to pay for a
    step it now knows is larger than the whole budget instead of buying the same
    overrun again. That turns an unbounded loop into an honest "this cannot be
    done at this ceiling", which is :func:`unsatisfiable_runs`.
    """
    if mode not in RECOVERY_MODES:
        raise KeyError("mode = %r; options are %s" % (mode, ", ".join(RECOVERY_MODES)))
    rec = Recovery(run=run.name, cap=cap, mode=mode, overhead_per_step=overhead_per_step)
    start = 0
    for _attempt in range(max_attempts):
        tail = run if start == 0 else Run(run.name, run.steps[start:])
        if refuse_known_oversize and rec.attempts and tail.steps[0].cost > cap:
            # the previous attempt already priced this step. Paying again buys the
            # identical overrun, so a cap below one indivisible step is a cap that
            # cannot be satisfied at all.
            rec.stuck = True
            break
        report = execute(tail, cap=cap, check_at=check_at)
        rec.attempts += 1
        rec.spend += report.spend
        rec.attempt_spends.append(report.spend)
        if rec.attempts == 1:
            rec.steps_at_first_abort = report.steps_done
        if report.completed:
            rec.completed = True
            if mode == "resume":
                rec.checkpoint_spend += overhead_per_step * report.steps_done
            break
        if mode == "drop":
            break
        if mode == "resume":
            rec.checkpoint_spend += overhead_per_step * report.steps_done
            if report.steps_done == 0:
                # the very next step is bigger than the whole budget: no amount of
                # resuming gets past it. A cap below the largest indivisible step
                # is a cap that cannot be satisfied.
                rec.stuck = True
                break
            start += report.steps_done
    return rec


def unsatisfiable_runs(
    *, cap: int, fleet: Optional[tuple[Run, ...]] = None
) -> dict[str, Any]:
    """Runs containing a single step bigger than the entire budget.

    No check point, no estimator and no recovery strategy gets these under the
    ceiling: the step is one indivisible purchase and it is larger than the
    budget, so the only outcomes are "overrun" and "never runs". Counted rather
    than hand-waved, because it is the floor on what a cap can promise.
    """
    fleet = fleet if fleet is not None else make_fleet()
    blocked = [r for r in fleet if max(s.cost for s in r.steps) > cap]
    return {
        "cap": cap,
        "runs": len(fleet),
        "blocked": len(blocked),
        "blocked_share": round(len(blocked) / len(fleet), 4),
        "worst_step": max((max(s.cost for s in r.steps) for r in fleet), default=0),
        "largest_unit": max((r.largest_unit for r in fleet), default=0),
    }


def compare_recovery(
    *,
    cap: int = 1200,
    overhead_per_step: int = 0,
    fleet: Optional[tuple[Run, ...]] = None,
    check_at: str = "call",
) -> dict[str, Any]:
    """Drop, restart and resume over the runs the cap actually aborts."""
    fleet = fleet if fleet is not None else make_fleet()
    aborted = [r for r in fleet if not execute(r, cap=cap, check_at=check_at).completed]
    out: dict[str, Any] = {"cap": cap, "overhead_per_step": overhead_per_step,
                           "aborted_runs": len(aborted), "fleet": len(fleet), "rows": []}
    for mode in RECOVERY_MODES:
        recs = [
            recover(r, cap=cap, mode=mode, overhead_per_step=overhead_per_step,
                    check_at=check_at)
            for r in aborted
        ]
        finished = sum(1 for r in recs if r.completed)
        total = sum(r.total for r in recs)
        out["rows"].append({
            "mode": mode,
            "runs": len(recs),
            "completed": finished,
            "never_completes": len(recs) - finished,
            "stuck": sum(1 for r in recs if r.stuck),
            "attempts": sum(r.attempts for r in recs),
            "spend": sum(r.spend for r in recs),
            "checkpoint_spend": sum(r.checkpoint_spend for r in recs),
            "total": total,
            "cost_per_completed": round(total / finished, 2) if finished else -1.0,
            "wasted": sum(r.total for r in recs if not r.completed),
            #: every attempt billed the identical amount, so the loop is not
            #: making slow progress -- it is making none
            "every_attempt_identical": all(r.attempts_identical for r in recs),
        })
    out["uncapped_cost_of_the_aborted_runs"] = sum(r.cost for r in aborted)
    return out


def checkpoint_breakeven(
    *,
    cap: int = 1200,
    overheads: tuple[int, ...] = (0, 5, 10, 20, 40, 80, 160, 200),
    fleet: Optional[tuple[Run, ...]] = None,
) -> dict[str, Any]:
    """Sweep the checkpoint overhead and find where resuming stops paying.

    Two baselines, because restart on its own is not a fair contest -- it never
    finishes at all, so any finite resume beats it trivially:

    * ``restart`` -- retry from the top under the same ceiling. Reported for
      completeness and to show the loop is unbounded.
    * ``give_up`` -- eat the wasted first attempt, then run the job again with the
      cap lifted. This is what a human does, and it is the number a checkpoint has
      to beat: the wasted prefix plus the full uncapped price.

    The crossing point is the price at which writing the state down costs more
    than the work the state saves.
    """
    fleet = fleet if fleet is not None else make_fleet()
    aborted, wasted_first = [], 0
    for run in fleet:
        report = execute(run, cap=cap, check_at="call")
        if not report.completed:
            aborted.append(run)
            wasted_first += report.spend
    restart = [recover(r, cap=cap, mode="restart") for r in aborted]
    restart_total = sum(r.total for r in restart)
    restart_done = sum(1 for r in restart if r.completed)
    uncapped = sum(r.cost for r in aborted)
    give_up_total = wasted_first + uncapped
    rows = []
    breakeven: Optional[int] = None
    for overhead in overheads:
        recs = [recover(r, cap=cap, mode="resume", overhead_per_step=overhead) for r in aborted]
        done = sum(1 for r in recs if r.completed)
        total = sum(r.total for r in recs)
        beats_giveup = total < give_up_total
        rows.append({
            "overhead_per_step": overhead,
            "completed": done,
            "total": total,
            "checkpoint_spend": sum(r.checkpoint_spend for r in recs),
            "cost_per_completed": round(total / done, 2) if done else -1.0,
            "beats_restart": done > restart_done or (done == restart_done
                                                     and total < restart_total),
            "beats_giving_up": beats_giveup,
            "premium_over_uncapped": round(total / uncapped, 4) if uncapped else 0.0,
        })
        if not beats_giveup and breakeven is None:
            breakeven = overhead
    checkpoints = sum(r.checkpoint_spend for r in
                      [recover(r, cap=cap, mode="resume", overhead_per_step=1)
                       for r in aborted])
    return {
        "cap": cap,
        "aborted_runs": len(aborted),
        "restart_completed": restart_done,
        "restart_total": restart_total,
        "wasted_first_attempt": wasted_first,
        "uncapped_cost": uncapped,
        "give_up_total": give_up_total,
        "checkpoints_written": checkpoints,
        "rows": rows,
        "first_overhead_that_loses": breakeven,
        #: solved rather than searched: the overhead at which resume equals give-up
        "exact_breakeven": (give_up_total - rows[0]["total"]) // checkpoints if checkpoints else 0,
    }


# ---------------------------------------------------------------------------
# the L0 door: a resumed run must not re-do effects
# ---------------------------------------------------------------------------
def _call_plan(run: Run) -> list[tuple[int, int, Call]]:
    """Every call in order, tagged with the step it belongs to."""
    out: list[tuple[int, int, Call]] = []
    for si, step in enumerate(run.steps):
        for ci, call in enumerate(step.calls):
            out.append((si, ci, call))
    return out


def _request(run: Run, step_index: int, call: Call) -> dict[str, Any]:
    """The intent this call represents. Stable across a replay -- that is the point."""
    return {
        "operation": "settle",
        "resource": "run:%s/step:%d/call:%s" % (run.name, step_index, call.name),
        "actor": "cost-capped-agent",
        "payload": {"amount_cents": call.effect_cents, "currency": "USD"},
    }


@dataclass
class ReplayScore:
    """What a recovery did to the world, with an idempotency key and without one."""

    mode: str
    guarded: bool
    runs: int = 0
    replayed_calls: int = 0
    duplicate_effects: int = 0
    duplicate_cents: int = 0
    intended_cents: int = 0
    charged_cents: int = 0
    rows: list[dict[str, Any]] = field(default_factory=list)

    @property
    def overcharge_cents(self) -> int:
        return self.charged_cents - self.intended_cents

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "guarded": self.guarded,
            "runs": self.runs,
            "replayed_calls": self.replayed_calls,
            "duplicate_effects": self.duplicate_effects,
            "duplicate_cents": self.duplicate_cents,
            "intended_cents": self.intended_cents,
            "charged_cents": self.charged_cents,
            "overcharge_cents": self.overcharge_cents,
        }


def replay_effects(
    *,
    cap: int = 1200,
    mode: str = "resume",
    guarded: bool = False,
    fleet: Optional[tuple[Run, ...]] = None,
    check_at: str = "call",
) -> ReplayScore:
    """Abort the fleet, recover it, and count the effects that happened twice.

    Only the first recovery attempt is replayed here, because that is where the
    duplicate lives and adding more attempts only multiplies the same number. The
    ledger is L0 real one and ``guarded=True`` puts L0 real key in front of it;
    nothing about the recovery logic changes between the two rows.
    """
    fleet = fleet if fleet is not None else make_fleet()
    score = ReplayScore(mode=mode, guarded=guarded)
    ledger = Ledger()
    store = MemoryIdempotencyStore(WINDOW)
    guard = GuardedHandler(ledger=ledger, store=store, inner=charge_without_key)

    def commit(run: Run, step_index: int, call: Call) -> bool:
        """Perform the effect. True when a NEW effect landed."""
        if call.effect_cents == 0:
            return False
        request = _request(run, step_index, call)
        if guarded:
            return bool(guard(request).executed)
        charge_without_key(ledger, request)
        return True

    for run in fleet:
        first = execute(run, cap=cap, check_at=check_at)
        if first.completed:
            continue
        score.runs += 1
        plan = _call_plan(run)
        done = plan[: first.calls_done]
        for step_index, _ci, call in done:
            commit(run, step_index, call)
            score.intended_cents += call.effect_cents
        if mode == "drop":
            continue
        # where the recovery re-enters the run
        resume_from = 0 if mode == "restart" else first.steps_done
        replayed = [(si, ci, c) for (si, ci, c) in done if si >= resume_from]
        for step_index, _ci, call in replayed:
            score.replayed_calls += 1
            if commit(run, step_index, call):
                score.duplicate_effects += 1
                score.duplicate_cents += call.effect_cents
        score.rows.append({
            "run": run.name,
            "steps_done": first.steps_done,
            "calls_done": first.calls_done,
            "replayed": len(replayed),
        })
    score.charged_cents = sum(ledger.balances.values())
    return score


def replay_matrix(
    *, cap: int = 1200, fleet: Optional[tuple[Run, ...]] = None
) -> dict[str, dict[str, Any]]:
    """The two-by-two: recovery mode against L0 key, present or absent.

    Read the diagonal, the same way L0 and L1 do. Resuming from a checkpoint cuts
    the duplicate down to the step that was in flight; only the key removes it.
    Neither mechanism substitutes for the other -- a key does nothing about the
    money a restart re-spends, and a checkpoint does nothing about the effect the
    replayed step commits twice.
    """
    fleet = fleet if fleet is not None else make_fleet()
    out: dict[str, dict[str, Any]] = {}
    for mode in ("restart", "resume"):
        for guarded in (False, True):
            label = "%s_%s" % (mode, "keyed" if guarded else "unkeyed")
            out[label] = replay_effects(
                cap=cap, mode=mode, guarded=guarded, fleet=fleet
            ).as_dict()
    return out
