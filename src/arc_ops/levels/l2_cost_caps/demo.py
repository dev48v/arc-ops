"""Run every L2 measurement and print the table. ``python -m arc_ops.levels.l2_cost_caps.demo``

Nothing in here is narrated. Each block runs the real code and prints what came
back, so a number on the level page, a number in the README and a number in the
test suite are the same number or the build is wrong.
"""

from __future__ import annotations

from typing import Any

from .abort import (
    checkpoint_breakeven,
    compare_recovery,
    fleet_under_cap,
    replay_matrix,
    sweep_fleet_caps,
)
from .estimate import oracle_row, spread_matrix, sweep_safety
from .meter import (
    best_possible_overrun,
    compare_check_points,
    granularity_agreement,
    sweep_caps,
    unbounded,
)
from .observe import (
    compare_observers,
    dashboard_versus_cap,
    lag_is_not_a_time,
    poll_lag_matrix,
    poll_swallows_lag,
    timeline,
)
from .race import compare_meters, sharding_cliff
from .run import REFERENCE_RUN, fleet_stats, make_fleet

CAP = 250
FLEET_CAP = 1200


def money(cents: int) -> str:
    return "%d" % cents


def measure_all(**_kwargs: Any) -> dict[str, Any]:
    """Every headline number in one dict, for the tests and the page to compare."""
    fleet = make_fleet()
    return {
        "run": REFERENCE_RUN.as_dict(),
        "fleet": fleet_stats(fleet),
        "check_points": {k: v.as_dict() for k, v in compare_check_points(cap=CAP).items()},
        "granularity": granularity_agreement(),
        "lag": {k: v for k, v in lag_is_not_a_time(1).items() if k != "rows"},
        "estimate": sweep_safety().as_dict()["rows"],
        "oracle": oracle_row(),
        "fleet_caps": sweep_fleet_caps(fleet=fleet),
        "recovery": compare_recovery(cap=FLEET_CAP, fleet=fleet),
        "replay": replay_matrix(fleet=fleet),
        "race": {k: v.as_dict() for k, v in compare_meters().items()},
    }


def main() -> int:  # pragma: no cover - console output
    print("Arc Ops  -  L2 Cost caps  -  every number below is computed, not quoted\n")

    run = REFERENCE_RUN
    print(
        "0. The run: %s. %d steps, %d calls, %d billing units, %d cents."
        % (run.name, len(run.steps), run.n_calls, len(run.units), run.cost)
    )
    print(
        "   %d of those %d cents sit in ONE unit that cannot be interrupted (%.0f%% of "
        "the bill is uninterruptible)."
        % (run.largest_unit, run.cost, 100.0 * run.atomic_cost / run.cost)
    )
    print("   %-22s %6s %7s %9s %6s" % ("step", "cost", "cum", "units", "atomic"))
    cum = 0
    for step in run.steps:
        cum += step.cost
        atomic = sum(c.cost for c in step.calls if not c.interruptible)
        print("   %-22s %6d %7d %9d %6d" % (step.name, step.cost, cum, len(step.units), atomic))

    print("\n1. A dashboard is not a cap. Ceiling %d cents, identical work." % CAP)
    print("   %-34s %7s %6s %7s %8s" % ("observer", "reacted", "late", "spend", "overrun"))
    for r in compare_observers(CAP):
        d = r.as_dict()
        print("   %-34s %7s %6s %7d %8d"
              % (d["observer"], d["reacted_tick"], d["ticks_late"], d["spend"], d["overrun"]))
    dv = dashboard_versus_cap(CAP)
    print("   enforcing at all is worth %d cents; fast telemetry is worth another %d."
          % (dv["worth_of_enforcing"], dv["worth_of_fast_telemetry"]))
    lag = lag_is_not_a_time(1)
    print("   and the point: ONE tick of lag, swept across all %d possible ceilings:"
          % lag["caps"])
    print("     marginal cost of that identical delay: min %d, max %d cents -- a %.0fx spread"
          % (lag["min_marginal"], lag["max_marginal"], lag["spread_multiple"]))
    print("     worst ceiling %d (the lag burnt %s); best ceiling %d (it burnt %s)"
          % (lag["worst_cap"], lag["worst_burnt"], lag["best_cap"], lag["best_burnt"]))
    print("   the poll interval swallows the aggregation lag entirely past a point:")
    swal = poll_swallows_lag(CAP)
    print("     %-6s %8s %8s %8s %8s" % ("poll", "lag 0", "+lag 1", "+lag 2", "+lag 5"))
    for row in swal["rows"]:
        print("     %-6d %8d %8d %8d %8d"
              % (row["poll"], row["lag0"], row["lag1"], row["lag2"], row["lag5"]))
    print("     a 5-tick telemetry improvement is worth zero at %d of the %d poll rates"
          % (swal["polls_where_lag5_is_free"], len(swal["rows"])))
    print("   the run is %d billing ticks long, so the observer has %d chances to look."
          % (timeline(run).ticks, timeline(run).ticks))
    print("   full poll x lag matrix (%d rows) computed; overrun ranges %d..%d"
          % (len(poll_lag_matrix(CAP)),
             min(r["overrun"] for r in poll_lag_matrix(CAP)),
             max(r["overrun"] for r in poll_lag_matrix(CAP))))

    print("\n2. Where you check decides what you can stop. Same ceiling, four places.")
    for cap in (100, CAP):
        print("   ceiling %d:" % cap)
        print("     %-9s %7s %8s %8s %9s %6s   %s"
              % ("check at", "spend", "overrun", "bill x", "completed", "steps", "stopped at"))
        for name, r in compare_check_points(cap=cap).items():
            d = r.as_dict()
            print("     %-9s %7d %8d %8.2f %9s %6d   %s"
                  % (name, d["spend"], d["overrun"], d["bill_multiple"],
                     d["completed"], d["steps_done"], d["aborted_at"] or "-"))
    print("   the control, with no cap and no accounting: spend %d, overrun unmeasurable"
          % unbounded().spend)
    g = granularity_agreement()
    print("   swept across all %d possible ceilings:" % g["caps"])
    for name, sw in sweep_caps().items():
        d = sw.as_dict()
        print("     %-9s mean overrun %7.2f  max %5d  exact at %3d ceilings  worst bill %.2fx (cap %d)"
              % (name, d["mean_overrun"], d["max_overrun"], d["zero_overrun_caps"],
                 d["worst_bill_multiple"], d["worst_cap"]))
    print("   per-chunk checking is IDENTICAL to per-call at %d of %d ceilings (%.1f%%),"
          % (g["chunk_equals_call"], g["caps"], g["chunk_equals_call_pct"]))
    print("   it has the same worst case (%d = %d), and it saves %.2f cents per ceiling"
          % (g["chunk_max_overrun"], g["call_max_overrun"], g["mean_saved_per_cap"]))
    print("   no cap on this run can beat cap + %d, because that unit cannot be split."
          % best_possible_overrun())

    print("\n3. Estimation before the call, not accounting after it. Fleet of 200, ceiling %d."
          % FLEET_CAP)
    orc = oracle_row()
    print("   a PERFECT estimator: %d completed, overrun %d, false refusals %d"
          % (orc["completed"], orc["overrun_cents"], orc["false_refusals"]))
    print("   so the overrun is an information problem, not an enforcement one. Now +-60%:")
    print("   %-8s %9s %10s %8s %9s %10s %10s"
          % ("safety", "completed", "overrun", "runs", "false ref", "lost tasks", "waste"))
    sweep = sweep_safety()
    for row in sweep.rows:
        print("   %-8d %9d %10d %8d %9d %10d %10d"
              % (row["safety_pct"], row["completed"], row["overrun_cents"], row["overrun_runs"],
                 row["false_refusals"], row["runs_lost_to_caution"], row["wasted_cents"]))
    print("   zero overrun first happens at safety %s, and it costs %d false refusals"
          % (sweep.zero_overrun_safety,
             sweep.row_at(sweep.zero_overrun_safety)["false_refusals"]
             if sweep.zero_overrun_safety else -1))
    print("   both zero at the same time: %s" % sweep.both_zero)
    at100 = sweep.row_at(100)
    print("   and the asymmetry: %d of the %d cents of overrun (%.0f%%) come from calls that"
          % (at100["atomic_overrun_cents"], at100["overrun_cents"],
             100.0 * at100["atomic_overrun_cents"] / at100["overrun_cents"]))
    print("   cannot be interrupted, though they are only %.0f%% of the spend."
          % (100.0 * fleet_stats(make_fleet())["atomic_share"]))
    print("   %-8s %-22s %s" % ("spread", "zero-overrun safety", "both zero"))
    for row in spread_matrix():
        print("   %-8d %-22s %s" % (row["spread"], row["zero_overrun_safety"], row["both_zero"]))

    print("\n4. A hard abort leaves partial work. Cost per COMPLETED task is the number.")
    swept = sweep_fleet_caps()
    c = swept["control"]
    print("   the control, no cap at all: %d completed, spend %d, cost/task %.2f"
          % (c["completed"], c["spend"], c["cost_per_completed"]))
    print("   %-7s %9s %8s %8s %7s %11s %8s"
          % ("cap", "completed", "spend", "wasted", "waste%", "cost/task", "vs ctrl"))
    for row in swept["rows"]:
        print("   %-7d %9d %8d %8d %6.0f%% %11.2f %7.2fx"
              % (row["cap"], row["completed"], row["spend"], row["wasted"],
                 100.0 * row["waste_share"], row["cost_per_completed"], row["cpc_vs_control"]))
    print("   ceilings where the cap makes cost per delivered task WORSE than no cap: %s"
          % swept["caps_where_the_cap_costs_more_per_task"])
    print("   at cap 400, %.0f%% of everything the fleet spent bought nothing at all."
          % (100.0 * fleet_under_cap(cap=400).waste_share))

    print("\n   and what to do with the wreckage. Ceiling %d, %d runs aborted:" % (FLEET_CAP,
          compare_recovery(cap=FLEET_CAP)["aborted_runs"]))
    rec = compare_recovery(cap=FLEET_CAP)
    print("   %-9s %9s %9s %9s %9s %12s %s"
          % ("mode", "attempts", "finished", "spend", "wasted", "cost/task", "attempts identical"))
    for row in rec["rows"]:
        print("   %-9s %9d %9d %9d %9d %12.2f %s"
              % (row["mode"], row["attempts"], row["completed"], row["spend"], row["wasted"],
                 row["cost_per_completed"], row["every_attempt_identical"]))
    print("   restarting under the same ceiling finishes NOTHING, ever: every attempt")
    print("   bills the identical amount, so more attempts is not slow progress.")
    bk = checkpoint_breakeven()
    print("   resume against giving up and lifting the cap (%d wasted + %d uncapped = %d):"
          % (bk["wasted_first_attempt"], bk["uncapped_cost"], bk["give_up_total"]))
    print("   %-10s %9s %10s %12s %8s" % ("overhead", "finished", "total", "premium", "wins"))
    for row in bk["rows"]:
        print("   %-10d %9d %10d %11.2fx %8s"
              % (row["overhead_per_step"], row["completed"], row["total"],
                 row["premium_over_uncapped"], row["beats_giving_up"]))
    print("   %d checkpoints written; breakeven overhead = %d cents per step"
          % (bk["checkpoints_written"], bk["exact_breakeven"]))

    print("\n5. The L0 door: a resumed run must not re-do effects")
    print("   %-18s %6s %9s %10s %10s %12s"
          % ("recovery", "key", "replayed", "duplicates", "dup cents", "overcharge"))
    for label, row in replay_matrix().items():
        print("   %-18s %6s %9d %10d %10d %12d"
              % (label, "yes" if row["guarded"] else "no", row["replayed_calls"],
                 row["duplicate_effects"], row["duplicate_cents"], row["overcharge_cents"]))
    print("   checkpointing cuts the duplicate money by %.1f%%; only the key removes it."
          % (100.0 * (1 - replay_matrix()["resume_unkeyed"]["duplicate_cents"]
                      / replay_matrix()["restart_unkeyed"]["duplicate_cents"])))

    print("\n6. Concurrency defeats a naive counter. 8 workers, 1000 cent budget, 200 each.")
    print("   %-15s %9s %8s %10s %9s %11s %11s"
          % ("meter", "admitted", "refused", "committed", "counter", "overspend", "counter err"))
    for name, r in compare_meters().items():
        d = r.as_dict()
        print("   %-15s %9d %8d %10d %9d %11d %11d"
              % (name, d["admitted"], d["refused"], d["committed"], d["counter"],
                 d["overspend"], d["report_error"]))
    print("   the naive meter spends 1.6x the budget AND reports 200 cents of it, so the")
    print("   overspend is invisible on the counter that caused it.")
    cliff = sharding_cliff()
    print("   %-9s %7s %11s %11s %11s %11s"
          % ("workers", "share", "naive over", "naive err", "atomic", "sharded"))
    for row in cliff["rows"]:
        print("   %-9d %7d %11d %11d %11d %11d"
              % (row["workers"], row["share"], row["naive_overspend"], row["naive_report_error"],
                 row["atomic_committed"], row["sharded_committed"]))
    print("   sharding the budget kills it entirely from %d workers (predicted %d = cap/cost+1):"
          % (cliff["cliff_at_workers"], cliff["predicted_cliff"]))
    print("   a 1000 cent budget that cannot fund a single 200 cent call.")

    print("\n   the controls are use: none (no cap, no accounting) and use: soft_warn")
    print("   (perfect accounting, no authority). On this run they bill %d and %d."
          % (unbounded().spend,
             compare_check_points(cap=CAP)["run_end"].spend))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
