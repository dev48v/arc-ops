"""Run every L7 measurement and print the table.

``python -m arc_ops.levels.l7_queues.demo``

Nothing in here is narrated. Each block runs the real code and prints what came
back, so a number on the level page, a number in the README and a number in the
test suite are the same number or the build is wrong.
"""

from __future__ import annotations

from typing import Any

from .complete import (
    control_table,
    measure,
    sweep_lease,
    sweep_redeliveries,
    the_broker_cannot_see_the_damage,
    the_dead_letter_queue_is_not_a_list_of_lost_work,
    the_lease_is_a_timeout_on_the_service_time,
    the_lock_trades_corruption_for_duplication,
    what_the_lock_needs_from_the_lease,
)
from .dedupe import keys_do_not_help_the_control, the_two_by_two
from .draw import draws
from .execute import REFERENCE_LEASE, REFERENCE_MAX_REDELIVERIES, REFERENCE_WORKERS
from .latency import fairness
from .locks import one_lease
from .work import corpus_stats


def _headlines(result: dict, *drop: str) -> dict:
    """Everything but the big row lists. Sorted, because this package may not
    iterate a mapping in whatever order it happens to be in -- ``one_lease``
    checks that, and this module is one of the ten it parses."""
    skip = set(drop) or {"rows"}
    return {k: v for k, v in sorted(result.items()) if k not in skip}


def measure_all(**_kwargs: Any) -> dict:
    """Every headline number in one dict, for the tests and the page to compare."""
    return {
        "door": one_lease(),
        "corpus": _headlines(corpus_stats(), "tasks_per_resource", "tasks_per_tenant"),
        "draw": _headlines(draws(), "rows"),
        "headline": _headlines(the_broker_cannot_see_the_damage(), "rows"),
        "dlq": _headlines(the_dead_letter_queue_is_not_a_list_of_lost_work(),
                          "reference", "control"),
        "lease": _headlines(sweep_lease(), "rows"),
        "floor": _headlines(the_lease_is_a_timeout_on_the_service_time(), "rows"),
        "lock": _headlines(the_lock_trades_corruption_for_duplication(), "rows"),
        "lock_lease": _headlines(what_the_lock_needs_from_the_lease(), "rows"),
        "redeliveries": _headlines(sweep_redeliveries(), "rows"),
        "fair": _headlines(fairness(), "rows"),
        "two_by_two": _headlines(the_two_by_two(), "cells"),
        "control_key": keys_do_not_help_the_control(),
        "controls": _headlines(control_table(), "rows"),
        "reference": measure(lease_seconds=REFERENCE_LEASE,
                             max_redeliveries=REFERENCE_MAX_REDELIVERIES,
                             workers=REFERENCE_WORKERS),
    }


def main() -> int:  # pragma: no cover - console output
    print("Arc Ops  -  L7 Queues & concurrency  -  every number below is computed, "
          "not quoted\n")

    door = one_lease()
    print("0. One door, one write, and no threads. %d modules parsed with ast, "
          "not grepped." % door["modules"])
    print("   imports of threading / asyncio / queue / time / random / socket: %d"
          % len(door["forbidden_imports"]))
    print("   calls to a clock, a real lock, open or eval: %d"
          % len(door["forbidden_calls"]))
    print("   module-level imports of os, io or ast: %d  (allowed only inside "
          "one_lease)" % len(door["module_level_deferred_imports"]))
    print("   set/dict iterations with no sorted() around them: %d"
          % len(door["unsorted_iterations"]))
    print("   call sites taking a message off the queue: %d, in %s"
          % (len(door["door_call_sites"]), ", ".join(door["door_functions"])))
    print("   call sites changing the world: %d, in %s"
          % (len(door["write_call_sites"]), ", ".join(door["write_functions"])))
    print("   Broker subclasses: %d. take() overrides: %d."
          % (len(door["broker_subclasses"]), len(door["take_overrides"])))
    print("   there is no concurrency here: %s. clean: %s"
          % (door["there_is_no_concurrency_here"], door["clean"]))

    c = corpus_stats()
    print("\n1. THE CORPUS. %d tasks, %d tenants, %d shared resources, %d kinds."
          % (c["tasks"], c["tenants"], c["resources"], c["kinds"]))
    print("   service ticks: min %d, median %d, mean %.4f, p90 %d, p99 %d, max %d."
          % (c["min_service"], c["median_service"], c["mean_service"],
             c["p90_service"], c["p99_service"], c["max_service"]))
    print("   %d tasks are slow (%.2f%%); %d are irreversible (%.2f%%)."
          % (c["slow_tasks"], 100.0 * c["slow_share"], c["irreversible"],
             100.0 * c["irreversible_share"]))
    print("   the hottest resource is %s with %d of %d tasks (%.2f%%); the largest "
          "tenant is %s with %.2f%%."
          % (c["hottest_resource"], c["hottest_resource_tasks"], c["tasks"],
             100.0 * c["hottest_resource_share"], c["largest_tenant"],
             100.0 * c["largest_tenant_share"]))
    print("   run serially, one task at a time, the eight resources end at %d."
          % c["expected_total"])

    d = draws()
    print("\n2. THE DRAW, four ways, %d values each. The histogram everybody runs, "
          "and the serial test almost nobody does." % d["draws"])
    print("   %-26s %12s %8s %14s %14s"
          % ("seed and reduction", "chi-square", "passes", "parity flips",
             "rising pairs"))
    for row in d["rows"]:
        print("   %-26s %12.2f %8s %14.4f %14.4f"
              % (row["name"], row["chi_square"], row["passes_histogram"],
                 row["parity_flip_share"], row["rising_share"]))
    print("   %d of four pass the chi-square at %.3f; %d pass the serial test. The "
          "LOWEST chi-square is %r."
          % (d["columns_that_pass_the_histogram"], d["critical_chi_square"],
             d["columns_that_pass_the_serial_test"], d["lowest_chi_square_column"]))

    h = the_broker_cannot_see_the_damage()
    print("\n3. THE HEADLINE. Widen the worker pool. Hold everything else. Watch "
          "which column moves.")
    print("   %-8s %10s %8s %8s %8s %8s %8s %9s %9s %9s %9s %8s"
          % ("workers", "deliveries", "redeliv", "expiries", "deadltr", "dup",
             "once", "lost upd", "double", "state err", "makespan", "p99"))
    for row in h["rows"]:
        print("   %-8d %10d %8d %8d %8d %8d %8d %9d %9d %9d %9d %8d"
              % (row["workers"], row["deliveries"], row["redeliveries"],
                 row["expiries"], row["dead_letters"], row["duplicate_applies"],
                 row["applied_exactly_once"], row["lost_updates"],
                 row["double_execution_events"], row["state_error"],
                 row["makespan"], row["p99"]))
    print("   the broker's report is IDENTICAL across the first %d widths: %s"
          % (h["identical_widths"], h["broker_signature"]))
    print("   over those same %d widths the lost updates go %d -> %d, about %.2f "
          "per extra worker."
          % (h["identical_widths"], h["lost_at_one_worker"],
             h["lost_at_the_last_identical_width"],
             h["mean_lost_updates_per_extra_worker"]))
    print("   the first width where any broker number moves is %s, and it is the "
          "same width as the first time two workers run one message at once (%s)."
          % (h["first_width_where_the_broker_moves"],
             h["first_width_with_a_double_execution"]))
    print("   double executions across the whole identical block: %d. tasks applied "
          "exactly once: %d at EVERY width."
          % (h["double_executions_in_the_identical_block"], h["exactly_once_value"]))
    print("   one worker is the only correct width: %s -- and it takes %d ticks "
          "against %d (%.2fx)."
          % (h["one_worker_is_the_only_correct_width"], h["makespan_at_one_worker"],
             h["makespan_at_the_last_identical_width"], h["speedup"]))
    print("   and one worker has the WORST state error on the sweep (%d): %s. The "
          "lowest is %d at %d workers, which has %d lost updates -- two failures "
          "with opposite signs cancel, so a single 'how wrong is the data' number "
          "ranks the perfectly serialised run last."
          % (h["state_error_at_one_worker"], h["and_one_worker_has_the_worst_state_error"],
             h["lowest_state_error"], h["lowest_state_error_width"],
             h["lowest_state_error_lost_updates"]))

    q = the_dead_letter_queue_is_not_a_list_of_lost_work()
    ref, ctl = q["reference"], q["control"]
    print("\n4. THE DEAD-LETTER QUEUE. The reference against the lease-free control.")
    print("   %-22s %12s %12s" % ("", "lease (ref)", "no lease (ctl)"))
    for label, a, b in (
        ("dead letters", ref["dead_letters"], ctl["dead_letters"]),
        ("of those, ran anyway", ref["dead_lettered_but_applied"],
         ctl["dead_lettered_but_applied"]),
        ("tasks never applied", ref["never_applied"], ctl["never_applied"]),
        ("applied exactly once", ref["applied_exactly_once"], ctl["applied_exactly_once"]),
        ("duplicate applies", ref["duplicate_applies"], ctl["duplicate_applies"]),
        ("lost updates", ref["lost_updates"], ctl["lost_updates"]),
        ("redeliveries", ref["redeliveries"], ctl["redeliveries"]),
        ("worker deaths", ref["deaths"], ctl["deaths"]),
        ("makespan", ref["makespan"], ctl["makespan"]),
    ):
        print("   %-22s %12d %12d" % (label, a, b))
    print("   every dead letter had already run: %s. the reference loses nothing: %s."
          % (q["every_dead_letter_ran"], q["the_reference_loses_nothing"]))
    print("   and the dead-letter queue is EXACTLY the %d tasks whose service time "
          "exceeds the lease: %s -- a set you can compute before running anything, "
          "holding zero failures."
          % (q["tasks_slower_than_the_lease"],
             q["the_dead_letter_queue_is_exactly_the_slow_tasks"]))
    print("   the control reports no failures at all: %s, and it is the only one of "
          "the two that loses work: %s (%d tasks: %s)."
          % (q["the_control_reports_no_failures"],
             q["the_control_is_the_one_that_loses_work"], ctl["never_applied"],
             ", ".join(ctl["never_applied_ids"][:6])
             + ("..." if len(ctl["never_applied_ids"]) > 6 else "")))
    print("   %d of the reference's redeliveries were FALSE (%.2f%%): the worker was "
          "alive and about to finish. %d were true."
          % (ref["false_redeliveries"], 100.0 * ref["false_redelivery_share"],
             ref["true_redeliveries"]))
    print("   %d acknowledgements arrived after the lease had already gone. peak "
          "in-flight %d against %d workers: %s."
          % (q["acks_that_arrived_after_the_lease_had_gone"], ref["max_inflight"],
             q["workers"], q["worker_count_beaten_by_inflight"]))

    s = sweep_lease()
    print("\n5. THE LEASE. Every visibility timeout, at %d workers. Row 0 is the "
          "lease-free control." % s["workers"])
    print("   %-8s %8s %8s %8s %8s %8s %8s %9s %9s %9s %8s %8s"
          % ("lease", "slow>L", "redeliv", "false", "deadltr", "dup", "once",
             "lost upd", "never", "state err", "makespan", "p99"))
    for row in s["rows"]:
        print("   %-8d %8d %8d %8d %8d %8d %8d %9d %9d %9d %8d %8d"
              % (row["lease_seconds"], row["service_over_the_lease"],
                 row["redeliveries"], row["false_redeliveries"], row["dead_letters"],
                 row["duplicate_applies"], row["applied_exactly_once"],
                 row["lost_updates"], row["never_applied"], row["state_error"],
                 row["makespan"], row["p99"]))
    print("   every number the broker reports improves monotonically as the lease "
          "grows: %s." % s["broker_numbers_improve_monotonically"])
    print("   the service time p99 is %d and the max is %d. at the p99 the run "
          "still duplicates %d applies and gets %d of %d exactly once; at the max "
          "it duplicates %d."
          % (s["p99_service"], s["max_service"], s["duplicates_at_the_p99"],
             s["exactly_once_at_the_p99"], c["tasks"],
             s["duplicates_at_the_max"]))
    print("   the safe lease is the MAXIMUM, not a percentile: %s. first clean "
          "lease %s. only %d tasks are over the p99 and they are enough."
          % (s["the_safe_lease_is_the_maximum_not_a_percentile"],
             s["first_clean_lease"], s["tasks_over_the_p99"]))
    print("   no lease fixes a lost update: lowest across the sweep %d, and the "
          "lease-free control has %d."
          % (s["lowest_lost_updates"], s["control_lost_updates"]))
    print("   best makespan %d at lease %d; the longest lease costs %d, because a "
          "dead worker's message waits the whole lease."
          % (s["best_makespan"], s["best_makespan_lease"],
             s["makespan_at_the_longest_lease"]))

    f = the_lease_is_a_timeout_on_the_service_time()
    print("\n6. WHAT A LEASE ACTUALLY IS. A timeout on the service time, with the "
          "crash rate nowhere in it.")
    print("   %-8s %16s %12s %12s %12s %10s"
          % ("lease", "tasks slower", "false", "true", "redeliveries", "false %"))
    for row in f["rows"]:
        print("   %-8d %16d %12d %12d %12d %10.4f"
              % (row["lease_seconds"], row["tasks_slower_than_the_lease"],
                 row["false_redeliveries"], row["true_redeliveries"],
                 row["redeliveries"], row["false_share"]))
    print("   every row clears the no-contention floor: %s. first lease with no "
          "slow tasks under it: %s. worst false share %.4f, at the reference %.4f."
          % (f["every_row_clears_the_floor"], f["first_lease_with_no_slow_tasks"],
             f["worst_false_share"], f["false_share_at_the_reference"]))

    lk = the_lock_trades_corruption_for_duplication()
    print("\n7. THE LOCK. One advisory lock per resource, at the reference lease.")
    print("   %-18s %9s %9s %9s %9s %9s %9s %10s %10s"
          % ("lock", "lost upd", "dup", "once", "never", "deadltr", "redeliv",
             "state err", "makespan"))
    for row in lk["rows"]:
        print("   %-18s %9d %9d %9d %9d %9d %9d %10d %10d"
              % (row["lock"], row["lost_updates"], row["duplicate_applies"],
                 row["applied_exactly_once"], row["never_applied"],
                 row["dead_letters"], row["redeliveries"], row["state_error"],
                 row["makespan"]))
    print("   the guarantee holds exactly: %s -- %d lost updates become %d."
          % (lk["the_guarantee_holds_exactly"], lk["lost_updates_without_the_lock"],
             lk["lost_updates_with_the_lock"]))
    print("   and the world ends up %.2fx further from the truth (%d -> %d), with "
          "%+d redeliveries, %+d dead letters, %.2fx the makespan and %d blocked "
          "worker-ticks."
          % (lk["state_error_multiple"], lk["state_error_without"],
             lk["state_error_with"], lk["extra_redeliveries"],
             lk["extra_dead_letters"], lk["makespan_multiple"], lk["blocked_ticks"]))
    print("   tasks applied exactly once fall %d -> %d. on_conflict = skip removes "
          "the blocking and loses %d of 240 tasks outright, after %d skips and %d "
          "dead letters."
          % (lk["exactly_once_without"], lk["exactly_once_with"],
             lk["skip_loses_tasks_outright"], lk["skip_skips"],
             lk["skip_dead_letters"]))
    print("   not one configuration on this table is correct: %s."
          % lk["no_configuration_here_is_correct"])

    wl = what_the_lock_needs_from_the_lease()
    print("\n8. WHAT THE LOCK NEEDS FROM THE LEASE. It is safe -- at a price you "
          "cannot look up.")
    print("   %-8s %9s %9s %9s %9s %10s %10s"
          % ("lease", "lost upd", "dup", "once", "deadltr", "makespan", "blocked"))
    for row in wl["rows"]:
        print("   %-8d %9d %9d %9d %9d %10d %10d"
              % (row["lease_seconds"], row["lost_updates"], row["duplicate_applies"],
                 row["applied_exactly_once"], row["dead_letters"], row["makespan"],
                 row["blocked_ticks"]))
    print("   first clean lease without the lock %s (= the max service time %d); "
          "with the lock %s -- %.2fx longer, because the lease has to cover the "
          "waiting as well as the work."
          % (wl["first_clean_lease_without_the_lock"], wl["max_service"],
             wl["first_clean_lease_with_the_lock"], wl["multiple"]))
    print("   and correctness still costs %.2fx the best makespan (%d against %d)."
          % (wl["what_correctness_costs_in_makespan"], wl["makespan_when_clean"],
             wl["best_makespan_without_the_lock"]))

    rd = sweep_redeliveries()
    print("\n9. THE REDELIVERY LIMIT. L1's max_retries, at the queue layer.")
    print("   %-10s %9s %9s %9s %9s %9s %10s %10s"
          % ("max_redel", "deadltr", "dl ran", "dup", "once", "never", "lost upd",
             "makespan"))
    for row in rd["rows"]:
        print("   %-10d %9d %9d %9d %9d %9d %10d %10d"
              % (row["max_redeliveries"], row["dead_letters"],
                 row["dead_lettered_but_applied"], row["duplicate_applies"],
                 row["applied_exactly_once"], row["never_applied"],
                 row["lost_updates"], row["makespan"]))
    print("   the dead-letter count is FLAT at %d for every limit from 1 to %d: %s. "
          "tasks applied exactly once are flat at %d from limit %s."
          % (rd["dead_letter_value"], rd["limits"][-1], rd["dead_letters_are_flat"],
             rd["exactly_once_value"], rd["exactly_once_is_flat_from"]))
    print("   over the same range duplicate applies go %d -> %d (%.2fx), lost "
          "updates %d -> %d and the makespan %.2fx. The knob moves the damage and "
          "nothing else."
          % (rd["duplicates_at_one"], rd["duplicates_at_the_top"],
             rd["duplicate_multiple"], rd["lost_updates_at_one"],
             rd["lost_updates_at_the_top"], rd["makespan_multiple"]))
    print("   turning it off entirely loses %d tasks and STILL writes %d dead "
          "letters, %d of which had already run."
          % (rd["turning_it_off_loses_work"], rd["turning_it_off_still_dead_letters"],
             rd["and_most_of_those_had_run"]))

    fr = fairness()
    print("\n10. FAIR SHARE. Round-robin by tenant against arrival order.")
    print("   %-10s %8s %8s %8s %14s %10s %s"
          % ("scheduler", "p50", "p99", "makespan", "irreversible p99", "spread",
             "per-tenant p99"))
    for row in fr["rows"]:
        spread = max(row["tenants"].values()) - min(row["tenants"].values())
        print("   %-10s %8d %8d %8d %14d %10d %s"
              % (row["scheduler"], row["p50"], row["p99"], row["makespan"],
                 row["irreversible_p99"], spread,
                 " ".join("%s %d" % (k, row["tenants"][k])
                          for k in sorted(row["tenants"]))))
    print("   tenants hold %s tasks. fair share narrows the per-tenant p99 spread: "
          "%s -- %d under fifo against %d under fair."
          % (", ".join("%s %d" % (k, fr["tenant_counts"][k]) for k in fr["tenants"]),
             fr["fair_narrows_the_tenant_spread"], fr["fifo_spread"],
             fr["fair_spread"]))
    print("   the largest tenant (%s) pays %+d ticks of p99 and the smallest (%s) "
          "gains %d."
          % (fr["largest_tenant"], fr["largest_tenant_pays"], fr["smallest_tenant"],
             fr["smallest_tenant_gains"]))
    print("   fair share helps the irreversible work: %s -- p99 %d under fifo "
          "against %d under fair (%+d)."
          % (fr["fair_helps_the_urgent_work"], fr["fifo_irreversible_p99"],
             fr["fair_irreversible_p99"], fr["irreversible_p99_delta"]))
    print("   because the urgent work is spread by KIND, not by tenant: %s."
          % ", ".join("%s %d" % (k, v) for k, v in
                      sorted(fr["and_the_urgent_work_is_spread_by_kind_not_by_tenant"]
                             .items())))

    t = the_two_by_two()
    print("\n11. THE L0 DOOR. An idempotency key and an advisory lock, all four ways.")
    print("   %-8s %-8s %9s %11s %9s %9s %10s %9s %10s"
          % ("L0 key", "lock", "dup", "suppressed", "lost upd", "never", "state err",
             "correct", "makespan"))
    for cell in t["cells"]:
        print("   %-8s %-8s %9d %11d %9d %9d %10d %9s %10d"
              % (cell["keyed"], cell["locking"], cell["duplicate_applies"],
                 cell["suppressed_writes"], cell["lost_updates"],
                 cell["never_applied"], cell["state_error"], cell["correct"],
                 cell["makespan"]))
    print("   clean cells on this table: %d of 4. only both is correct: %s."
          % (t["n_clean"], t["only_both_is_correct"]))
    print("   the key removes every duplicate (%d suppressed): %s. the lock removes "
          "every lost update: %s, and does nothing for duplicates: %s."
          % (t["duplicates_the_key_suppressed"], t["the_key_removes_every_duplicate"],
             t["the_lock_removes_lost_updates"], t["the_lock_does_nothing_for_duplicates"]))
    print("   the key ALSO moves the lost updates, %d of them (%s) -- not by finding "
          "a collision but by writing %d fewer times. and the state error gets "
          "WORSE for it, %d -> %d (%s), because the two failures had opposite signs."
          % (t["lost_updates_the_key_removes_by_writing_less"],
             t["the_key_also_moves_the_lost_updates"],
             t["duplicates_the_key_suppressed"], t["state_error_neither"],
             t["state_error_key_only"], t["and_the_state_error_gets_worse"]))
    print("   exactly one lost update disappears per suppressed write: %s. That is "
          "the whole mechanism -- a write that never happens cannot clobber one."
          % t["one_lost_update_removed_per_suppressed_write"])
    ck = keys_do_not_help_the_control()
    print("   on the lease-free control the same key suppresses %d writes and "
          "changes nothing: %s (state error %d either way). There are no "
          "redeliveries there to dedupe."
          % (ck["suppressed_writes"], ck["the_key_changes_nothing_here"],
             ck["state_error_without"]))

    ct = control_table()
    print("\n12. THE CONTROLS. All three implementations, %d tasks, serial answer %d."
          % (ct["tasks"], ct["expected_total"]))
    print("   %-16s %9s %9s %9s %9s %9s %10s %10s %9s"
          % ("use", "once", "dup", "lost upd", "never", "deadltr", "state err",
             "makespan", "correct"))
    for row in ct["rows"]:
        print("   %-16s %9d %9d %9d %9d %9d %10d %10d %9s"
              % (row["use"], row["applied_exactly_once"], row["duplicate_applies"],
                 row["lost_updates"], row["never_applied"], row["dead_letters"],
                 row["state_error"], row["makespan"], row["correct"]))
    print("   not one of them is correct: %s. the control is also the fastest: %s."
          % (ct["not_one_of_them_is_correct"], ct["the_control_is_the_fastest"]))
    print("\n   the control is use: none -- a lease-free worker pool over the same "
          "queue.")
    print("   every rate above is denominated in TASKS, not in messages, because a "
          "message is")
    print("   a thing the broker has and a task is a thing the world does.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
