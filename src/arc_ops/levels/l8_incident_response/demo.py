"""Run every L8 measurement and print the table.

``python -m arc_ops.levels.l8_incident_response.demo``

Nothing in here is narrated. Each block runs the real code and prints what came
back, so a number on the level page, a number in the README and a number in the
test suite are the same number or the build is wrong.
"""

from __future__ import annotations

from typing import Any

from .complete import (
    control_table,
    mechanism_table,
    sweep_ambiguity,
    sweep_poll,
    sweep_threshold,
    the_leg_you_can_tune,
    the_window_that_selects_its_own_evidence,
)
from .detect import never_paged
from .draw import coin, draws
from .evidence import the_three_stores
from .fleet import corpus_stats, no_response_truth
from .respond import (
    measure,
    the_responder_is_a_queue_with_one_worker,
)
from .restart import replay_orphans, the_stop_is_not_the_end, the_two_by_two
from .rollback import (
    sweep_rollback,
    the_faster_you_caught_it_the_less_you_can_say,
    the_repair_and_the_erasure,
)
from .switch import one_switch


def _headlines(result: dict, *drop: str) -> dict:
    """Everything but the big row lists. Sorted, because this package may not
    iterate a mapping in whatever order it happens to be in -- ``one_switch``
    checks that, and this module is one of the twelve it parses."""
    skip = set(drop) or {"rows"}
    return {k: v for k, v in sorted(result.items()) if k not in skip}


def measure_all(**_kwargs: Any) -> dict:
    """Every headline number in one dict, for the tests and the page to compare."""
    return {
        "switch": one_switch(),
        "corpus": _headlines(corpus_stats(), "tasks_per_tenant", "tasks_per_kind",
                             "worst_ten_ids"),
        "truth": no_response_truth(),
        "draw": _headlines(draws(), "rows"),
        "coin": coin(),
        "headline": _headlines(the_window_that_selects_its_own_evidence(), "rows"),
        "threshold": _headlines(sweep_threshold(), "rows"),
        "queue": _headlines(the_responder_is_a_queue_with_one_worker(), "rows"),
        "legs": _headlines(the_leg_you_can_tune(), "rows"),
        "poll": _headlines(sweep_poll(), "rows"),
        "mechanisms": _headlines(mechanism_table(), "rows"),
        "rollback": _headlines(sweep_rollback(), "rows"),
        "erasure": _headlines(the_repair_and_the_erasure(), "rows"),
        "speed": _headlines(the_faster_you_caught_it_the_less_you_can_say(), "rows"),
        "stores": _headlines(the_three_stores(), "rows"),
        "two_by_two": _headlines(the_two_by_two(), "rows"),
        "after": the_stop_is_not_the_end(),
        "ambiguity": _headlines(sweep_ambiguity(), "rows"),
        "silence": _headlines(never_paged(), "silent_ids"),
        "controls": _headlines(control_table(), "rows"),
        "reference": measure(),
    }


def main() -> int:  # pragma: no cover - console output
    print("Arc Ops  -  L8 Incident response  -  every number below is computed, "
          "not quoted\n")

    door = one_switch()
    print("0. One switch, one ledger, and no clock. %d modules parsed with ast, "
          "not grepped." % door["modules"])
    print("   imports of time / datetime / threading / asyncio / random / socket: %d"
          % len(door["forbidden_imports"]))
    print("   calls to a clock, open, eval or a subprocess: %d"
          % len(door["forbidden_calls"]))
    print("   module-level imports of os, io or ast: %d  (allowed only inside "
          "one_switch)" % len(door["module_level_deferred_imports"]))
    print("   set/dict iterations with no sorted() around them: %d"
          % len(door["unsorted_iterations"]))
    print("   call sites that can stop an agent: %d, in %s"
          % (len(door["switch_call_sites"]), ", ".join(door["switch_functions"])))
    print("   call sites that record harm: %d, in %s"
          % (len(door["ledger_call_sites"]), ", ".join(door["ledger_functions"])))
    print("   Switch/Ledger subclasses: %d. halt()/charge() overrides: %d."
          % (len(door["subclasses"]), len(door["overrides"])))
    print("   there is no clock here: %s. clean: %s"
          % (door["there_is_no_clock_here"], door["clean"]))

    c = corpus_stats()
    t = no_response_truth()
    print("\n1. THE CORPUS. %d incidents on one timeline of %d ticks, %d tenants, "
          "%d kinds, peak %d live at once."
          % (c["incidents"], c["span"], c["tenants"], c["kinds"],
             c["concurrent_peak"]))
    print("   onset %d..%d, loudness %d..%d (mean %.2f), %d irreversible (%.2f%%), "
          "%d effects in flight."
          % (c["min_onset"], c["max_onset"], c["min_loudness"], c["max_loudness"],
             c["mean_loudness"], c["irreversible"],
             100.0 * c["irreversible_share"], c["in_flight_total"]))
    print("   loudness vs harm r = %+.4f, vs rate r = %+.4f, vs severity r = %+.4f "
          "-- the alert is pointed at the right thing and it is still not harm."
          % (c["loudness_harm_correlation"], c["loudness_rate_correlation"],
             c["loudness_severity_correlation"]))
    print("   nothing stops anything: harm %d, of which %d (%.2f%%) is "
          "irreversible. Worst single incident %d."
          % (t["harm"], t["irreversible_harm"], 100.0 * t["irreversible_share"],
             t["worst"]))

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
    k = coin()
    print("   and the n=2 trap this level would have walked into, on ONE "
          "generator stepped %d times: low bit %d ones (chi-square %.2f), high "
          "bit %d ones (chi-square %.2f). The BROKEN column has the better "
          "histogram: %s. The low bit alternates on every single step: %s (flip "
          "share %.4f against %.4f)."
          % (k["draws"], k["low_ones"], k["low_chi_square"], k["high_ones"],
             k["high_chi_square"], k["the_broken_column_has_the_better_histogram"],
             k["low_bit_alternates"], k["low_flip_share"], k["high_flip_share"]))

    h = the_window_that_selects_its_own_evidence()
    print("\n3. THE HEADLINE. Widen the confirmation window. Every column left of "
          "the bar is one an incident process publishes about itself.")
    print("   %-4s %6s %6s %7s %7s %8s %8s %8s %7s %10s | %6s %10s %10s %8s"
          % ("K", "pages", "false", "prec", "tickets", "mttd", "mttr", "queue",
             "slo", "recorded", "missed", "missharm", "HARM", "of ceil"))
    for row in h["rows"]:
        print("   %-4d %6d %6d %7.4f %7d %8.2f %8.2f %8.2f %7.4f %10d | %6d %10d %10d %8.4f"
              % (row["confirm_ticks"], row["pages"], row["false_pages"],
                 row["precision"], row["incidents_recorded"], row["mttd"],
                 row["mttr"], row["mean_queue_wait"], row["within_slo_share"],
                 row["recorded_harm"], row["missed"], row["missed_harm"],
                 row["harm"], row["harm_share_of_ceiling"]))
    print("   harm is lowest at K = %d (%d) and the blip in the noise is %d ticks "
          "long: matches = %s."
          % (h["best_window"], h["best_harm"], h["blip_length"],
             h["best_matches_the_blip_length"]))
    print("   from K = %d to K = %d the harm goes %d -> %d (%.2fx) while the MTTR "
          "goes %.2f -> %.2f (%.2fx better), falling at %d of the %d steps."
          % (h["best_window"], h["last_window"], h["best_harm"], h["last_harm"],
             h["harm_multiple"], h["mttr_at_best"], h["mttr_at_last"],
             h["mttr_multiple"], h["mttr_steps_down"], h["mttr_steps"]))
    print("   of the %d self-reported columns over that range: %d improve, %d are "
          "already perfect, %d gets worse (%s). Every response-time column "
          "improves: %s."
          % (len(h["self_reported_columns"]), h["improved"], h["flat"],
             h["worsened"], ", ".join(h["self_reported_columns_that_worsen"]),
             h["not_one_self_reported_column_that_worsens_is_a_response_time"]))
    print("   the harm the postmortems add up goes %d -> %d, the OPPOSITE "
          "direction to the harm: %s. Incidents nobody opened a ticket for: "
          "%d -> %d, carrying %d."
          % (h["recorded_harm_at_best"], h["recorded_harm_at_last"],
             h["recorded_harm_falls_while_harm_rises"], h["missed_at_best"],
             h["missed_at_last"], h["missed_harm_at_last"]))
    print("   harm is U-shaped in the setting and MTTR is monotone in it: %s "
          "(K=1 harm %d, best %d, K=%d harm %d)."
          % (h["harm_is_u_shaped"], h["first_harm"], h["best_harm"],
             h["last_window"], h["last_harm"]))

    th = sweep_threshold()
    print("\n4. THE OTHER KNOB, same shape. Alert threshold at K = %d."
          % th["confirm_ticks"])
    print("   %-8s %7s %8s %7s %9s %10s %9s"
          % ("thresh", "false", "tickets", "missed", "mttr", "HARM", "of ceil"))
    for row in th["rows"]:
        print("   %-8d %7d %8d %7d %9.2f %10d %9.4f"
              % (row["threshold"], row["false_pages"], row["incidents_recorded"],
                 row["missed"], row["mttr"], row["harm"],
                 row["harm_share_of_ceiling"]))
    print("   harm is lowest at %d (%d); at the quietest threshold %d it is %d "
          "(%.2fx) and the MTTR is %.2fx BETTER. Same trade both knobs: %s."
          % (th["best_threshold"], th["best_harm"], th["quietest_threshold"],
             th["quietest_harm"], th["harm_multiple"], th["mttr_multiple"],
             th["both_knobs_do_the_same_thing"]))

    q = the_responder_is_a_queue_with_one_worker()
    print("\n5. WHY THE MTTR MOVES. One on-call, and a page that turns out to be "
          "nothing costs %d ticks of them." % q["false_page_cost"])
    print("   %-4s %7s %10s %10s %10s %9s %9s %10s"
          % ("K", "false", "ticks lost", "queue wait", "decide lag", "mttr",
             "queue %", "harm"))
    for row in q["rows"]:
        print("   %-4d %7d %10d %10.2f %10.2f %9.2f %9.4f %10d"
              % (row["confirm_ticks"], row["false_pages"],
                 row["responder_ticks_on_false_pages"], row["mean_queue_wait"],
                 row["mean_decide_lag"], row["mttr"], row["queue_share_of_mttr"],
                 row["harm"]))
    print("   both legs of the MTTR fall: %s. Queue wait %.2f -> %.2f, decide lag "
          "%.2f -> %.2f -- the second one falls because the slow incidents "
          "stopped being incidents."
          % (q["both_legs_of_mttr_improve"], q["queue_wait_first"],
             q["queue_wait_last"], q["decide_lag_first"], q["decide_lag_last"]))

    a = sweep_ambiguity()
    print("\n6. IS IT THE ASSUMPTION? Sweep the ambiguity tax, including turning "
          "it off entirely.")
    print("   %-14s %8s %10s %10s %9s %9s %9s %8s"
          % ("per ambiguity", "best K", "best harm", "K12 harm", "harm x",
             "mttr best", "mttr K12", "inverts"))
    for row in a["rows"]:
        print("   %-14d %8d %10d %10d %9.2f %9.2f %9.2f %8s"
              % (row["per_ambiguity"], row["best_window"], row["best_harm"],
                 row["last_harm"], row["harm_multiple"], row["mttr_at_best"],
                 row["mttr_at_last"], row["inverts"]))
    print("   %d of %d slopes invert; it still inverts with the tax at ZERO (%s), "
          "where the only link left between loudness and response time is the "
          "queue."
          % (a["rows_that_invert"], len(a["rows"]),
             a["inverts_with_no_ambiguity_tax"]))

    legs = the_leg_you_can_tune()
    print("\n7. THE LEG YOU CAN TUNE. Time-to-stop, split, under the config-reload "
          "control at poll = %d." % legs["poll_seconds"])
    print("   %-20s %10s %10s %9s %9s" % ("leg", "total", "mean", "share", "tunable"))
    for row in legs["rows"]:
        print("   %-20s %10d %10.4f %9.4f %9s"
              % (row["leg"], row["total"], row["mean"], row["share"],
                 row["tunable"]))
    print("   the two legs anybody has a knob on are %.2f%% of the total; the "
          "biggest is %r at %.2f%%; the leg the spec names is the smallest on "
          "the board: %s."
          % (100.0 * legs["tunable_share"], legs["biggest_leg"],
             100.0 * legs["biggest_share"], legs["the_named_leg_is_the_smallest"]))

    p = sweep_poll()
    print("\n8. THE CONTROL: a stop delivered by config reload. What the poll "
          "interval buys.")
    print("   %-8s %11s %11s %10s %10s"
          % ("poll", "mean wait", "mttr", "HARM", "vs pushed"))
    for row in p["rows"]:
        print("   %-8d %11.4f %11.2f %10d %10d"
              % (row["poll_seconds"], row["mean_poll_wait"], row["mttr"],
                 row["harm"], row["harm"] - p["pushed_harm"]))
    print("   a pushed reload is byte-identical to the kill switch: %s (%d = %d). "
          "The reference interval of %d costs %d (%.2f%% of its own total); the "
          "widest costs %.2f%%."
          % (p["a_pushed_reload_equals_a_kill_switch"], p["pushed_harm"],
             p["kill_harm"], p["reference_poll"], p["reference_cost_over_pushed"],
             100.0 * p["reference_cost_share"], 100.0 * p["worst_poll_cost_share"]))

    m = mechanism_table()
    print("\n9. THE FOUR MECHANISMS at the reference alerting policy.")
    print("   %-14s %8s %10s %10s %10s %9s %9s %9s"
          % ("use", "halts", "HARM", "of ceiling", "mttr", "orphans", "dupes",
             "lost"))
    for row in m["rows"]:
        print("   %-14s %8d %10d %10.4f %10.2f %9d %9d %9d"
              % (row["mechanism"], row["halts"], row["harm"],
                 row["harm_share_of_ceiling"], row["mttr"], row["orphans"],
                 row["duplicates"], row["lost_effects"]))
    print("   the drain reports a %.2fx WORSE mttr for %.4fx the harm -- the "
          "response-time metric ranks the two stops backwards: %s."
          % (m["drain_mttr_multiple"], m["drain_harm_multiple"],
             m["mttr_ranks_the_two_stops_backwards"]))

    r = sweep_rollback()
    print("\n10. THE ROLLBACK. Same run, three restore policies.")
    print("   %-16s %10s %10s %11s %11s %11s %10s %10s"
          % ("rollback", "harm", "repaired", "collateral", "residual",
             "records lost", "explained", "full"))
    for row in r["rows"]:
        print("   %-16s %10d %10d %11d %11d %11d %10d %10d"
              % (row["mode"], row["harm"], row["repaired"], row["collateral"],
                 row["residual"], row["records_destroyed"], row["explained"],
                 row["fully_reached"]))
    print("   state and state_and_log repair EXACTLY the same damage (%d = %d): "
          "%s. The only column that moves is how many incidents can still be "
          "described: %d -> %d, at a cost of %d records."
          % (r["residual_state"], r["residual_state_and_log"],
             r["state_and_log_matches_state_on_damage"], r["explained_state"],
             r["explained_state_and_log"], r["records_destroyed"]))

    e = the_repair_and_the_erasure()
    print("\n11. THE TWO-BY-TWO NOBODY DRAWS. Restored completely, and still "
          "explicable. %d detected incidents." % e["detected"])
    for name in sorted(e["cells"]):
        print("   %-24s %d" % (name, e["cells"][name]))
    print("   the cell that cannot be occupied is %r and it holds %d. A full "
          "restore is never explicable: %s. With a log in a separate store, %d "
          "of %d are."
          % (e["the_impossible_cell"], e["impossible_cell_count"],
             e["a_full_restore_is_never_explicable"],
             e["explained_with_a_separate_log"], e["detected"]))
    print("   %d of the full restores were of irreversible work, which the "
          "rollback repaired %d of -- it deleted the record and undid nothing."
          % (e["irreversible_full_restores"], e["irreversible_repaired"]))

    s = the_faster_you_caught_it_the_less_you_can_say()
    print("\n12. AND IT IS THE FAST ONES. Split the detected incidents by whether "
          "the last checkpoint was before the onset.")
    print("   caught fast: %d incidents, mean %.2f ticks to detect, %d of them "
          "explicable afterwards, %d damage repaired, %d good effects thrown away."
          % (s["fast"], s["mean_detect_fast"], s["fast_explained"],
             s["fast_repaired"], s["fast_collateral"]))
    print("   caught slow: %d incidents, mean %.2f ticks to detect, %d of them "
          "explicable afterwards, %d damage repaired, %d good effects thrown away."
          % (s["slow"], s["mean_detect_slow"], s["slow_explained"],
             s["slow_repaired"], s["slow_collateral"]))
    print("   caught sooner explains less: %s." % s["caught_sooner_explains_less"])

    st = the_three_stores()
    print("\n13. L6's DOOR: the same run reviewed three ways, scored by L6's own "
          "answered().")
    print("   %-16s %12s %12s %14s %12s"
          % ("store", "questions", "answer rate", "no record left", "records lost"))
    for row in st["rows"]:
        print("   %-16s %12d %12.4f %14d %12d"
              % (row["mode"], row["total_questions_answered"], row["answer_rate"],
                 row["incidents_with_no_record_left"], row["records_destroyed"]))
    print("   %d of L6's review questions are lost to a restore that had already "
          "been paid for in damage terms. The tenth question %s is answerable by "
          "no schema at any width, which is L6's result, not this one."
          % (st["questions_lost"], ", ".join(st["the_tenth_question"])))

    tt = the_two_by_two()
    print("\n14. L0's AND L7's DOOR: what the kill switch left behind.")
    print("   %-14s %14s %10s %11s %11s %9s %9s %9s"
          % ("use", "on_restart", "HARM", "before", "tail", "after", "dupes",
             "lost"))
    for row in tt["rows"]:
        print("   %-14s %14s %10d %11d %11d %9d %9d %9d"
              % (row["mechanism"], row["on_restart"], row["harm"],
                 row["harm_before_stop"], row["harm_in_the_tail"],
                 row["harm_after_restart"], row["duplicates"],
                 row["lost_effects"]))
    print("   a kill switch with a keyed replay costs EXACTLY what a drain costs "
          "(%d = %d): %s. Unkeyed it costs %d more, in %d duplicate effects "
          "nobody attributes to the incident."
          % (tt["kill_keyed_harm"], tt["drain_harm"],
             tt["a_keyed_kill_costs_what_a_drain_costs"],
             tt["the_unkeyed_kill_costs_more_than_the_drain"],
             tt["duplicates_on_the_unkeyed_kill"]))
    print("   the cheapest row on the table is leaving the agent down (%d) and it "
          "is the only one that permanently loses work (%d effects): %s -- which "
          "is L7's control, one level later."
          % (tt["kill_down_harm"], tt["lost_effects_staying_down"],
             tt["the_cheapest_row_loses_work"]))

    keyed, unkeyed = replay_orphans(True), replay_orphans(False)
    after = the_stop_is_not_the_end()
    print("\n15. AND THE KEY IS MEASURED, NOT ASSERTED. L0's real store in front "
          "of the redelivery.")
    print("   %d orphans, %d had already landed, %d were pending."
          % (keyed["orphans"], keyed["already_landed"], keyed["pending"]))
    print("   keyed:   %d applied, %d suppressed. suppressed == already landed: %s."
          % (keyed["replayed_and_applied"], keyed["replayed_and_suppressed"],
             keyed["the_key_suppressed_exactly_the_landed_effects"]))
    print("   unkeyed: %d applied, %d suppressed, %d duplicates."
          % (unkeyed["replayed_and_applied"], unkeyed["replayed_and_suppressed"],
             unkeyed["duplicates"]))
    print("   at the reference settings %d of %d harm (%.2f%%) arrives AFTER the "
          "incident was closed, from %d orphans over %d stops."
          % (after["harm_after_restart"], after["harm"],
             100.0 * after["after_share"], after["orphans"],
             after["incidents_leaving_orphans"]))

    ctl = control_table()
    ref = measure()
    print("\n16. THE REFERENCE RUN, and the incidents it never heard about.")
    print("   harm %d of a %d ceiling (%.2f%% prevented), %d recorded incidents, "
          "%d never paged."
          % (ref["harm"], ref["unstopped_harm"], 100.0 * ref["prevented_share"],
             ref["incidents_recorded"], ref["missed"]))
    print("   mean loudness heard %.2f against silent %.2f."
          % (ctl["mean_loudness_heard"], ctl["mean_loudness_silent"]))
    print("   mean ticks wrong %.2f, worst %d."
          % (ref["mean_ticks_wrong"], ref["worst_ticks_wrong"]))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
