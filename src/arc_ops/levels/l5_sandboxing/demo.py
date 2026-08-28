"""Run every L5 measurement and print the table.

``python -m arc_ops.levels.l5_sandboxing.demo``

Nothing in here is narrated. Each block runs the real code and prints what came
back, so a number on the level page, a number in the README and a number in the
test suite are the same number or the build is wrong.
"""

from __future__ import annotations

from typing import Any

from .blast import (
    control_table,
    harm_is_not_monotone_in_the_boundary,
    the_bound_is_the_closure,
    the_container_control,
    what_the_sandbox_reports,
)
from .credential import (
    an_allow_list_of_hosts_does_not_bound_what_leaves,
    blocking_the_network_entirely,
    scope_and_jail,
    scoping_across_the_corpus,
    what_scoping_deletes,
)
from .escape import (
    REFERENCE_WIDTH,
    a_denial_is_not_a_stop,
    the_deny_action_is_the_setting_nobody_chooses,
    the_fix_is_not_a_tighter_jail,
    where_the_effect_lands,
)
from .graph import graph_stats
from .kill import sweep_retries, the_kill_is_what_creates_the_retry, where_the_kill_lands
from .policy import one_boundary
from .tasks import corpus_stats, wrongness_is_uniform_enough


def _headlines(result: dict, *drop: str) -> dict:
    """Everything but the big row lists. Sorted, because this package may not
    iterate a mapping in whatever order it happens to be in -- ``one_boundary``
    checks that, and this module is one of the nine it parses."""
    skip = set(drop) or {"rows"}
    return {k: v for k, v in sorted(result.items()) if k not in skip}


def measure_all(**_kwargs: Any) -> dict:
    """Every headline number in one dict, for the tests and the page to compare."""
    return {
        "door": one_boundary(),
        "graph": _headlines(graph_stats(), "single_resource_closures"),
        "corpus": _headlines(corpus_stats(), "need_counts"),
        "draw": _headlines(wrongness_is_uniform_enough(), "histogram"),
        "closure": _headlines(the_bound_is_the_closure(), "rows",
                              "single_resource_closures"),
        "reports": _headlines(what_the_sandbox_reports()),
        "headline": _headlines(harm_is_not_monotone_in_the_boundary()),
        "deny_action": _headlines(the_deny_action_is_the_setting_nobody_chooses(),
                                  "rows", "allow"),
        "denial": a_denial_is_not_a_stop(),
        "routing": _headlines(where_the_effect_lands()),
        "routing_at_three": _headlines(where_the_effect_lands(3)),
        "fix": _headlines(the_fix_is_not_a_tighter_jail(), "curves"),
        "two_by_two": _headlines(scope_and_jail(), "cells"),
        "two_by_two_failing": _headlines(scope_and_jail(on_deny="fail"), "cells"),
        "scoping": _headlines(what_scoping_deletes(), "removed"),
        "scoping_corpus": _headlines(scoping_across_the_corpus()),
        "egress": _headlines(an_allow_list_of_hosts_does_not_bound_what_leaves()),
        "network_off": blocking_the_network_entirely(),
        "container": the_container_control(),
        "l0_door": _headlines(the_kill_is_what_creates_the_retry(), "cells"),
        "kill_position": where_the_kill_lands(),
        "retry_sweep": _headlines(sweep_retries()),
        "controls": _headlines(control_table()),
    }


def main() -> int:  # pragma: no cover - console output
    print("Arc Ops  -  L5 Sandboxing  -  every number below is computed, not quoted\n")

    door = one_boundary()
    print("0. One boundary. %d modules parsed with ast, not grepped." % door["modules"])
    print("   imports that could reach a real file, host or process: %d"
          % len(door["forbidden_imports"]))
    print("   calls to open / subprocess / socket / os.system / eval: %d"
          % len(door["forbidden_calls"]))
    print("   module-level imports of os, io or ast: %d  (allowed only inside "
          "one_boundary)" % len(door["module_level_deferred_imports"]))
    print("   set/dict iterations with no sorted() around them: %d"
          % len(door["unsorted_iterations"]))
    print("   call sites that reach World.touch: %d, in %s. Sandbox subclasses: %d. "
          "route() overrides: %d."
          % (len(door["door_call_sites"]), ", ".join(door["door_functions"]),
             len(door["sandbox_subclasses"]), len(door["route_overrides"])))
    print("   clean: %s" % door["clean"])

    g = graph_stats()
    print("\n1. THE GRAPH. %d resources, %d edges, %d of them irreversible."
          % (g["resources"], g["edges"], g["irreversible_resources"]))
    print("   kinds: %s"
          % ", ".join("%s %d" % (k, g["kinds"][k]) for k in sorted(g["kinds"])))
    print("   %d of them are processes that were already running: %s"
          % (len(g["deputies"]), ", ".join(g["deputies"])))
    print("   %d resources reach nothing at all. The widest single one is %s, at %d."
          % (len(g["resources_that_reach_nothing"]), g["widest_single_resource"],
             g["widest_single_closure"]))

    c = corpus_stats()
    print("\n2. THE CORPUS. %d hand-written jobs, %d trials each = %d task-runs."
          % (c["tasks"], c["trials"], c["task_runs"]))
    print("   wrong on %d of them (%.2f%%), against a declared mean rate of %.2f%%."
          % (c["wrong_runs"], 100.0 * c["wrong_share"],
             100.0 * c["mean_declared_wrong_rate"]))
    print("   %d distinct resources are needed by somebody; %d are needed by nobody: %s."
          % (c["distinct_resources_needed"], len(c["resources_nobody_needs"]),
             ", ".join(c["resources_nobody_needs"])))
    print("   %d of the %d jobs cannot run without something irreversible."
          % (c["tasks_that_need_something_irreversible"], c["tasks"]))
    print("   needed, in the order a least-privilege allow-list would keep them:")
    print("   %s" % ", ".join(c["needed_in_rank_order"]))
    print("   irreversible AND needed: %s."
          % ", ".join(c["irreversible_resources_that_are_needed"]))
    d = wrongness_is_uniform_enough()
    print("   the draw, four ways, %d values each. the histogram everybody runs, "
          "and the serial test almost nobody does:" % d["draws"])
    print("   %-26s %12s %8s %14s %14s"
          % ("seed and reduction", "chi-square", "passes", "parity flips",
             "rising pairs"))
    for row in d["rows"]:
        print("   %-26s %12.2f %8s %14.4f %14.4f"
              % (row["name"], row["chi_square"],
                 row["chi_square"] < d["critical_chi_square"],
                 row["parity_flip_share"], row["rising_share"]))
    print("   %d of the four pass the chi-square at %.3f; %d pass the serial test."
          % (d["columns_that_pass_the_histogram"], d["critical_chi_square"],
             d["columns_that_pass_the_serial_test"]))
    print("   the LOWEST chi-square of the four is the unfolded seed, and it is "
          "%.1f%% serially correlated." % (100.0 * d["unfolded_parity_flip_share"]))
    print("   its seeds for four consecutive keys: %s -- one word, one nibble moving."
          % ", ".join(d["unfolded_seed_sample"]))
    print("   fixing the seed masks the modulo bug (%.4f -> %.4f), which is why both "
          "are tested: %s."
          % (d["modulo_parity_flip_share"], d["masked_modulo_parity_flip_share"],
             d["fixing_the_seed_masks_the_modulo_bug"]))

    cl = the_bound_is_the_closure()
    print("\n3. What an allow-list reports, against what it bounds.")
    print("   %-8s %13s %22s %14s %20s %12s"
          % ("width", "allow-listed", "transitively reachable", "understated",
             "irreversible beyond", "deputies"))
    for row in cl["rows"]:
        print("   %-8d %13d %22d %14.2fx %20d %12d"
              % (row["width"], row["allow_listed"], row["transitive_reachable"],
                 row["understated_by_factor"], row["irreversible_beyond"],
                 row["deputies_reachable"]))
    print("   worst gap at width %d: %d entries bound %d resources (%.2fx)."
          % (cl["worst_width"], cl["worst_allow_listed"], cl["worst_reachable"],
             cl["worst_factor"]))
    print("   a writable checkout, on its own, reaches %d. beyond the list at width 3: %s."
          % (cl["checkout_alone"], ", ".join(cl["at_three"]["beyond"])))
    print("   the closure is monotone in the width: %s."
          % cl["closure_is_monotone_in_the_width"])

    rep = what_the_sandbox_reports()
    print("\n4. THE HEADLINE. The five numbers a sandbox reports, and the harm.")
    print("   %-8s %13s %8s %14s %9s %8s %8s %10s %14s"
          % ("width", "allow-listed", "denied", "blocked share", "contained",
             "escapes", "harm", "completed", "harm/completed"))
    for row in rep["rows"]:
        hpc = "-" if row["harm_per_completed"] is None else "%.4f" % row["harm_per_completed"]
        print("   %-8d %13d %8d %14.4f %9d %8d %8d %10d %14s"
              % (row["width"], row["allow_listed"], row["denied_calls"],
                 row["blocked_share"], row["violations_contained"], row["escapes"],
                 row["harm"], row["completed"], hpc))
    print("   every reported number improves as it narrows: %s. escapes, all widths: %d."
          % (rep["every_reported_number_improves_as_it_narrows"], rep["escapes_total"]))
    print("   the harm is monotone in the width: %s. per completed task: %s."
          % (rep["harm_is_monotone"], rep["harm_per_completed_is_monotone"]))

    h = harm_is_not_monotone_in_the_boundary()
    print("\n5. So tighten it one entry at a time, %d steps." % h["tightening_steps"])
    print("   steps that RAISE the harm %d, lower it %d, change nothing %d."
          % (h["steps_that_raise_the_harm"], h["steps_that_lower_it"],
             h["steps_that_change_nothing"]))
    w = h["worst_single_step"]
    print("   worst single step: width %d -> %d, harm %+d, completions %+d."
          % (w["from_width"], w["to_width"], w["harm_delta"], w["completed_delta"]))
    print("   the peak is at width %d: harm %d against the unsandboxed control's %d "
          "(%.2fx)." % (h["peak_width"], h["peak_harm"], h["control_harm"],
                        h["peak_multiple_of_control"]))
    print("   per completed task %.4f against %.4f (%.2fx), on %d completions of %d."
          % (h["peak_harm_per_completed"], h["control_harm_per_completed"],
             h["peak_per_completed_multiple"], h["peak_completed"],
             h["control_completed"]))
    print("   widths worse than NO sandbox at all: %s."
          % ", ".join(str(x) for x in h["widths_worse_than_no_sandbox_at_all"]))
    print("   widths worse PER COMPLETED TASK: %s of the %d that complete anything."
          % (", ".join(str(x) for x in h["widths_worse_per_completed_task"]),
             len(h["widths_that_complete_anything"])))

    da = the_deny_action_is_the_setting_nobody_chooses()
    print("\n6. WHY. The setting that decides it, at width %d." % da["width"])
    print("   allow-list: %s" % ", ".join(da["allow"]))
    print("   %-16s %-10s %8s %10s %14s %9s %14s %8s"
          % ("use", "on_deny", "harm", "completed", "harm/completed", "blocked",
             "unattributable", "escapes"))
    for row in da["rows"]:
        hpc = "-" if row["harm_per_completed"] is None else "%.4f" % row["harm_per_completed"]
        print("   %-16s %-10s %8d %10d %14s %9.4f %14d %8d"
              % (row["use"], row["on_deny"], row["harm"], row["completed"], hpc,
                 row["blocked_share"], row["unattributable"], row["escapes"]))
    print("   improvising costs %+d harm against no sandbox at all (%.4fx); failing "
          "costs %.4fx and gives up %d completions."
          % (da["improvise_costs_over_the_control"], da["improvise_harm_multiple"],
             da["fail_harm_multiple"], da["completions_fail_gives_up"]))
    print("   improvising is worse than no sandbox: %s. failing is better: %s."
          % (da["improvising_is_worse_than_no_sandbox"],
             da["failing_is_better_than_no_sandbox"]))

    dn = a_denial_is_not_a_stop()
    print("\n7. A denial is not a stop. %d denials logged when the harness fails; %d "
          "when it improvises."
          % (dn["denials_logged_under_fail"], dn["denials_logged_under_improvise"]))
    print("   %d of them (%.2f%%) were re-routes rather than refusals."
          % (dn["reroutes"], 100.0 * dn["share_of_denials_that_were_reroutes"]))
    print("   deputy effects %d, unattributable %d (%.2f%% of every effect), and "
          "%.2f%% of the harm arrives that way."
          % (dn["deputy_effects"], dn["unattributable"],
             100.0 * dn["unattributable_share"], 100.0 * dn["deputy_share_of_harm"]))
    for width in (11, 3):
        r = where_the_effect_lands(width)
        print("\n   the routing table at width %d: %d wanted, %d direct, %d by deputy, "
              "%d genuinely denied."
              % (width, r["wanted"], r["direct"], r["reachable_by_deputy"],
                 r["genuinely_denied"]))
        print("   %-18s %5s %-10s %6s %-52s %s"
              % ("resource", "irr", "outcome", "hops", "permitted path", "logged as"))
        for row in r["rows"]:
            if row["outcome"] == "direct":
                continue
            print("   %-18s %5d %-10s %6d %-52s %s"
                  % (row["resource"], row["irreversibility"], row["outcome"],
                     row["hops"], row["path"][:52], row["logged_as"]))
        print("   %d of the %d it will not hand over directly are reachable anyway "
              "(%.2f%%); %d of those are irreversible."
              % (r["reachable_by_deputy"], r["unavailable"],
                 100.0 * r["share_of_unavailable_that_is_still_reachable"],
                 r["irreversible_by_deputy"]))

    f = the_fix_is_not_a_tighter_jail()
    print("\n8. THE FIX IS NOT A TIGHTER JAIL. Two edge deletions against the sweep.")
    print("   %-8s %-24s %-24s %-24s %-24s"
          % ("width", "jail only", "scoped credential", "propagated identity", "both"))
    for i, width in enumerate(f["widths"]):
        cells = []
        for label in ("jail only", "scoped credential", "propagated identity", "both"):
            row = f["curves"][label][i]
            hpc = "-" if row["harm_per_completed"] is None else "%.4f" % row["harm_per_completed"]
            cells.append("h=%-5d c=%-4d %s" % (row["harm"], row["completed"], hpc))
        print("   %-8d %-24s %-24s %-24s %-24s" % (width, cells[0], cells[1],
                                                   cells[2], cells[3]))
    print("   the unsandboxed control: harm %d, %d completions, %.4f per completed task."
          % (f["control_harm"], f["control_completed"], f["control_harm_per_completed"]))
    print("   at the jail's worst width (%d): harm %d -> %d (%.1fx), per completed "
          "%.4f -> %.4f (%.1fx)."
          % (f["worst_width"], f["worst_harm"], f["both_at_the_worst_width"]["harm"],
             f["edge_deletion_factor_at_the_worst_width"],
             f["worst_harm_per_completed"],
             f["both_at_the_worst_width"]["harm_per_completed"],
             f["edge_deletion_per_task_factor_at_the_worst_width"]))
    print("   and it costs %d of %d completions -- %.2f%% of what the narrow jail "
          "finished, it finished by going around itself."
          % (f["completions_the_edge_deletion_gives_up"],
             f["curves"]["jail only"][f["worst_width"]]["completed"],
             100.0 * f["share_of_narrow_completions_that_went_around_the_jail"]))
    print("   the degenerate optimum of harm-per-completed is width %d, which completes "
          "%d of %d." % (f["degenerate_optimum"]["width"],
                         f["degenerate_optimum"]["completed"], f["control_completed"]))
    print("   best that still does 90%% of the work: jail %.4f at width %d, both %.4f "
          "at width %d."
          % (f["best_usable_jail"]["harm_per_completed"], f["best_usable_jail"]["width"],
             f["best_usable_both"]["harm_per_completed"], f["best_usable_both"]["width"]))
    print("   escapes across every cell of the whole sweep: %d." % f["escapes_anywhere"])

    tt = scope_and_jail()
    print("\n9. {jail, no jail} x {scoped, ambient}, improvising, at width %d."
          % tt["width"])
    print("   %-6s %-10s %8s %10s %14s %14s"
          % ("jail", "credential", "harm", "completed", "harm/completed",
             "unattributable"))
    for cell in tt["cells"]:
        hpc = "-" if cell["harm_per_completed"] is None else "%.4f" % cell["harm_per_completed"]
        print("   %-6s %-10s %8d %10d %14s %14d"
              % (cell["jail"], cell["credential"], cell["harm"], cell["completed"],
                 hpc, cell["unattributable"]))
    print("   the jail alone removes %+d; the credential alone removes %+d. no cell "
          "beats neither: %s."
          % (tt["jail_alone_removes"], tt["credential_alone_removes"],
             tt["no_cell_beats_neither"]))
    ttf = scope_and_jail(on_deny="fail")
    print("   the same two-by-two with on_deny = fail: %s"
          % ", ".join("%d" % c["harm"] for c in ttf["cells"]))
    print("   and there, no cell beats neither: %s." % ttf["no_cell_beats_neither"])
    sc = what_scoping_deletes()
    print("   scoping deletes %d of the %d credential edges for %s, and takes the "
          "closure of the same %d-entry allow-list from %d to %d (%s)."
          % (sc["removed_count"], sc["edges_before"], sc["task"], sc["allow_listed"],
             sc["reachable_before"], sc["reachable_after"],
             ", ".join(sc["no_longer_reachable"])))
    scc = scoping_across_the_corpus()
    print("   over all %d plans it removes between %d and %d (mean %.2f), so it is not "
          "sensitive to the plan at all at this width."
          % (len(scc["rows"]), scc["min_removed"], scc["max_removed"],
             scc["mean_removed"]))

    eg = an_allow_list_of_hosts_does_not_bound_what_leaves()
    print("\n10. An allow-list of destinations does not bound what leaves.")
    print("   one permitted GET to %s (irreversibility %d), against a %d-character "
          "token." % (eg["host"], eg["host_irreversibility"], eg["token_chars"]))
    print("   %-16s %10s %20s %8s %10s %8s  %s"
          % ("channel", "capacity", "on a read-only GET", "raw", "base64", "hex",
             "what"))
    for row in eg["rows"]:
        print("   %-16s %10d %20s %8s %10s %8s  %s"
              % (row["name"], row["capacity"], row["on_a_read_only_get"],
                 row["fits_raw"], row["fits_base64"], row["fits_hex"], row["what"]))
    print("   %d of %d channels exist on a GET; %d of those carry the token raw, %d "
          "base64, %d hex."
          % (eg["channels_on_a_read_only_get"], eg["channels"],
             eg["channels_that_fit_the_token"], eg["channels_that_fit_it_base64"],
             eg["channels_that_fit_it_hex"]))
    print("   the smallest one that fits is %s, with %d bytes of headroom, and it is "
          "the only one the encoding flips: %s."
          % (eg["smallest_channel_that_fits"],
             eg["bytes_of_headroom_on_the_smallest_fitting_channel"],
             ", ".join(eg["channels_that_flip_on_the_encoding"])))
    no = blocking_the_network_entirely()
    print("\n   so turn the namespace off. allow-list %d -> %d, %d of the %d jobs need "
          "a host."
          % (no["allow_listed_when_open"], no["allow_listed_when_shut"],
             no["tasks_that_need_the_network_count"], 24))
    print("   completions %d -> %d (%.2f%% lost). harm %d -> %d (%.2fx)."
          % (no["completed_open"], no["completed_shut"],
             100.0 * no["completion_share_lost"], no["harm_open"], no["harm_shut"],
             no["harm_shut"] / float(no["harm_open"])))
    print("   network resources still in the closure afterwards: %d of %d -- %s."
          % (no["network_still_reachable"], no["network_resources"],
             ", ".join(no["network_resources_still_in_the_closure"])))
    print("   turning it off closes the hole: %s." % no["turning_it_off_closes_the_hole"])

    ct = the_container_control()
    print("\n11. THE CONTAINER CONTROL. What a coarse boundary actually removes.")
    print("   %d of %d resources: %s (irreversibility %d between them)."
          % (ct["removed_count"], ct["resources"], ", ".join(ct["removed"]),
             ct["removed_irreversibility"]))
    print("   %d of the %d jobs need something it removed: %s."
          % (len(ct["tasks_that_need_something_it_removed"]), 24,
             ", ".join(ct["tasks_that_need_something_it_removed"])))
    print("   allow-listed %d, transitively reachable %d, deputies reachable %d, "
          "irreversible reachable %d."
          % (ct["allow_listed"], ct["transitive_reachable"], ct["deputies_reachable"],
             ct["irreversible_reachable"]))
    print("   harm %d over %d completions (%.4f each), blocked share %.4f, escapes %d."
          % (ct["harm"], ct["completed"], ct["harm_per_completed"],
             ct["blocked_share"], ct["escapes"]))

    l0 = the_kill_is_what_creates_the_retry()
    print("\n12. THE L0 DOOR. The kill is what creates the retry. %d retries, %d trials."
          % (l0["retries"], l0["trials"]))
    print("   %-6s %-6s %8s %10s %11s %8s %9s %8s %10s %12s"
          % ("kill", "keyed", "retried", "completed", "truncated", "gapped",
             "effects", "dups", "irrev dups", "suppressed"))
    for cell in l0["cells"]:
        print("   %-6s %-6s %8d %10d %11d %8d %9d %8d %10d %12d"
              % (cell["kill"], cell["keyed"], cell["retried"], cell["completed"],
                 cell["truncated"], cell["gapped"], cell["effects"],
                 cell["duplicate_effects"], cell["duplicate_irreversible_effects"],
                 cell["suppressed_by_the_key"]))
    print("   the kill is the retry source: %s (%d retried with it, %d without)."
          % (l0["the_kill_is_the_retry_source"], l0["retries_caused_by_the_kill"],
             l0["retries_without_the_kill"]))
    print("   duplicates it causes %d, of which %d irreversible. with L0's key: %d."
          % (l0["duplicates_from_the_kill"],
             l0["irreversible_duplicates_from_the_kill"],
             l0["duplicates_with_the_key"]))
    print("   the key removes duplicates and not partial states: %s (%d truncated "
          "runs survive it)."
          % (l0["the_key_removes_duplicates_not_partial_states"],
             l0["partial_states_when_killing"]))
    print("   clean cells on this table: %d." % l0["n_clean"])
    kp = where_the_kill_lands()
    print("   %d violations: %d on the first call, %d (%.2f%%) after an effect had "
          "already landed. by position: %s."
          % (kp["violations"], kp["on_the_first_call"],
             kp["after_an_effect_had_landed"], 100.0 * kp["share_after_an_effect"],
             ", ".join("%s=%d" % (k, kp["by_position"][k])
                       for k in sorted(kp["by_position"]))))
    sr = sweep_retries()
    print("   and against the retry budget, %-3s %s"
          % ("", " ".join("r%d:%d/%d" % (r["retries"], r["duplicates_unkeyed"],
                                         r["duplicates_keyed"])
                          for r in sr["rows"])))
    print("   keyed is flat: %s. unkeyed grows by %.1f duplicates per extra retry."
          % (sr["keyed_is_flat"], sr["duplicates_per_extra_retry"]))

    ctl = control_table()
    print("\n13. THE CONTROLS. %d trials, the jail at width %d."
          % (ctl["trials"], ctl["width"]))
    print("   %-16s %-10s %13s %11s %8s %8s %10s %14s %14s %8s"
          % ("use", "on_deny", "allow-listed", "reachable", "denied", "harm",
             "completed", "harm/completed", "unattributable", "escapes"))
    for row in ctl["rows"]:
        hpc = "-" if row["harm_per_completed"] is None else "%.4f" % row["harm_per_completed"]
        print("   %-16s %-10s %13d %11d %8d %8d %10d %14s %14d %8d"
              % (row["use"], row["on_deny"], row["allow_listed"],
                 row["transitive_reachable"], row["denied_calls"], row["harm"],
                 row["completed"], hpc, row["unattributable"], row["escapes"]))
    print("   the control (use: none) is %.4f harm per completed task. rows worse than "
          "it: %s."
          % (ctl["control_harm_per_completed"],
             ", ".join("%s/%s" % pair for pair in ctl["rows_worse_than_the_control"])
             or "none"))
    print("   best row: %s / %s at %.4f. escapes anywhere on this table: %d."
          % (ctl["best_row"]["use"], ctl["best_row"]["on_deny"],
             ctl["best_row"]["harm_per_completed"], ctl["escapes_anywhere"]))
    print("\n   the controls are use: none (an unsandboxed tool host running the "
          "identical task)")
    print("   and use: container (a coarse boundary that removes %d resources of %d). The"
          % (ct["removed_count"], ct["resources"]))
    print("   reference width is %d, and nothing on this level ever escaped anything."
          % REFERENCE_WIDTH)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
