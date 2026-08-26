"""Run every L4 measurement and print the table.

``python -m arc_ops.levels.l4_determinism.demo``

Nothing in here is narrated. Each block runs the real code and prints what came
back, so a number on the level page, a number in the README and a number in the
test suite are the same number or the build is wrong.
"""

from __future__ import annotations

from typing import Any

from .entropy import BY_LAYER, LAYERS, SOURCES, one_clock
from .harness import (
    DEFAULT_CONFIG,
    cascade_over_the_corpus,
    reproducibility_is_a_set,
    sweep_run_length,
    the_screening_test_you_would_build,
)
from .layers import (
    a_fix_is_not_monotone,
    attribution,
    escalating_on_a_tie,
    per_source,
    sweep_fleet_size,
    temperature_costs,
    the_fixable_share,
    the_ladder,
)
from .model import (
    corpus_stats,
    temperature_sweep,
    temperature_zero_is_not_determinism,
    version_drift,
)
from .replay import (
    a_replay_that_recalls_the_model,
    a_stale_tape_lies_more_often_than_it_fails,
    control_table,
    key_matrix,
    no_replay,
    seed_only,
    sweep_nonces,
    tape_survives_a_change,
    what_makes_a_payload_key_hit,
    what_the_clean_key_still_misses,
)
from .transport import retry_and_replay_are_the_same_bytes


def _headlines(result: dict, *drop: str) -> dict:
    """Everything but the big row lists. Sorted, because this package may not
    iterate a mapping in whatever order it happens to be in -- ``one_clock``
    checks that, and this module is one of the nine it parses."""
    skip = set(drop) or {"rows"}
    return {k: v for k, v in sorted(result.items()) if k not in skip}


def measure_all(**_kwargs: Any) -> dict:
    """Every headline number in one dict, for the tests and the page to compare."""
    return {
        "door": one_clock(),
        "corpus": corpus_stats(),
        "temperature_zero": _headlines(temperature_zero_is_not_determinism()),
        "temperature_sweep": _headlines(temperature_sweep()),
        "version_drift": version_drift(),
        "headline": _headlines(reproducibility_is_a_set()),
        "screening": the_screening_test_you_would_build(),
        "cascade": cascade_over_the_corpus(),
        "run_length": _headlines(sweep_run_length(), "rows", "independent_prediction"),
        "attribution": _headlines(attribution(), "cells"),
        "per_source": _headlines(per_source()),
        "fixable": the_fixable_share(),
        "ladder": _headlines(the_ladder()),
        "monotone": _headlines(a_fix_is_not_monotone()),
        "fleet_size": _headlines(sweep_fleet_size()),
        "temperature_costs": _headlines(temperature_costs()),
        "escalate": _headlines(escalating_on_a_tie(), "before", "after"),
        "keys": _headlines(key_matrix(), "cells", "reports"),
        "drift": _headlines(tape_survives_a_change()),
        "stale": _headlines(a_stale_tape_lies_more_often_than_it_fails()),
        "model_recall": _headlines(a_replay_that_recalls_the_model()),
        "payload_ladder": _headlines(what_makes_a_payload_key_hit()),
        "clean_key": what_the_clean_key_still_misses(),
        "wire": retry_and_replay_are_the_same_bytes(),
        "controls": _headlines(control_table()),
    }


def main() -> int:  # pragma: no cover - console output
    print("Arc Ops  -  L4 Determinism & replay  -  every number below is computed, "
          "not quoted\n")

    door = one_clock()
    print("0. One clock. %d modules parsed with ast, not grepped." % door["modules"])
    print("   imports of random/time/uuid/secrets/datetime: %d"
          % len(door["forbidden_imports"]))
    print("   calls to time.time / random.* / uuid4 / os.urandom: %d"
          % len(door["forbidden_calls"]))
    print("   set/dict iterations with no sorted() around them: %d"
          % len(door["unsorted_iterations"]))
    print("   sorted() call sites: %d.  entropy draw sites: %d, every one NAMED."
          % (door["sorted_calls"], door["entropy_call_sites"]))
    print("   %d sources across %d layers: %s"
          % (door["sources"], len(LAYERS),
             ", ".join("%s %d" % (ly, len(BY_LAYER[ly])) for ly in LAYERS)))
    print("   clean: %s" % door["clean"])

    stats = corpus_stats()
    print("\n1. THE CORPUS. %d hand-written cases, %d options, %d effects."
          % (stats["cases"], stats["options"], len(stats["effects"])))
    print("   %d decisive (a flip changes what happened), %d cosmetic (it changes the "
          "wording)." % (stats["decisive"], stats["cosmetic"]))
    print("   %d of the decisive ones are BALANCED -- equal evidence, two plausible "
          "actions." % stats["decisive_and_balanced"])
    print("   %d option intents collide with another option's, which is what an intent "
          "key conflates." % stats["colliding_intents"])

    z = temperature_zero_is_not_determinism()
    print("\n2. Temperature 0 removes the sampling. It does not remove the argmax.")
    print("   the band nobody chose is %d units wide (%d of prompt sensitivity on two "
          "options, %d of reduction noise on two)."
          % (z["window"], z["sensitivity"], z["noise"]))
    print("   %d of %d cases (%.1f%%) have a stable margin inside it."
          % (z["fragile"], z["cases"], 100.0 * z["fragile_rate"]))
    print("   they are NOT spread evenly: %.1f%% of the balanced cases, %.1f%% of the "
          "unbalanced ones." % (100.0 * z["balanced_fragile_rate"],
                                100.0 * z["unbalanced_fragile_rate"]))
    print("   %d of the fragile ones flip the EFFECT, and %d of those put an "
          "irreversible option on the table."
          % (z["fragile_that_flip_the_effect"], z["fragile_that_are_irreversible"]))
    print("   margins: min %d, median %d, max %d. balanced min %d, unbalanced min %d."
          % (z["min_margin"], z["median_margin"], z["max_margin"],
             z["balanced_min_margin"], z["unbalanced_min_margin"]))
    ts = temperature_sweep()
    print("   and the knob itself, as a relative band (the shape top-p has):")
    print("   %-13s %11s %14s %16s" % ("temperature", "reachable", "cases open",
                                       "irreversible open"))
    for row in ts["rows"]:
        print("   %-13d %11d %14d %16d"
              % (row["temperature"], row["reachable_options"],
                 row["cases_with_two_effects_open"],
                 row["cases_with_an_irreversible_option_open"]))
    print("   %d of %d temperatures change nothing at all; the first that opens a "
          "second effect is %s."
          % (ts["temperatures_that_change_nothing"], ts["temperatures_tried"],
             ts["first_temperature_that_opens_a_second_effect"]))

    head = reproducibility_is_a_set()
    print("\n3. THE HEADLINE. Reproducibility is not a rate. It is a set.")
    print("   %d steps (%d runs x %d, each against a fleet of %d)."
          % (head["steps"], head["run_ids"], DEFAULT_CONFIG.steps, head["fleet"]))
    print("   %d of them (%.2f%%) agree with the baseline EVERY single time."
          % (head["perfectly_reproducible_steps"], 100.0 * head["perfect_share"]))
    print("   %d of them (%.2f%%) move. They are not slightly unreliable: they run "
          "from %.4f to %.4f, mean %.4f, %d distinct rates."
          % (head["steps_that_ever_flip"], 100.0 * head["flipping_share"],
             head["worst_step_agreement"], head["best_flipping_step_agreement"],
             head["mean_agreement_of_the_flipping_steps"], head["distinct_flip_rates"]))
    print("   the number a determinism dashboard prints is the MEAN of that column: "
          "%.4f." % head["mean_step_agreement"])
    print("   steps within one point of it: %d.  flipping steps below it: %d of %d."
          % (head["steps_at_the_mean"], head["flipping_steps_below_the_mean"],
             head["steps_that_ever_flip"]))

    scr = the_screening_test_you_would_build()
    print("\n4. So build the detector. Flag the decisions whose margin is inside the "
          "band (%d)." % scr["the_margin_the_test_uses"])
    print("   one pass, no fleet, free. Scored against the set, both directions:")
    print("   flagged %d of %d steps to find %d that move."
          % (scr["flagged"], scr["steps"], scr["actually_move"]))
    print("   recall %.4f (%d of %d -- it misses NOTHING), precision %.4f, "
          "over-flags by %.2fx."
          % (scr["recall"], scr["true_positives"], scr["actually_move"],
             scr["precision"], scr["over_flags_by"]))
    print("   false negatives: %d. margins of the ones it missed: %s"
          % (scr["false_negatives"], scr["false_negative_margins"] or "-"))

    casc = cascade_over_the_corpus()
    print("\n5. THE CONTROL THAT FAILED. 'A flipped step is a different run.'")
    print("   %d diverged pairs across %d run ids." % (casc["diverged_pairs"], casc["run_ids"]))
    print("   decisions changed per pair: mean %.4f. pairs where more than one changed: %d."
          % (casc["mean_decisions_changed"], casc["pairs_where_more_than_one_decision_changed"]))
    print("   downstream steps: %d. downstream decisions that followed: %d (%.4f)."
          % (casc["downstream_steps"], casc["downstream_flips"], casc["downstream_flip_rate"]))
    print("   downstream PROMPTS that changed: %d of %d (%.4f). every pair changed its "
          "text: %s." % (casc["downstream_prompts_changed"], casc["downstream_steps"],
                         casc["downstream_prompt_change_rate"],
                         casc["every_pair_changed_its_text"]))
    print("   the cascade happened: %s" % casc["the_cascade_happened"])
    rl = sweep_run_length()
    print("   and the exponential model it implies, next to what actually happened:")
    print("   %-8s %14s %24s %16s" % ("steps", "run agreement", "p**n from the reference",
                                      "step agreement"))
    for row in rl["rows"]:
        print("   %-8d %14.4f %24.4f %16.4f"
              % (row["steps"], row["run_agreement"], row["independent_prediction"],
                 row["step_agreement"]))
    print("   rows below the prediction %d, above it %d. the curve is exponential: %s."
          % (rl["rows_below_the_independent_prediction"],
             rl["rows_above_the_independent_prediction"], rl["the_curve_is_exponential"]))

    print("\n6. WHERE IT COMES FROM. Ten named sources, one live at a time, %d runs each."
          % per_source()["runs"])
    ps = per_source()
    print("   %-16s %-10s %7s %10s %9s %10s  %s"
          % ("source", "layer", "fixable", "divergence", "text", "wire", "the fix"))
    for row in ps["rows"]:
        print("   %-16s %-10s %7s %10.4f %9.4f %10.4f  %s"
              % (row["source"], row["layer"], "yes" if row["fixable"] else "NO",
                 row["divergence"], row["text_agreement"], row["payload_agreement"],
                 row["fix"][:38]))
    print("   worst single source: %s (%.4f)."
          % (ps["worst_single_source"], ps["worst_divergence"]))
    print("   change no decision: %s" % ", ".join(ps["sources_that_change_no_decision"]))
    print("     ...of which change ONLY the wire: %s"
          % (", ".join(ps["sources_that_change_nothing_but_the_wire"]) or "none"))
    print("     ...of which change absolutely nothing: %s"
          % (", ".join(ps["sources_that_change_absolutely_nothing"]) or "none"))

    att = attribution()
    print("\n7. Three layers, frozen one subset at a time. %d cells, %d runs each."
          % (len(att["cells"]), att["runs"]))
    print("   %-34s %14s %15s %16s %10s"
          % ("frozen", "run agreement", "pair agreement", "step agreement", "divergence"))
    for cell in att["cells"]:
        print("   %-34s %14.4f %15.4f %16.4f %10.4f"
              % (", ".join(cell["frozen"]) or "(nothing)", cell["run_agreement"],
                 cell["pair_agreement"], cell["step_agreement"], cell["divergence"]))
    print("   'pair agreement' is the chance two runs of the same input agree. It does")
    print("   not depend on which recording you happened to keep, and freezing a source")
    print("   changes that recording -- so every ladder below is read off this column.")
    print("   freeze one layer and nothing else -- what it explains: %s"
          % ", ".join("%s %+.4f" % (ly, att["explains"][ly]) for ly in LAYERS))
    print("   sum of the marginals %.4f against the whole %.4f: they %s."
          % (att["sum_of_marginals"], att["the_whole"],
             "undercount" if att["marginals_undercount"] else "overcount"))
    print("   layers that explain nothing on their own: %s"
          % (", ".join(att["layers_that_explain_nothing_alone"]) or "none"))

    fix = the_fixable_share()
    print("\n8. 'It is non-deterministic because there is a model in it', as a subtraction.")
    print("   divergence with everything live      %.4f" % fix["divergence_all_live"])
    print("   divergence with your %d sources closed %.4f"
          % (fix["fixable_sources"], fix["divergence_after_your_fixes"]))
    print("   the share you own %.4f, the share left to the model %.4f."
          % (fix["share_you_own"], fix["share_left_to_the_model"]))
    print("   the three sorted() calls alone are worth %.4f of it."
          % fix["the_ordering_family_alone"])
    print("   step agreement %.4f -> %.4f, run agreement %.4f -> %.4f."
          % (fix["step_agreement_all_live"], fix["step_agreement_after_fixes"],
             fix["run_agreement_all_live"], fix["run_agreement_after_fixes"]))
    lad = the_ladder()
    print("   the fixes in the order a team does them, %d runs a rung:" % lad["runs"])
    print("   %-26s %8s %15s %15s %13s %8s"
          % ("fix", "closed", "pair agreement", "step agreement", "text", "gain"))
    for row in lad["rows"]:
        print("   %-26s %8d %15.4f %15.4f %13.4f %+8.4f"
              % (row["fix"], row["sources_closed"], row["pair_agreement"],
                 row["step_agreement"], row["text_agreement"], row["gain"]))
    print("   biggest single gain: %s (%+.4f). rungs that go BACKWARDS: %s."
          % (lad["biggest_single_gain"], lad["biggest_single_gain_value"],
             ", ".join(lad["rungs_that_go_backwards"]) or "none"))
    print("   still diverging after every fix you own: %.4f. the text still moves: %s."
          % (lad["still_diverging_at_the_end"], lad["text_still_moves_at_the_end"]))

    mono = a_fix_is_not_monotone()
    print("\n8b. THE INVERSION. The same fixes, scored per INPUT instead of in total.")
    print("   %d inputs, %d runs each. A fix that helps on average can still make more"
          % (mono["inputs"], mono["fleet"]))
    print("   of your runs less reproducible than it makes more.")
    print("   %-26s %7s %8s %11s %12s %12s"
          % ("fix", "worse", "better", "unchanged", "mean delta", "worst input"))
    for row in mono["rows"]:
        print("   %-26s %7d %8d %11d %+12.4f %+12.4f"
              % (row["fix"], row["worse"], row["better"], row["unchanged"],
                 row["mean_delta"], row["worst_delta"]))
    print("   fixes that hurt more inputs than they help: %s"
          % (", ".join(mono["fixes_that_hurt_more_inputs_than_they_help"]) or "none"))
    print("   fixes that are net negative overall: %s"
          % (", ".join(mono["fixes_that_are_net_negative"]) or "none"))
    srt = mono["the_sorted_row"]
    print("   sorted() on %s: worse on %d inputs, better on %d, worst case %+.4f."
          % ("/".join(srt["adds"]), srt["worse"], srt["better"], srt["worst_delta"]))

    fs = sweep_fleet_size()
    print("\n9. How many re-runs before the number stops flattering you.")
    print("   %-8s %14s %16s" % ("re-runs", "run agreement", "step agreement"))
    for row in fs["rows"]:
        print("   %-8d %14.4f %16.4f"
              % (row["runs"], row["run_agreement"], row["step_agreement"]))
    print("   under ten re-runs the worst error is %+.4f (at %d re-runs), and every "
          "small fleet overstates: %s."
          % (fs["worst_error_under_ten_runs"], fs["worst_small_fleet"],
             fs["small_fleets_overstate"]))
    print("   %d re-runs lands within %.4f of the truth -- by luck, and it would have "
          "been wrong at %d."
          % (fs["luckiest_small_fleet"], abs(fs["error_at_three_runs"]),
             fs["worst_small_fleet"]))
    print("   monotone: %s. stays within 2 points of the settled value from %s re-runs on."
          % (fs["monotone"], fs["settles_within_2pp_from"]))

    print("\n10. THE CASSETTE. Four keys, two miss policies, replaying the code that "
          "recorded it.")
    km = key_matrix()
    print("   %-18s %-8s %10s %10s %11s %11s %8s %8s"
          % ("key", "on_miss", "tool tape", "tool live", "model tape", "model live",
             "honest", "repro"))
    for cell in km["cells"]:
        print("   %-18s %-8s %10d %10d %11d %11d %8s %8s"
              % (cell["key_mode"], cell["on_miss"], cell["tool_from_tape"],
                 cell["tool_live"], cell["model_from_tape"], cell["model_live"],
                 cell["honest"], cell["reproduced"]))
    print("   clean cells on this table: %d. and this is the replay that proves "
          "nothing: %s." % (km["n_clean"], km["this_is_the_replay_that_proves_nothing"]))

    dr = tape_survives_a_change()
    print("\n11. THE ONE THAT MATTERS. Record with one harness, replay with the next.")
    print("   two edits, neither of which changes a decision: one extra step at the "
          "front, and one field added to the outgoing request.")
    print("   %-24s %-18s %-11s %6s %6s %9s %9s"
          % ("world", "key", "drift", "tape", "live", "wrong", "== truth"))
    for row in dr["rows"]:
        print("   %-24s %-18s %-11s %6d %6d %9d %9s"
              % (row["world"], row["key"], row["drift"], row["served_from_tape"],
                 row["called_live"], row["answers_recorded_for_something_else"],
                 row["matches_what_the_new_code_would_do"]))
    print("   keys that hit at all as it ships: %s"
          % ", ".join(dr["keys_that_hit_at_all_as_it_ships"]))
    print("   clean when nothing changed: %d. clean after an inserted step: %d."
          % (dr["clean_when_nothing_changed"], dr["clean_after_an_inserted_step"]))
    print("   cells that go silently wrong: %s"
          % ", ".join("%s/%s" % c for c in dr["cells_that_go_silently_wrong"]))
    before = dr["payload_before_the_no_op_field"]
    after = dr["payload_after_a_no_op_field"]
    print("   a field that changes NO behaviour takes the payload key's tool tape from "
          "%d to %d and leaves its model tape at %d."
          % (before["tool_from_tape"], after["tool_from_tape"], after["model_from_tape"]))
    st = a_stale_tape_lies_more_often_than_it_fails()
    print("   and the rate, over %d drifted replays per key (%s):"
          % (st["trials_per_key"], st["the_drift"]))
    print("   %-18s %10s %10s %10s %10s %14s"
          % ("key", "served", "live", "wrong", "lie rate", "bad decisions"))
    for row in st["rows"]:
        print("   %-18s %10d %10d %10d %10.4f %14d"
              % (row["key"], row["served_from_tape"], row["called_live"],
                 row["answers_recorded_for_something_else"], row["lie_rate"],
                 row["replays_whose_decisions_were_not_what_the_new_code_does"]))
    print("   keys that never lie: %s. keys that change a decision: %s."
          % (", ".join(st["keys_that_never_lie"]) or "none",
             ", ".join(st["keys_that_change_a_decision"]) or "none"))

    mr = a_replay_that_recalls_the_model()
    print("\n12. What an HTTP-level cassette records, and what it re-calls.")
    print("   %-18s %10s %11s %11s %22s" % ("key", "tool tape", "model tape",
                                            "model live", "tools-only model live"))
    for row in mr["rows"]:
        print("   %-18s %10d %11d %11d %22d"
              % (row["key"], row["tool_from_tape"], row["model_from_tape"],
                 row["model_live"], row["tools_only_model_live"]))
    print("   every HTTP-level replay re-calls the model on every step: %s (%d of %d)."
          % (mr["every_http_replay_recalls_the_model"],
             mr["http_level_replay_model_calls"], mr["steps"]))
    pl = what_makes_a_payload_key_hit()
    print("   and the ladder that makes a payload key work:")
    print("   %-26s %10s %11s %8s" % ("frozen", "tool tape", "model tape", "repro"))
    for row in pl["rows"]:
        print("   %-26s %10d %11d %8s"
              % (row["frozen"], row["tool_from_tape"], row["model_from_tape"],
                 row["reproduced"]))
    print("   hits nothing until '%s'; full tool tape at '%s'; full MODEL tape at '%s'."
          % (pl["hits_nothing_until"], pl["full_tool_tape_at"], pl["full_model_tape_at"]))
    print("   the fields you had to remove are L0's volatile list: %s."
          % ", ".join(pl["l0_volatile_fields"]))
    wire = retry_and_replay_are_the_same_bytes()
    print("   the L0 door: same intent all three %s, same payload any two %s, and the "
          "ordinal cannot separate the retry: %s."
          % (wire["same_intent_all_three"], wire["same_payload_any_two"],
             not wire["ordinal_separates_the_retry"]))
    ck = what_the_clean_key_still_misses()
    print("   what the clean key STILL misses: %d model answers off the tape, %d of "
          "them taken about a different document window."
          % (ck["model_from_tape"], ck["different_document_window"]))

    esc = escalating_on_a_tie()
    print("\n13. The only fix for a layer you do not own, and both of its columns.")
    print("   least-irreversible-on-a-tie, %d runs:" % esc["runs"])
    print("   pair agreement %.4f -> %.4f (%+.4f)"
          % (esc["pair_agreement_before"], esc["pair_agreement_after"],
             esc["determinism_gained"]))
    print("   harm steps    %d -> %d (%d removed, %.2f%%)"
          % (esc["harm_steps_before"], esc["harm_steps_after"], esc["harm_removed"],
             100.0 * esc["harm_removed_share"]))
    print("   it is a determinism fix: %s.  it is a safety fix: %s."
          % (esc["it_is_a_determinism_fix"], esc["it_is_a_safety_fix"]))
    tc = temperature_costs()
    print("   %-13s %14s %15s %16s %13s"
          % ("temperature", "run agreement", "pair agreement", "step agreement",
             "failure rate"))
    for row in tc["rows"]:
        print("   %-13d %14.4f %15.4f %16.4f %13.4f"
              % (row["temperature"], row["run_agreement"], row["pair_agreement"],
                 row["step_agreement"], row["failure_rate"]))
    print("   temperature 0 is not 1.0000: %s." % tc["zero_is_not_one"])
    vd = version_drift()
    print("   and the pin itself. %s against %s, no entropy anywhere, both "
          "deterministic:" % (vd["a"], vd["b"]))
    print("   %d of %d options changed, %d of them changed the EFFECT, %d of those "
          "were irreversible."
          % (vd["changed_option"], vd["cases"], vd["changed_effect"],
             vd["changed_irreversible"]))
    print("   newly wrong: %s. newly right: %s."
          % (", ".join(vd["newly_wrong"]) or "none", ", ".join(vd["newly_right"]) or "none"))

    ct = control_table()
    print("\n14. THE CONTROLS. %d replays each, across %d run ids."
          % (ct["replays"], ct["run_ids"]))
    print("   %-16s %10s %14s %20s %20s"
          % ("use", "replays", "reproduced", "calls off the tape", "self-checks passed"))
    for row in ct["rows"]:
        print("   %-16s %10d %14.4f %20d %20s"
              % (row["use"], row["replays"], row["reproduction_rate"],
                 row["calls_off_the_tape"], "%d of 5" % row["self_checks_passed"]))
    print("   pinning the model seed buys %+.4f over no replay at all, on %d calls "
          "off the tape." % (ct["what_the_seed_buys"],
                             ct["calls_the_control_took_off_the_tape"]))
    print("   every mode passes every self-check: %s -- and not one of the five asks "
          "how many calls came off the tape."
          % ct["every_mode_passes_every_self_check"])
    sn = sweep_nonces()
    print("   the real thing over %d second-runs: reproduced %d, tape share %.4f, "
          "live calls %d."
          % (sn["replays"], sn["reproduced"], sn["tape_share"], sn["calls_made_live"]))
    print("   one pair, printed in full -- none: %d of %d, seed_only: %d of %d, and "
          "the control's self-checks: %d of %d."
          % (no_replay()["decisions_reproduced"], no_replay()["of"],
             seed_only()["decisions_reproduced"], seed_only()["of"],
             seed_only()["self_checks_passed"], seed_only()["self_checks_total"]))
    print("\n   the controls are use: none (run it twice and diff) and use: seed_only")
    print("   (pin the model seed, replay nothing). %d of %d sources are fixable; the "
          "seed closes %d of them."
          % (sum(1 for s in SOURCES if s.fixable), len(SOURCES),
             sum(1 for s in SOURCES if not s.fixable)))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
