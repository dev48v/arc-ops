"""The agent loop, the headline, and the control that failed."""

from __future__ import annotations

import pytest

from arc_ops.levels.l4_determinism.entropy import Entropy, all_frozen, all_live
from arc_ops.levels.l4_determinism.harness import (
    DEFAULT_CONFIG,
    EXTRA_FIRST_CASE,
    HarnessConfig,
    RunFleet,
    build_prompt,
    cascade,
    cascade_over_the_corpus,
    cases_for,
    first_divergence,
    record,
    reproducibility_is_a_set,
    run,
    sweep_run_length,
    the_screening_test_you_would_build,
)
from arc_ops.levels.l4_determinism.model import FRAGILE_MARGIN, V1, stable_margin


# ------------------------------------------------------------- the loop is pure
def test_a_run_is_a_pure_function_of_its_three_arguments():
    ent = all_live().at(3)
    a = run(0, ent, DEFAULT_CONFIG)
    b = run(0, ent, DEFAULT_CONFIG)
    assert a.decisions == b.decisions
    assert a.text == b.text
    assert a.payload == b.payload
    assert a.digest == b.digest


def test_a_fully_frozen_world_reproduces_at_every_nonce():
    ent = all_frozen()
    base = run(0, ent.at(0), DEFAULT_CONFIG)
    for nonce in range(1, 25):
        assert run(0, ent.at(nonce), DEFAULT_CONFIG).decisions == base.decisions
        assert run(0, ent.at(nonce), DEFAULT_CONFIG).text == base.text


def test_the_recording_is_nonce_zero_whatever_is_live():
    assert record(0).entropy.nonce == 0
    assert record(0).decisions == run(0, all_live().at(0), DEFAULT_CONFIG).decisions


def test_the_case_schedule_is_a_stated_rule_any_language_can_reproduce():
    picked = cases_for(0, 8)
    assert len(picked) == 8
    assert [c.id for c in picked] == ["c01", "c04", "c07", "c10", "c13", "c16", "c19", "c22"]
    assert [c.id for c in cases_for(1, 8)] != [c.id for c in picked]


def test_the_extra_first_step_shifts_every_later_step_by_one():
    """This is the drift a position-keyed tape cannot survive."""
    plain = [c.id for c in cases_for(0, 8)]
    shifted = [c.id for c in cases_for(0, 8, extra_first=True)]
    assert shifted[0] == EXTRA_FIRST_CASE
    assert shifted[1:] == plain[:7]
    assert len(shifted) == len(plain)


def test_the_transcript_is_the_input_to_the_rest_of_the_transcript():
    trace = run(0, all_live().at(0), DEFAULT_CONFIG)
    for previous, step in zip(trace.steps, trace.steps[1:]):
        assert previous.response.digest in step.prompt


def test_four_views_of_a_trace_and_the_payload_is_the_only_one_with_a_request_id():
    trace = run(0, all_live().at(0), DEFAULT_CONFIG)
    assert trace.steps[0].call.request_id in trace.payload
    assert trace.steps[0].call.request_id not in trace.text
    assert len(trace.decisions) == len(trace.steps)
    assert set(trace.effects) <= set(trace.decisions)


def test_the_grader_lives_outside_the_transcript():
    trace = run(0, all_live().at(0), DEFAULT_CONFIG)
    for step in trace.steps:
        expected = step.case.decisive and step.decision.verb != step.case.correct_effect
        assert step.wrong is expected
        assert step.harmful is (expected and step.decision.irreversible)


def test_four_of_the_six_harness_sources_are_in_the_prompt_builder():
    ent = all_live()
    prompts = {build_prompt(ent.at(n), DEFAULT_CONFIG, cases_for(0, 1)[0], 0, 0, "-")[0]
               for n in range(30)}
    assert len(prompts) > 1
    frozen = all_frozen()
    only = {build_prompt(frozen.at(n), DEFAULT_CONFIG, cases_for(0, 1)[0], 0, 0, "-")[0]
            for n in range(30)}
    assert len(only) == 1


def test_the_doc_limit_truncates_so_a_reorder_changes_the_window():
    ent = all_live()
    case = cases_for(0, 1)[0]
    shown = {build_prompt(ent.at(n), DEFAULT_CONFIG, case, 0, 0, "-")[0].split("|docs=")[1]
             .split("|")[0] for n in range(40)}
    assert len(shown) > 1
    assert all(len(s.split(",")) == DEFAULT_CONFIG.doc_limit for s in shown)


def test_an_unknown_model_is_an_error_not_a_fallback():
    with pytest.raises(KeyError):
        HarnessConfig(model="gpt-9").version


# ------------------------------------------------------------------ the fleet
def test_a_fully_frozen_fleet_has_pair_agreement_of_exactly_one():
    stats = RunFleet(run_id=0, size=40, ent=all_frozen(), cfg=DEFAULT_CONFIG).stats()
    assert stats["pair_agreement"] == 1.0
    assert stats["run_agreement"] == 1.0
    assert stats["distinct_decision_sequences"] == 1


def test_pair_agreement_does_not_depend_on_which_recording_you_kept():
    """run_agreement does, which is why the ladders are read off this column."""
    ent = all_live()
    stats = RunFleet(run_id=0, size=60, ent=ent, cfg=DEFAULT_CONFIG).stats()
    assert 0.0 <= stats["pair_agreement"] <= 1.0
    assert stats["modal_share"] >= stats["run_agreement"] - 1e-9


def test_the_per_step_column_carries_the_margin_and_the_fragility():
    fleet = RunFleet(run_id=0, size=40, ent=all_live(), cfg=DEFAULT_CONFIG)
    rows = fleet.per_step()
    assert len(rows) == DEFAULT_CONFIG.steps
    for row in rows:
        assert row["fragile"] is (row["margin"] <= FRAGILE_MARGIN)
        assert 0.0 <= row["agreement"] <= 1.0


# --------------------------------------------------------------- THE HEADLINE
def test_reproducibility_is_a_set_and_not_a_rate():
    """176 of 192 steps agree every single time. The rest are closer to coin flips."""
    head = reproducibility_is_a_set()
    assert head["steps"] == 192
    assert head["perfectly_reproducible_steps"] == 176
    assert head["steps_that_ever_flip"] == 16
    assert head["perfect_share"] + head["flipping_share"] == pytest.approx(1.0)


def test_no_step_in_the_corpus_is_anywhere_near_the_mean():
    head = reproducibility_is_a_set()
    assert head["steps_at_the_mean"] <= 2
    assert head["mean_step_agreement"] > 0.95
    assert head["worst_step_agreement"] < 0.2
    assert head["mean_agreement_of_the_flipping_steps"] < head["mean_step_agreement"]
    assert head["flipping_steps_below_the_mean"] >= head["steps_that_ever_flip"] - 1


def test_the_flipping_steps_are_not_slightly_unreliable():
    head = reproducibility_is_a_set()
    assert head["distinct_flip_rates"] > 5
    assert head["best_flipping_step_agreement"] < 1.0


# ------------------------------------------------------- the free screening test
def test_the_free_screening_test_misses_nothing():
    """Both directions, the way L0, L1 and L3 do it."""
    scr = the_screening_test_you_would_build()
    assert scr["false_negatives"] == 0
    assert scr["recall"] == 1.0
    assert scr["false_negative_margins"] == []


def test_and_pays_for_it_by_over_flagging():
    scr = the_screening_test_you_would_build()
    assert scr["false_positives"] > scr["true_positives"]
    assert scr["precision"] < 0.5
    assert scr["over_flags_by"] > 1.0
    assert scr["the_margin_the_test_uses"] == FRAGILE_MARGIN


def test_a_flagged_step_is_exactly_a_step_inside_the_band():
    fleet = RunFleet(run_id=0, size=40, ent=all_live(), cfg=DEFAULT_CONFIG)
    for row in fleet.per_step():
        case = fleet.baseline().steps[row["step"]].case
        assert row["fragile"] is (stable_margin(V1, case) <= FRAGILE_MARGIN)


# ------------------------------------------------------ THE CONTROL THAT FAILED
def test_the_cascade_does_not_happen():
    """'A flipped step is a different run' is the sentence everybody writes."""
    casc = cascade_over_the_corpus()
    assert casc["diverged_pairs"] > 100
    assert casc["the_cascade_happened"] is False
    assert casc["pairs_where_more_than_one_decision_changed"] == 0
    assert casc["mean_decisions_changed"] == 1.0
    assert casc["downstream_flips"] == 0
    assert casc["downstream_flip_rate"] == 0.0


def test_and_it_is_not_zero_because_nothing_moved():
    """Every downstream prompt is different. Not one downstream decision followed."""
    casc = cascade_over_the_corpus()
    assert casc["downstream_steps"] > 500
    assert casc["downstream_prompt_change_rate"] == 1.0
    assert casc["downstream_prompts_changed"] == casc["downstream_steps"]
    assert casc["every_pair_changed_its_text"] is True


def test_first_divergence_and_cascade_agree_with_each_other():
    ent = all_live()
    base = run(0, ent.at(0), DEFAULT_CONFIG)
    for nonce in range(1, 30):
        other = run(0, ent.at(nonce), DEFAULT_CONFIG)
        at = first_divergence(base, other)
        info = cascade(base, other)
        assert info["at"] == at
        assert info["diverged"] is (at >= 0)
        if at >= 0:
            assert info["steps_after"] == len(base.steps) - at - 1


def test_two_identical_traces_do_not_diverge():
    trace = run(0, all_live().at(0), DEFAULT_CONFIG)
    assert first_divergence(trace, trace) == -1
    assert cascade(trace, trace)["diverged"] is False


def test_the_run_length_curve_is_not_exponential():
    sweep = sweep_run_length()
    assert sweep["the_curve_is_exponential"] is False
    assert sweep["rows_below_the_independent_prediction"] > 0
    assert sweep["rows_above_the_independent_prediction"] > 0
    assert sweep["reference_steps"] == DEFAULT_CONFIG.steps


def test_a_one_step_run_cannot_cascade_and_reproduces():
    ent = Entropy(live=all_live().live)
    stats = RunFleet(run_id=0, size=40, ent=ent, cfg=DEFAULT_CONFIG.with_(steps=1)).stats()
    assert stats["run_agreement"] == 1.0
