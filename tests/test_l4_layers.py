"""Three layers, the subtraction, and the fix that makes it worse."""

from __future__ import annotations

import pytest

from arc_ops.levels.l4_determinism.entropy import FIXABLE, LAYERS, ORDERING_FAMILY
from arc_ops.levels.l4_determinism.layers import (
    LADDER,
    RUN_IDS,
    SWEEP_FLEET,
    a_fix_is_not_monotone,
    attribution,
    escalating_on_a_tie,
    per_source,
    sweep_fleet_size,
    temperature_costs,
    the_fixable_share,
    the_ladder,
)


# ------------------------------------------------------------------- attribution
def test_the_eight_cells_run_from_nothing_frozen_to_everything_frozen():
    att = attribution()
    assert len(att["cells"]) == 8
    assert att["cells"][0]["frozen"] == []
    assert att["cells"][-1]["frozen"] == list(LAYERS)
    assert att["everything_frozen_agreement"] == 1.0
    assert att["cells"][-1]["divergence"] == 0.0


def test_every_cell_is_a_population_and_not_one_input():
    att = attribution()
    assert att["runs"] == len(RUN_IDS) * SWEEP_FLEET == 960
    for cell in att["cells"]:
        assert cell["runs"] == 960


def test_the_layers_are_not_additive():
    """The marginals do not add up to the whole, and pretending they do picks an owner."""
    att = attribution()
    assert att["layers_are_not_additive"] is True
    assert att["sum_of_marginals"] != pytest.approx(att["the_whole"])


def test_a_layer_can_explain_nothing_on_its_own_and_still_matter():
    att = attribution()
    assert "harness" in att["layers_that_explain_nothing_alone"]
    # freeze it together with the transport and the divergence falls anyway
    both = next(c for c in att["cells"] if c["frozen"] == ["harness", "transport"])
    none = att["cells"][0]
    assert both["divergence"] < none["divergence"]


# -------------------------------------------------------------------- per source
def test_one_row_per_source_with_three_separate_columns():
    ps = per_source()
    assert len(ps["rows"]) == 10
    for row in ps["rows"]:
        assert row["layer"] in LAYERS
        for column in ("run_agreement", "pair_agreement", "text_agreement",
                       "payload_agreement"):
            assert 0.0 <= row[column] <= 1.0


def test_request_id_changes_no_decision_no_transcript_and_every_payload():
    """The sharpest cell on the level, and the reason a payload key never hits."""
    row = next(r for r in per_source()["rows"] if r["source"] == "request_id")
    assert row["divergence"] == 0.0
    assert row["text_agreement"] == 1.0
    assert row["payload_agreement"] < 0.1
    assert row["decision_safe"] is True
    assert per_source()["sources_that_change_nothing_but_the_wire"] == ["request_id"]


def test_sampling_is_still_reachable_at_temperature_zero():
    """A zero-wide band still admits an EXACT tie, and then the sampler picks.

    Temperature 0 does not switch the sampler off. It narrows the door it comes
    through -- which is the same sentence as panel 2 from the other side.
    """
    row = next(r for r in per_source()["rows"] if r["source"] == "sampling")
    assert row["divergence"] > 0.0
    assert row["divergence"] < 0.05
    assert row["text_agreement"] == pytest.approx(row["payload_agreement"])


def test_the_worst_single_source_is_one_you_do_not_own():
    """The largest identifiable cause of disagreement is the argmax, not the harness."""
    ps = per_source()
    assert ps["worst_single_source"] == "numeric_tie"
    assert ps["worst_single_source"] not in FIXABLE
    assert ps["worst_divergence"] > 0.1


# ---------------------------------------------------------------- the subtraction
def test_the_share_you_own_is_a_percentage_and_not_a_slogan():
    fix = the_fixable_share()
    assert 0.0 < fix["share_you_own"] < 1.0
    assert fix["share_you_own"] + fix["share_left_to_the_model"] == pytest.approx(1.0)
    assert fix["fixable_sources"] == 8 and fix["total_sources"] == 10


def test_closing_every_source_you_own_leaves_exactly_the_model():
    fix = the_fixable_share()
    assert fix["divergence_after_your_fixes"] == pytest.approx(fix["divergence_model_only"])


def test_the_ordering_family_is_worth_less_than_the_whole_list():
    """It was worth MORE measured on one input. That was an artefact of one input."""
    fix = the_fixable_share()
    assert fix["ordering_beats_the_full_list"] is False
    assert 0.0 < fix["the_ordering_family_alone"] < fix["share_you_own"]
    assert list(fix["ordering_family"]) == list(ORDERING_FAMILY)


def test_the_step_number_improves_far_less_than_the_run_number():
    fix = the_fixable_share()
    step_gain = fix["step_agreement_after_fixes"] - fix["step_agreement_all_live"]
    pair_gain = fix["pair_agreement_after_fixes"] - fix["pair_agreement_all_live"]
    assert step_gain > 0 and pair_gain > 0
    assert step_gain < pair_gain


# --------------------------------------------------------------------- the ladder
def test_the_ladder_is_the_fixes_in_the_order_a_team_does_them():
    lad = the_ladder()
    assert len(lad["rows"]) == len(LADDER) == 6
    assert lad["rows"][0]["sources_closed"] == 0
    assert lad["rows"][-1]["sources_closed"] == len(FIXABLE)
    for row in lad["rows"]:
        assert row["how"]


def test_the_text_only_stops_moving_at_the_very_last_rung():
    lad = the_ladder()
    assert lad["rows"][0]["text_agreement"] < 0.1
    assert lad["rows"][-1]["text_agreement"] > 0.5
    assert lad["text_still_moves_at_the_end"] is True


def test_the_ladder_does_not_go_up_at_every_rung():
    lad = the_ladder()
    assert lad["every_rung_is_an_improvement"] is False
    assert lad["rungs_that_go_backwards"]


# ----------------------------------------------------------------- THE INVERSION
def test_three_of_the_five_canonical_fixes_hurt_more_inputs_than_they_help():
    mono = a_fix_is_not_monotone()
    assert len(mono["rows"]) == 5
    assert len(mono["fixes_that_hurt_more_inputs_than_they_help"]) == 3


def test_sorted_is_the_worst_of_them():
    """The canonical determinism fix, and it is net negative on this corpus."""
    row = a_fix_is_not_monotone()["the_sorted_row"]
    assert sorted(row["adds"]) == sorted(ORDERING_FAMILY)
    assert row["worse"] > row["better"]
    assert row["net_positive"] is False
    assert row["worst_delta"] < -0.1


def test_deriving_the_request_id_changes_reproducibility_on_no_input_at_all():
    """And it is the one fix that makes a payload-keyed cassette work."""
    row = next(r for r in a_fix_is_not_monotone()["rows"] if "request id" in r["fix"])
    assert row["worse"] == row["better"] == 0
    assert row["unchanged"] == row["inputs"]
    assert row["mean_delta"] == 0.0


def test_the_only_net_win_is_the_transport_which_is_l0_arriving_at_l4s_door():
    mono = a_fix_is_not_monotone()
    transport = next(r for r in mono["rows"] if "transport" in r["fix"])
    assert transport["better"] > transport["worse"]
    assert transport["net_positive"] is True
    assert transport["fix"] not in mono["fixes_that_are_net_negative"]


# ------------------------------------------------------------ the methodology check
def test_a_handful_of_reruns_is_not_evidence():
    """Five and ten re-runs report nearly double the settled reproduction rate."""
    fs = sweep_fleet_size()
    assert fs["rows"][0]["runs"] == 2
    assert fs["worst_error_under_ten_runs"] > 0.2
    assert fs["small_fleets_overstate"] is True
    assert fs["monotone"] is False


def test_and_the_small_fleet_that_gets_it_right_gets_it_right_by_luck():
    fs = sweep_fleet_size()
    assert abs(fs["error_at_three_runs"]) < 0.02
    assert fs["luckiest_small_fleet"] < fs["worst_small_fleet"]


def test_the_estimate_does_settle_eventually():
    fs = sweep_fleet_size()
    assert fs["settles_within_2pp_from"] is not None
    assert fs["settles_within_2pp_from"] >= 20


# ----------------------------------------------- the fix for a layer you do not own
def test_escalating_on_a_tie_is_a_determinism_fix():
    esc = escalating_on_a_tie()
    assert esc["it_is_a_determinism_fix"] is True
    assert esc["determinism_gained"] > 0.01


def test_and_it_is_not_a_safety_fix():
    """It picks the least irreversible option and removes under one percent of the harm."""
    esc = escalating_on_a_tie()
    assert esc["it_is_a_safety_fix"] is False
    assert esc["harm_removed_share"] < 0.1
    assert esc["harm_steps_after"] <= esc["harm_steps_before"]


def test_temperature_zero_is_not_one():
    tc = temperature_costs()
    assert tc["zero_is_not_one"] is True
    assert tc["at_zero"] < 1.0
    assert tc["rows"][0]["temperature"] == 0
