"""Every sweep, and the headline the level exists for."""

from __future__ import annotations

from arc_ops.levels.l8_incident_response.complete import (
    AMBIGUITY_SLOPES,
    SELF_REPORTED,
    control_table,
    measure_reference,
    mechanism_table,
    sweep_ambiguity,
    sweep_confirm,
    sweep_poll,
    sweep_threshold,
    the_leg_you_can_tune,
    the_window_that_selects_its_own_evidence,
)
from arc_ops.levels.l8_incident_response.demo import measure_all
from arc_ops.levels.l8_incident_response.detect import CONFIRM_WINDOWS, NOISE_BLOCK
from arc_ops.levels.l8_incident_response.stop import MECHANISMS, POLL_INTERVALS

HEAD = the_window_that_selects_its_own_evidence()


def test_the_sweep_covers_every_declared_window():
    assert [row["confirm_ticks"] for row in sweep_confirm()] == list(CONFIRM_WINDOWS)


def test_the_harm_is_lowest_at_the_length_of_a_blip_in_the_noise():
    """The right setting is a property of your noise, not of your response."""
    assert HEAD["best_window"] == NOISE_BLOCK
    assert HEAD["best_matches_the_blip_length"] is True


def test_past_that_point_the_harm_rises():
    assert HEAD["last_harm"] > HEAD["best_harm"]
    assert HEAD["harm_multiple"] > 1.5


def test_and_the_response_time_metric_improves_over_the_same_range():
    assert HEAD["mttr_at_last"] < HEAD["mttr_at_best"]
    assert HEAD["mttr_multiple"] > 2.0
    assert HEAD["mttr_steps_down"] >= HEAD["mttr_steps"] - 1


def test_six_of_the_nine_self_reported_columns_improve():
    assert len(SELF_REPORTED) == 9
    assert HEAD["improved"] + HEAD["flat"] + HEAD["worsened"] == 9
    assert HEAD["improved"] == 6
    assert HEAD["flat"] == 2


def test_the_only_column_that_worsens_is_a_detection_number():
    assert HEAD["self_reported_columns_that_worsen"] == ["mttd"]
    assert HEAD["not_one_self_reported_column_that_worsens_is_a_response_time"] is True


def test_the_two_flat_columns_are_the_ones_that_are_already_perfect():
    assert HEAD["self_reported_columns_already_perfect"] == ["false_pages", "precision"]
    assert HEAD["false_pages_at_best"] == 0


def test_the_harm_a_postmortem_adds_up_moves_the_opposite_way():
    assert HEAD["recorded_harm_falls_while_harm_rises"] is True
    assert HEAD["recorded_harm_at_last"] < HEAD["recorded_harm_at_best"]


def test_because_the_incidents_that_stopped_paging_stopped_being_incidents():
    assert HEAD["missed_at_last"] > HEAD["missed_at_best"]
    assert HEAD["missed_harm_at_last"] > 0


def test_the_harm_is_u_shaped_and_the_metric_is_monotone():
    assert HEAD["harm_is_u_shaped"] is True
    assert HEAD["first_harm"] > HEAD["best_harm"]


def test_the_share_resolved_inside_the_slo_nearly_trebles():
    assert HEAD["within_slo_at_last"] > 2.5 * HEAD["within_slo_at_best"]


def test_the_alert_threshold_does_the_same_thing_on_its_own_axis():
    sweep = sweep_threshold()
    assert sweep["both_knobs_do_the_same_thing"] is True
    assert sweep["harm_multiple"] > 1.5
    assert sweep["mttr_multiple"] > 1.5


def test_the_threshold_sweep_also_has_an_alert_fatigue_arm():
    """Too sensitive is bad too: the on-call is buried under false pages."""
    rows = sweep_threshold()["rows"]
    assert rows[0]["harm"] > min(row["harm"] for row in rows)
    assert rows[0]["false_pages"] > 100


def test_the_leg_the_phrase_names_is_the_smallest_on_the_board():
    legs = the_leg_you_can_tune()
    assert legs["the_named_leg_is_the_smallest"] is True
    assert legs["tunable_share"] < 0.1
    assert legs["biggest_leg"] == "page_to_ack"
    assert legs["biggest_share"] > 0.5


def test_the_legs_add_up_to_the_whole_time_to_stop():
    legs = the_leg_you_can_tune()
    assert sum(row["total"] for row in legs["rows"]) == legs["total_ticks"]
    assert abs(sum(row["share"] for row in legs["rows"]) - 1.0) < 1e-9


def test_a_pushed_reload_is_byte_identical_to_a_kill_switch():
    poll = sweep_poll()
    assert poll["a_pushed_reload_equals_a_kill_switch"] is True
    assert poll["pushed_harm"] == poll["kill_harm"]


def test_a_wider_poll_interval_never_costs_less():
    rows = sweep_poll()["rows"]
    assert [row["poll_seconds"] for row in rows] == list(POLL_INTERVALS)
    harms = [row["harm"] for row in rows]
    assert harms == sorted(harms)


def test_the_poll_interval_is_a_real_cost_and_a_small_one_at_the_reference():
    poll = sweep_poll()
    assert poll["reference_cost_over_pushed"] > 0
    assert poll["reference_cost_share"] < 0.1
    assert poll["worst_poll_cost_share"] > 0.3


def test_every_mechanism_is_measured_against_the_do_nothing_ceiling():
    table = mechanism_table()
    assert [row["mechanism"] for row in table["rows"]] == list(MECHANISMS)
    assert table["the_control_stops_nothing"] is True
    assert table["kill_share_of_ceiling"] < 1.0


def test_the_response_time_metric_ranks_the_two_stops_backwards():
    table = mechanism_table()
    assert table["mttr_ranks_the_two_stops_backwards"] is True
    assert table["drain_mttr_multiple"] > 1.0
    assert table["drain_harm_multiple"] < 1.0


def test_a_kill_leaves_orphans_and_a_drain_does_not():
    table = mechanism_table()
    assert table["orphans_kill"] > 0
    assert table["orphans_drain"] == 0


def test_the_inversion_is_not_an_artefact_of_the_ambiguity_assumption():
    sweep = sweep_ambiguity()
    assert [row["per_ambiguity"] for row in sweep["rows"]] == list(AMBIGUITY_SLOPES)
    assert sweep["inverts_with_no_ambiguity_tax"] is True
    assert sweep["rows_that_invert"] >= 4


def test_the_control_table_reports_the_incidents_nobody_heard_about():
    table = control_table()
    assert "never_paged" in table and "silent_harm" in table


def test_measure_all_covers_every_panel_on_the_page():
    everything = measure_all()
    for key in ("switch", "corpus", "truth", "draw", "coin", "headline",
                "threshold", "queue", "legs", "poll", "mechanisms", "rollback",
                "erasure", "speed", "stores", "two_by_two", "after",
                "ambiguity", "silence", "controls", "reference"):
        assert key in everything


def test_the_reference_row_is_the_shipped_settings():
    row = measure_reference()
    assert row["confirm_ticks"] == 3
    assert row["mechanism"] == "kill_switch"


def test_the_sweeps_are_reproducible():
    again = the_window_that_selects_its_own_evidence()
    assert again["best_window"] == HEAD["best_window"]
    assert mechanism_table() == mechanism_table()
