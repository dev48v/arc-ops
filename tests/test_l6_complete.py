"""The sweep, the headline, the controls, and the numbers the level quotes."""

from __future__ import annotations

from arc_ops.levels.l6_audit_trails.complete import (
    CAPS,
    cap_sweep,
    control_table,
    measure,
    questions_at,
    redaction_is_free_for_the_metric,
    sweep,
    the_chain_proves_the_wrong_thing,
    the_overflow_rule_decides_what_can_lie,
    the_questions_a_review_asks,
    the_steps_a_review_opens,
    what_the_log_reports,
    which_records_the_cap_keeps,
)
from arc_ops.levels.l6_audit_trails.fields import SELF_REPORTED, schema
from arc_ops.levels.l6_audit_trails.recorder import (
    ON_OVERFLOW,
    REFERENCE_WIDTH,
    Recorder,
    reference_recorder,
)


def test_the_sweep_covers_every_width_from_nothing_to_everything():
    result = sweep()
    assert result["widths"] == 16
    assert [r["width"] for r in result["rows"]] == list(range(16))
    assert result["rows"][0]["fields_declared"] == 0
    assert result["rows"][-1]["fields_declared"] == 15


def test_the_reported_numbers_that_only_improve_and_the_one_that_does_not():
    result = sweep()
    mono = result["reported_monotone"]
    assert sorted(mono) == sorted(SELF_REPORTED)
    assert mono["fields_declared"] is True
    assert mono["records_written"] is True
    assert mono["record_coverage"] is True
    assert mono["bytes_written"] is True
    # the fill rate falls when a field the WORK sometimes leaves blank arrives
    assert mono["field_fill_rate"] is False


def test_nothing_reconstructs_until_the_candidate_set_arrives():
    result = sweep()
    assert result["first_width_that_reconstructs_anything"] == 12
    for row in result["rows"][:12]:
        assert row["reconstructed"] == 0


def test_the_last_three_fields_cost_bytes_and_buy_no_reconstructions():
    rows = sweep()["rows"]
    assert rows[-1]["reconstructed"] == rows[-4]["reconstructed"] == 84
    assert rows[-1]["bytes_written"] - rows[-4]["bytes_written"] == 5264


def test_the_why_question_is_unanswerable_at_every_width_when_it_is_redacted():
    result = sweep()
    assert result["first_width_that_answers_the_why_question"] is None
    for width in range(16):
        assert "q9" not in questions_at(width, "truncate_largest", "hash", 512)


def test_keeping_it_raw_makes_the_why_question_answerable():
    assert "q9" in questions_at(15, "truncate_largest", "none", 4096)


def test_the_headline_is_the_gap_between_the_two_rates():
    head = the_steps_a_review_opens()
    assert head["steps"] == 156
    assert head["records_written"] == 156
    assert head["record_coverage"] == 1.0
    assert head["chain_verified"] is True
    assert head["reconstructed"] == 84
    assert round(head["reconstruction_rate"], 4) == 0.5385
    assert head["incidents"] == 38
    assert head["incident_reconstructed"] == 14
    assert round(head["incident_rate"], 4) == 0.3684
    assert head["the_log_is_worse_where_it_is_read"] is True
    assert round(head["ratio"], 2) == 1.46


def test_the_log_is_far_better_on_the_decisions_nobody_will_ask_about():
    head = the_steps_a_review_opens()
    assert round(head["robust_rate"], 4) == 0.8140
    assert round(head["fragile_rate"], 4) == 0.4336
    assert round(head["robust_over_fragile"], 2) == 1.88


def test_hashing_buys_fill_rate_and_exactly_nothing_else():
    result = redaction_is_free_for_the_metric()
    assert result["hash_and_drop_reconstruct_identically"] is True
    assert result["reconstruction_hashing_buys"] == 0
    assert round(result["fill_rate_hashing_buys"], 4) == 0.1406
    assert round(result["hash_fill_rate"], 4) == 0.8829
    assert round(result["drop_fill_rate"], 4) == 0.7423


def test_keeping_it_raw_is_what_actually_buys_reconstructions():
    result = redaction_is_free_for_the_metric()
    assert result["raw_reconstructed"] == 101
    assert result["reconstruction_redaction_costs"] == 17
    assert result["incident_reconstruction_redaction_costs"] == 9
    assert result["keeping_it_raw_is_the_only_way_to_answer_why"] is True
    assert result["raw_bytes"] > result["hash_bytes"] > result["drop_bytes"]


def test_only_one_overflow_rule_can_lower_the_reconstruction():
    result = the_overflow_rule_decides_what_can_lie("none")
    assert len(result["rows"]) == len(ON_OVERFLOW) == 3
    assert result["rules_where_it_can_fall"] == ["drop_record"]
    assert result["only_dropping_the_record_can_lower_it"] is True


def test_a_record_cap_is_a_filter_and_this_is_what_it_selects_for():
    result = which_records_the_cap_keeps("none")
    assert result["steps"] == 156
    assert result["kept"] == 20
    assert result["dropped"] == 136
    assert result["mean_documents_kept"] == 0.0
    assert result["mean_documents_dropped"] > 2.0
    assert result["tool_calls_kept"] == 0
    assert result["tool_calls_dropped"] == 45
    assert result["incidents_kept"] == 4
    assert result["incidents_dropped"] == 34
    assert result["the_cap_selects_against_the_busy_steps"] is True


def test_the_cap_is_the_setting_that_decides_it_when_nothing_is_redacted():
    result = cap_sweep(redact="none")
    assert [r["max_bytes"] for r in result["rows"]] == list(CAPS)
    assert result["worst_reconstructed"] == 0
    assert result["best_reconstructed"] == 156
    assert result["spread"] == 156
    assert result["first_cap_that_truncates_nothing"] == 1152
    assert result["reconstruction_at_that_cap"] == 156


def test_once_it_is_redacted_the_cap_stops_mattering():
    result = cap_sweep()
    assert result["best_reconstructed"] == 84
    assert result["smallest_cap_that_reaches_the_best"] == 384
    tail = [r["reconstructed"] for r in result["rows"] if r["max_bytes"] >= 384]
    assert len(set(tail)) == 1


def test_the_chain_verifies_over_a_log_that_is_missing_most_of_its_decisions():
    result = the_chain_proves_the_wrong_thing()
    assert result["records_missing_at_reference"] == 136
    assert result["and_the_chain_still_verifies"] is True
    assert result["the_chain_verifies_over_an_empty_schema"] is True


def test_the_chain_catches_every_edit_and_no_omission_and_the_stamp_catches_both():
    result = the_chain_proves_the_wrong_thing()
    assert result["edits_caught"] == result["edits_tried"] == 20
    assert result["deletions_caught_by_the_chain"] == 19
    assert result["deletions_caught_by_the_stamp"] == 20
    assert result["omissions_caught_by_the_chain"] == 0
    assert result["omissions_caught_by_the_stamp"] == 136
    assert result["the_fix_is_one_integer"] == 4


def test_the_ten_questions_split_five_and_five_at_the_reference_settings():
    result = the_questions_a_review_asks()
    assert result["questions_answered_everywhere_at_reference"] == [
        "q1", "q2", "q3", "q4", "q6"]
    assert result["questions_answered_nowhere_at_reference"] == ["q5", "q9", "q10"]
    assert result["structurally_unanswerable"] == ["q10"]
    assert result["one_question_is_unanswerable_at_any_width"] is True
    assert result["questions_redaction_costs"] == 2


def test_the_control_reports_the_best_fill_rate_on_the_level():
    result = control_table()
    assert result["summary_fill_rate"] == 1.0
    assert result["summary_reconstructed"] == 0
    assert result["the_control_reports_a_perfect_fill_rate"] is True
    assert result["summary_chain_verified"] is True
    assert result["nothing_reconstructed_by_nothing"] == 0
    fills = [r["field_fill_rate"] for r in result["rows"]]
    assert max(fills) == result["summary_fill_rate"]


def test_the_only_configuration_that_answers_why_is_priced_in_bytes_and_privacy():
    result = control_table()
    assert result["the_only_configuration_that_answers_why"] == 1.0
    assert result["incident_rate_uncapped"] == 1.0
    assert result["and_what_it_costs_in_bytes"] == 133260
    assert result["and_what_it_costs_in_privacy"] is True
    reference = [r for r in result["rows"] if r["max_bytes"] == 512
                 and r["redact"] == "hash"][0]
    assert round(133260 / float(reference["bytes_written"]), 2) == 2.90


def test_what_the_log_reports_names_where_each_number_peaks():
    result = what_the_log_reports()
    peaks = result["reported_peaks"]
    assert sorted(peaks) == sorted(SELF_REPORTED)
    assert peaks["fields_declared"] == 15
    assert peaks["bytes_written"] == 15
    assert result["reconstruction_peak"] == 12
    assert result["reconstruction_peak"] < peaks["fields_declared"]


def test_measure_is_cached_on_the_recorder_and_pure_in_it():
    a = measure(reference_recorder())
    b = measure(reference_recorder())
    assert a is b
    other = measure(Recorder(use="event_log", on_overflow="drop_last",
                             redact="none", fields=schema(REFERENCE_WIDTH),
                             max_bytes=512))
    assert other["reconstructed"] != a["reconstructed"]


def test_every_rate_is_denominated_in_steps_not_in_records():
    """A step with no line is a step nobody can reconstruct."""
    row = measure(Recorder(use="event_log", on_overflow="drop_record",
                           redact="none", fields=schema(REFERENCE_WIDTH),
                           max_bytes=512))
    assert row["records_written"] == 20
    assert row["steps"] == 156
    assert row["reconstructed"] == 20
    assert round(row["reconstruction_rate"], 4) == round(20 / 156.0, 4)
