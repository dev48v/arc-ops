"""L6's real questions and L6's real scorer, applied after the restore."""

from __future__ import annotations

from arc_ops.levels.l6_audit_trails.fields import FIELD_LADDER, QUESTIONS
from arc_ops.levels.l8_incident_response.evidence import (
    FULL_SCHEMA,
    REVIEW_QUESTIONS,
    UNANSWERABLE_EVER,
    Surviving,
    questions_answered,
    review,
    the_review_after_the_restore,
    the_three_stores,
)
from arc_ops.levels.l8_incident_response.respond import respond


def test_the_schema_is_l6s_own_full_width_ladder():
    assert FULL_SCHEMA == tuple(FIELD_LADDER)
    assert len(FULL_SCHEMA) == 15


def test_the_questions_are_l6s_own_ten():
    assert REVIEW_QUESTIONS == tuple(q.id for q in QUESTIONS)
    assert len(REVIEW_QUESTIONS) == 10


def test_one_question_is_answerable_by_no_schema_at_any_width():
    """L6's result, carried forward rather than restated."""
    assert UNANSWERABLE_EVER == ("q10",)


def test_a_surviving_record_answers_nine_of_ten():
    assert len(questions_answered(1)) == 9
    assert "q10" not in questions_answered(1)


def test_no_surviving_record_answers_none_of_them():
    assert questions_answered(0) == ()


def test_the_view_handed_to_l6_carries_only_field_names():
    view = Surviving(usable=FULL_SCHEMA)
    assert view.usable == FULL_SCHEMA
    assert view.values == {}


def test_no_rollback_leaves_every_detected_incident_explicable():
    report = the_review_after_the_restore("none")
    assert report["answer_rate"] == 1.0
    assert report["incidents_with_no_record_left"] == 0


def test_a_separate_store_costs_nothing_in_evidence():
    none_report = the_review_after_the_restore("none")
    state_report = the_review_after_the_restore("state")
    assert (state_report["total_questions_answered"]
            == none_report["total_questions_answered"])


def test_restoring_the_store_the_log_is_in_takes_the_log_with_it():
    stores = the_three_stores()
    assert stores["questions_state_and_log"] < stores["questions_state"]
    assert stores["questions_lost"] > 0
    assert stores["records_destroyed"] > 0
    assert stores["dark_state_and_log"] > stores["dark_none"]


def test_not_one_completely_restored_incident_keeps_a_record():
    report = the_review_after_the_restore("state_and_log")
    assert report["full_restores"] > 0
    assert report["full_restores_with_a_record"] == 0


def test_the_dark_share_is_a_real_fraction_of_the_fleet():
    report = the_review_after_the_restore("state_and_log")
    assert 0.2 < report["dark_share"] < 0.8


def test_every_incident_gets_a_row_whether_it_paged_or_not():
    run = respond()
    report = the_review_after_the_restore("state_and_log", run)
    assert len(report["rows"]) == len(run["outcomes"])


def test_a_review_row_reports_what_it_could_and_could_not_answer():
    run = respond()
    row = review(run["outcomes"][0], run["outcomes"][0]["index"], "state_and_log")
    assert row["questions_answered"] in (0, 9)
    assert row["explained"] == (row["questions_answered"] > 0)


def test_the_three_stores_are_reproducible():
    assert the_three_stores() == the_three_stores()
