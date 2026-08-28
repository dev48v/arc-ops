"""Fifteen fields, the ladder they get added in, and the ten review questions."""

from __future__ import annotations

import pytest

from arc_ops.levels.l6_audit_trails.decide import TERM_NAMES
from arc_ops.levels.l6_audit_trails.fields import (
    ACTION_FIELD,
    BY_NAME,
    CANDIDATE_FIELD,
    FIELD_LADDER,
    FIELD_NAMES,
    FIELDS,
    FULL_RECORD_BYTES,
    LADDER_BYTES,
    QUESTION_IDS,
    QUESTIONS,
    SELF_REPORTED,
    SENSITIVE,
    TERM_FIELDS,
    Field,
    declared_bytes,
    field_stats,
    schema,
    terms_from,
)
from arc_ops.levels.l6_audit_trails.recorder import field_fill


def test_there_are_fifteen_fields_and_every_name_is_unique():
    assert len(FIELDS) == 15
    assert len(FIELD_NAMES) == len(set(FIELD_NAMES)) == 15
    assert sorted(BY_NAME) == sorted(FIELD_NAMES)


def test_a_field_that_costs_nothing_is_refused():
    with pytest.raises(ValueError):
        Field("free", 0, False)


def test_the_ladder_is_bytes_ascending_ties_by_name():
    pairs = [(BY_NAME[n].bytes, n) for n in FIELD_LADDER]
    assert pairs == sorted(pairs)
    assert sorted(FIELD_LADDER) == sorted(FIELD_NAMES)


def test_the_ladder_bytes_are_the_running_total_and_end_at_the_full_record():
    assert len(LADDER_BYTES) == 15
    assert LADDER_BYTES[0] == BY_NAME[FIELD_LADDER[0]].bytes
    assert LADDER_BYTES[-1] == FULL_RECORD_BYTES == 1118
    assert LADDER_BYTES == tuple(sorted(LADDER_BYTES))
    assert declared_bytes(0) == 0
    assert declared_bytes(15) == FULL_RECORD_BYTES


def test_three_fields_are_sensitive_and_they_carry_three_of_the_six_terms():
    assert SENSITIVE == ("goal", "retrieved_docs", "tool_result")
    carried = sorted(term for term in sorted(TERM_FIELDS)
                     if any(BY_NAME[n].sensitive for n in TERM_FIELDS[term]))
    assert carried == ["evidence", "goal", "tool"]
    assert len(carried) == 3


def test_the_four_biggest_fields_are_most_of_the_record():
    biggest = sorted((f.bytes for f in FIELDS), reverse=True)[:4]
    assert biggest == [420, 240, 180, 96]
    assert sum(biggest) / float(FULL_RECORD_BYTES) > 0.8


def test_the_reason_carrying_fields_are_the_last_four_on_the_ladder():
    assert FIELD_LADDER[-4:] == ("candidates", "goal", "tool_result",
                                 "retrieved_docs")


def test_every_term_names_the_fields_it_needs_and_the_tool_needs_two():
    assert sorted(TERM_FIELDS) == sorted(TERM_NAMES)
    assert TERM_FIELDS["tool"] == ("tool_name", "tool_result")
    for term in sorted(TERM_FIELDS):
        for name in TERM_FIELDS[term]:
            assert name in BY_NAME
            assert BY_NAME[name].term == term


def test_terms_from_needs_every_field_of_a_compound_term():
    assert terms_from(("tool_name",)) == ()
    assert terms_from(("tool_result",)) == ()
    assert terms_from(("tool_name", "tool_result")) == ("tool",)
    assert terms_from(tuple(FIELD_NAMES)) == tuple(sorted(TERM_NAMES))
    assert terms_from(()) == ()


def test_the_schema_is_a_prefix_of_the_ladder_and_refuses_impossible_widths():
    for width in range(16):
        assert schema(width) == FIELD_LADDER[:width]
    with pytest.raises(ValueError):
        schema(-1)
    with pytest.raises(ValueError):
        schema(16)


def test_the_five_self_reported_numbers_are_named_once():
    assert SELF_REPORTED == ("fields_declared", "records_written",
                             "record_coverage", "field_fill_rate",
                             "bytes_written")


def test_there_are_ten_questions_and_exactly_one_is_unanswerable_for_ever():
    assert len(QUESTIONS) == 10
    assert len(QUESTION_IDS) == len(set(QUESTION_IDS)) == 10
    never = [q for q in QUESTIONS if not q.answerable_ever]
    assert [q.id for q in never] == ["q10"]
    assert "NOT see" in never[0].text


def test_every_answerable_question_names_something_it_needs():
    for question in QUESTIONS:
        if not question.answerable_ever:
            continue
        assert question.fields or question.terms or question.needs_candidates
        for name in question.fields:
            assert name in BY_NAME
        for term in question.terms:
            assert term in TERM_NAMES


def test_the_why_question_needs_every_term_and_the_candidate_set():
    why = [q for q in QUESTIONS if q.id == "q9"][0]
    assert sorted(why.terms) == sorted(TERM_NAMES)
    assert why.needs_candidates is True


def test_the_two_fields_a_reconstruction_cannot_do_without_are_named():
    assert ACTION_FIELD == "action"
    assert CANDIDATE_FIELD == "candidates"
    assert ACTION_FIELD in BY_NAME and CANDIDATE_FIELD in BY_NAME


def test_the_field_table_folds_in_a_measured_fill_rather_than_a_guessed_one():
    stats = field_stats(field_fill())
    assert stats["fields"] == 15
    assert stats["full_record_bytes"] == 1118
    assert stats["sensitive_count"] == 3
    assert stats["width_that_first_carries_candidates"] == 12
    assert stats["width_that_first_carries_every_term"] == 15
    assert stats["questions"] == 10
    assert stats["questions_answerable_by_some_schema"] == 9
    always = [r for r in stats["rows"] if r["non_empty"] == 156]
    sometimes = [r for r in stats["rows"] if r["non_empty"] < 156]
    assert len(always) == 11
    assert sorted(r["name"] for r in sometimes) == ["prev_choice", "retrieved_docs",
                                                    "tool_name", "tool_result"]


def test_the_ranks_run_one_to_fifteen_in_ladder_order():
    stats = field_stats(field_fill())
    assert [r["rank"] for r in stats["rows"]] == list(range(1, 16))
    assert [r["name"] for r in stats["rows"]] == list(FIELD_LADDER)
    assert [r["cumulative_bytes"] for r in stats["rows"]] == list(LADDER_BYTES)
