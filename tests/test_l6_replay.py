"""Reconstruction from the record alone, the ten questions, and the ablation."""

from __future__ import annotations

from arc_ops.levels.l6_audit_trails.decide import TERM_NAMES, argmax
from arc_ops.levels.l6_audit_trails.fields import SENSITIVE, schema
from arc_ops.levels.l6_audit_trails.recorder import (
    REFERENCE_WIDTH,
    Recorder,
    record_corpus,
    reference_recorder,
)
from arc_ops.levels.l6_audit_trails.replay import (
    answered,
    field_ablation,
    question_scores,
    reconstruct,
    replay_records,
    usable_terms,
)


def _records(**kwargs):
    base = {"use": "event_log", "on_overflow": "truncate_largest", "redact": "hash",
            "fields": schema(REFERENCE_WIDTH), "max_bytes": 512}
    base.update(kwargs)
    run = record_corpus(Recorder(**base))
    return [r for _s, r in run["pairs"] if r is not None]


def _pairs(**kwargs):
    base = {"use": "event_log", "on_overflow": "truncate_largest", "redact": "hash",
            "fields": schema(REFERENCE_WIDTH), "max_bytes": 512}
    base.update(kwargs)
    return record_corpus(Recorder(**base))["pairs"]


def test_a_record_with_no_candidate_set_cannot_be_reconstructed_at_all():
    for record in _records(fields=schema(11)):
        result = reconstruct(record)
        assert result["verifiable"] is False
        assert result["matches"] is False
        assert "candidate" in result["why"]


def test_a_full_raw_record_reconstructs_every_decision():
    records = _records(redact="none", max_bytes=4096)
    result = replay_records(records)
    assert result["records"] == 156
    assert result["reconstructed"] == 156
    assert result["reconstruction_rate"] == 1.0
    assert result["verifiable"] == 156
    assert result["mean_terms_available"] == float(len(TERM_NAMES))


def test_the_reference_record_reconstructs_a_little_over_half_of_them():
    result = replay_records(_records())
    assert result["records"] == 156
    assert result["reconstructed"] == 84
    assert round(result["reconstruction_rate"], 4) == 0.5385


def test_the_reconstruction_only_ever_uses_terms_the_record_supports():
    for record in _records(redact="none", max_bytes=4096)[:20]:
        result = reconstruct(record)
        assert tuple(result["terms"]) == usable_terms(record)
        derived, _t, _m = argmax(record.values, result["terms"])
        assert result["derived"] == derived


def test_a_reconstruction_that_agrees_agrees_with_what_the_record_says_happened():
    for record in _records()[:40]:
        result = reconstruct(record)
        if result["matches"]:
            assert result["derived"] == result["recorded"]
            assert result["verifiable"] is True


def test_hashing_and_dropping_reconstruct_the_same_decisions():
    """They destroy identical information. Only the metric differs."""
    hashed = replay_records(_records(redact="hash"))
    dropped = replay_records(_records(redact="drop"))
    assert hashed["reconstructed"] == dropped["reconstructed"] == 84


def test_the_control_reconstructs_nothing_because_it_kept_no_inputs():
    result = replay_records(_records(use="summary_log"))
    assert result["records"] == 24
    assert result["reconstructed"] == 0
    assert result["verifiable"] == 0
    assert result["unverifiable_for_want_of_candidates"] == 24


def test_the_ten_questions_are_scored_against_every_record():
    scores = question_scores(_records())
    assert scores["records"] == 156
    assert scores["questions"] == 10
    assert len(scores["rows"]) == 10
    assert scores["structurally_unanswerable"] == ["q10"]
    assert scores["one_question_is_unanswerable_at_any_width"] is True


def test_the_why_question_is_unanswerable_at_the_reference_settings():
    scores = question_scores(_records())
    why = [r for r in scores["rows"] if r["id"] == "q9"][0]
    assert why["answered"] == 0
    assert "q9" in scores["answered_on_no_record"]
    assert "q5" in scores["answered_on_no_record"]


def test_keeping_it_raw_answers_every_answerable_question_on_every_record():
    scores = question_scores(_records(redact="none", max_bytes=4096))
    for row in scores["rows"]:
        if row["answerable_ever"]:
            assert row["answered"] == 156
        else:
            assert row["answered"] == 0
    assert scores["mean_questions_answered"] == 9.0


def test_no_record_anywhere_can_say_what_the_agent_did_not_see():
    for record in _records(redact="none", max_bytes=4096):
        assert "q10" not in answered(record)


def test_the_ablation_prices_a_field_in_reconstructions_rather_than_adjectives():
    result = field_ablation(_records(redact="none", max_bytes=4096))
    assert result["baseline_reconstructed"] == 156
    assert result["records"] == 156
    assert len(result["rows"]) == 15
    ranked = [r["lost"] for r in result["rows"]]
    assert ranked == sorted(ranked, reverse=True)
    assert result["most_load_bearing"] in ("action", "candidates")
    assert result["most_load_bearing_cost"] == 156


def test_the_six_fields_every_log_already_has_are_worth_no_reconstructions():
    result = field_ablation(_records(redact="none", max_bytes=4096))
    assert sorted(result["fields_worth_nothing"]) == [
        "actor", "outcome", "run_id", "step", "target", "ts"]


def test_removing_all_three_sensitive_fields_costs_a_measured_number():
    result = field_ablation(_records(redact="none", max_bytes=4096))
    assert result["total_lost_if_every_sensitive_field_goes"] == 72
    named = {row["field"] for row in result["rows"] if row["sensitive"]}
    assert named == set(SENSITIVE)


def test_reconstruction_is_worse_on_the_steps_a_review_opens():
    pairs = _pairs()
    incident_hits = sum(1 for s, r in pairs
                        if s.incident and r is not None and reconstruct(r)["matches"])
    incidents = sum(1 for s, _r in pairs if s.incident)
    overall = sum(1 for _s, r in pairs if r is not None and reconstruct(r)["matches"])
    assert incidents == 38
    assert incident_hits == 14
    assert incident_hits / float(incidents) < overall / 156.0


def test_the_reconstructor_is_pure_in_the_record_it_is_given():
    record = _records()[0]
    assert reconstruct(record) == reconstruct(record)
    assert answered(record) == answered(record)


def test_replaying_no_records_at_all_reports_zeroes_rather_than_dividing_by_them():
    result = replay_records([])
    assert result["records"] == 0
    assert result["reconstruction_rate"] == 0.0
    assert result["rate_among_verifiable"] == 0.0
    assert question_scores([])["mean_questions_answered"] == 0.0


def test_the_shipped_reference_recorder_is_the_one_every_number_is_quoted_at():
    recorder = reference_recorder()
    assert recorder.use == "event_log"
    assert recorder.on_overflow == "truncate_largest"
    assert recorder.redact == "hash"
    assert recorder.max_bytes == 512
    assert len(recorder.declared) == 15
