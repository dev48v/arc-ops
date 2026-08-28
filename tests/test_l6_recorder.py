"""The three recorders, the settings with no default, and the structural claim."""

from __future__ import annotations

import pytest

from arc_ops.levels.l6_audit_trails.fields import (
    FIELD_LADDER,
    SENSITIVE,
    schema,
)
from arc_ops.levels.l6_audit_trails.journal import Journal
from arc_ops.levels.l6_audit_trails.recorder import (
    BLIND_ALLOWED_IMPORTS,
    BLIND_MODULE,
    BLIND_NAMES,
    DEFERRED_IMPORTS,
    FORBIDDEN_CALLS,
    FORBIDDEN_IMPORTS,
    HASHED_BYTES,
    ON_OVERFLOW,
    REDACTIONS,
    REFERENCE_MAX_BYTES,
    REFERENCE_WIDTH,
    SUMMARY_FIELDS,
    THE_PEN,
    THE_SCRIBE,
    TRUNCATED_BYTES,
    USES,
    Recorder,
    emit,
    field_fill,
    field_values,
    one_record,
    record_corpus,
    reference_recorder,
)
from arc_ops.levels.l6_audit_trails.runs import all_steps


def _rec(**kwargs):
    base = {"use": "event_log", "on_overflow": "truncate_largest", "redact": "hash",
            "fields": schema(REFERENCE_WIDTH), "max_bytes": REFERENCE_MAX_BYTES}
    base.update(kwargs)
    return Recorder(**base)


def test_the_three_options_are_the_ones_the_spec_names():
    assert USES == ("event_log", "summary_log", "none")
    assert ON_OVERFLOW == ("truncate_largest", "drop_last", "drop_record")
    assert REDACTIONS == ("none", "hash", "drop")


def test_an_unknown_recorder_or_setting_is_an_error_not_a_fallback():
    with pytest.raises(KeyError):
        _rec(use="syslog")
    with pytest.raises(KeyError):
        _rec(on_overflow="sample")
    with pytest.raises(KeyError):
        _rec(redact="mask")
    with pytest.raises(KeyError):
        _rec(fields=("workdir",))
    with pytest.raises(ValueError):
        _rec(max_bytes=0)


def test_the_declared_schema_is_always_in_ladder_order():
    recorder = _rec(fields=("retrieved_docs", "step", "candidates"))
    assert recorder.declared == ("step", "candidates", "retrieved_docs")


def test_the_control_declares_outcomes_and_nothing_that_was_an_input():
    control = _rec(use="summary_log")
    assert control.declared == SUMMARY_FIELDS
    for name in SUMMARY_FIELDS:
        assert name not in ("candidates", "goal", "tool_result", "retrieved_docs")
    assert _rec(use="none").declared == ()
    assert _rec(use="none").recording is False


def test_every_field_the_corpus_can_produce_is_named_by_the_table():
    step = all_steps()[0]
    assert sorted(field_values(step)) == sorted(FIELD_LADDER)


def test_the_fill_count_is_a_property_of_the_work_not_of_the_schema():
    fill = field_fill()
    assert fill["action"] == 156
    assert fill["prev_choice"] == 156 - 24     # the first step of every run
    assert fill["tool_name"] == fill["tool_result"] == 45
    assert fill["retrieved_docs"] == 156 - 28


def test_redaction_leaves_a_sensitive_field_present_and_unusable():
    step = all_steps()[0]
    states, readable, _size, _drop = _rec(redact="hash", max_bytes=4096).shape(step)
    for name in SENSITIVE:
        if states[name] != "empty":
            assert states[name] == "hashed"
            assert name not in readable


def test_dropping_a_sensitive_field_removes_it_entirely():
    step = all_steps()[0]
    states, readable, _size, _drop = _rec(redact="drop", max_bytes=4096).shape(step)
    for name in SENSITIVE:
        if states[name] != "empty":
            assert states[name] == "dropped_by_redaction"
            assert name not in readable


def test_hashing_and_dropping_leave_the_same_fields_readable():
    step = all_steps()[0]
    _s1, hashed, _z1, _d1 = _rec(redact="hash", max_bytes=4096).shape(step)
    _s2, dropped, _z2, _d2 = _rec(redact="drop", max_bytes=4096).shape(step)
    assert sorted(hashed) == sorted(dropped)


def test_a_declared_field_the_work_left_blank_is_usable_but_not_populated():
    """A record that honestly says "no tool call" is readable. The fill rate
    marks it down anyway, which is the metric penalising honesty."""
    quiet = [s for s in all_steps() if not s.tool_name][0]
    journal = Journal()
    record = emit(journal, _rec(redact="none", max_bytes=4096), quiet, 0)
    assert "tool_name" in record.usable
    assert "tool_name" not in record.present
    assert record.values["tool_name"] == ""


def test_truncation_keeps_the_field_and_throws_away_its_contents():
    step = [s for s in all_steps() if s.retrieved_docs][0]
    recorder = _rec(on_overflow="truncate_largest", redact="none", max_bytes=512)
    states, readable, size, dropped = recorder.shape(step)
    assert dropped is False
    assert "truncated" in [states[n] for n in recorder.declared]
    for name in recorder.declared:
        if states[name] == "truncated":
            assert name not in readable
    assert size <= 512


def test_dropping_the_last_field_removes_it_from_the_record_entirely():
    step = [s for s in all_steps() if s.retrieved_docs][0]
    recorder = _rec(on_overflow="drop_last", redact="none", max_bytes=512)
    states, _readable, size, dropped = recorder.shape(step)
    assert dropped is False
    assert states["retrieved_docs"] == "dropped_by_cap"
    assert size <= 512


def test_dropping_the_record_writes_nothing_at_all():
    step = [s for s in all_steps() if s.retrieved_docs][0]
    recorder = _rec(on_overflow="drop_record", redact="none", max_bytes=512)
    _states, _readable, _size, dropped = recorder.shape(step)
    assert dropped is True
    journal = Journal()
    assert emit(journal, recorder, step, 0) is None
    assert len(journal) == 0
    assert journal.considered == 1


def test_a_truncated_field_costs_the_stub_and_a_hashed_one_costs_the_digest():
    assert TRUNCATED_BYTES == 24
    assert HASHED_BYTES == 16
    step = [s for s in all_steps() if s.retrieved_docs and s.tool_name][0]
    raw = _rec(redact="none", max_bytes=4096).shape(step)[2]
    hashed = _rec(redact="hash", max_bytes=4096).shape(step)[2]
    assert hashed < raw


def test_a_recorder_that_is_not_recording_writes_nothing_but_still_counts():
    journal = Journal()
    step = all_steps()[0]
    assert emit(journal, _rec(use="none"), step, 4) is None
    assert len(journal) == 0
    assert journal.considered == 5


def test_the_corpus_run_reports_both_halves_and_they_agree():
    run = record_corpus(reference_recorder())
    assert run["steps"] == 156
    assert run["records_written"] == 156
    assert run["record_coverage"] == 1.0
    assert run["chain_verified"] is True
    assert len(run["journal"]) == run["records_written"]
    assert run["journal"].bytes_written == run["bytes_written"]
    assert len(run["pairs"]) == 156


def test_the_control_writes_one_record_per_run_and_fills_every_slot():
    run = record_corpus(_rec(use="summary_log"))
    assert run["records_written"] == 24
    assert run["fields_declared"] == 4
    assert run["field_fill_rate"] == 1.0
    assert run["record_coverage"] == 24 / 156.0


def test_the_same_recorder_is_the_same_log_forever():
    assert record_corpus(reference_recorder()) is record_corpus(reference_recorder())
    assert reference_recorder() == reference_recorder()


# ------------------------------------------------------- the structural claim
def test_one_record_parses_the_package_and_finds_it_clean():
    door = one_record()
    assert door["modules"] >= 10
    assert door["forbidden_imports"] == []
    assert door["forbidden_calls"] == []
    assert door["module_level_deferred_imports"] == []
    assert door["unsorted_iterations"] == []
    assert door["journal_subclasses"] == []
    assert door["reconstruct_overrides"] == []
    assert door["blind_violations"] == []
    assert door["clean"] is True


def test_there_is_exactly_one_call_site_that_appends_to_a_journal():
    door = one_record()
    assert len(door["pen_call_sites"]) == 1
    assert door["pen_functions"] == [THE_SCRIBE]
    assert door["one_pen"] is True
    assert THE_PEN == "write" and THE_SCRIBE == "emit"


def test_the_reconstructor_cannot_reach_the_thing_it_reconstructs():
    door = one_record()
    assert door["the_reconstructor_is_blind"] is True
    assert BLIND_MODULE == "replay.py"
    assert "runs" not in BLIND_ALLOWED_IMPORTS
    assert "recorder" not in BLIND_ALLOWED_IMPORTS
    for name in ("Step", "all_steps", "record_corpus"):
        assert name in BLIND_NAMES


def test_the_forbidden_lists_include_the_two_this_level_is_about():
    """A clock and a logger. Every timestamp here is a declared integer tick."""
    assert "time" in FORBIDDEN_IMPORTS
    assert "datetime" in FORBIDDEN_IMPORTS
    assert "logging" in FORBIDDEN_IMPORTS
    assert "json" in FORBIDDEN_IMPORTS
    assert "open" in FORBIDDEN_CALLS
    assert "time.time" in FORBIDDEN_CALLS
    assert DEFERRED_IMPORTS == ("os", "io", "ast")


def test_the_door_notices_when_the_package_it_is_pointed_at_is_dirty(tmp_path):
    """A checker nothing can fail is not a check."""
    bad = tmp_path / "pkg"
    bad.mkdir()
    (bad / "leak.py").write_text(
        "import time\n\n\ndef go(store):\n    return store.write(time.time())\n",
        encoding="utf-8")
    door = one_record(str(bad))
    assert door["clean"] is False
    assert door["forbidden_imports"] == [("leak.py", "time")]
    assert ("leak.py", "time.time") in door["forbidden_calls"]
    assert door["one_pen"] is False
