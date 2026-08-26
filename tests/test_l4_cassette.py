"""The tape, the four keys, and what happens the first time the harness changes."""

from __future__ import annotations

import pytest

from arc_ops.levels.l4_determinism.cassette import (
    KEY_MODES,
    MISS_MODES,
    SELF_CHECKS,
    Cassette,
    NotRecorded,
    canonical_prompt,
)
from arc_ops.levels.l4_determinism.entropy import all_live
from arc_ops.levels.l4_determinism.harness import DEFAULT_CONFIG, run
from arc_ops.levels.l4_determinism.model import BY_ID
from arc_ops.levels.l4_determinism.replay import (
    DRIFTS,
    WORLDS,
    a_replay_that_recalls_the_model,
    a_stale_tape_lies_more_often_than_it_fails,
    control_table,
    key_matrix,
    no_replay,
    record_and_replay,
    seed_only,
    sweep_nonces,
    tape_survives_a_change,
    what_makes_a_payload_key_hit,
    what_the_clean_key_still_misses,
)
from arc_ops.levels.l4_determinism.transport import (
    ToolCall,
    retry_and_replay_are_the_same_bytes,
)


# ---------------------------------------------------------------------- the key
def test_there_are_four_keys_and_two_miss_policies():
    assert KEY_MODES == ("ordinal", "payload", "intent", "intent_occurrence")
    assert MISS_MODES == ("live", "strict")


def test_an_unknown_key_or_miss_policy_is_an_error_not_a_fallback():
    with pytest.raises(KeyError):
        Cassette(key_mode="md5")
    with pytest.raises(KeyError):
        Cassette(on_miss="shrug")


def test_the_canonical_prompt_drops_the_delivery_and_keeps_the_state():
    case = BY_ID["c01"]
    a = canonical_prompt(case, 0, "abc", 3)
    assert a == canonical_prompt(case, 0, "abc", 3)
    assert a != canonical_prompt(case, 1, "abc", 3)
    assert a != canonical_prompt(case, 0, "xyz", 3)
    assert "abc" in a


def test_the_occurrence_counter_separates_a_deliberate_second_call():
    tape = Cassette(key_mode="intent_occurrence")
    call = ToolCall(0, "queue.push", "board/triage", 0, "tag", "rid-a", 1)
    assert tape.tool_key(call, 0) != tape.tool_key(call, 5)


def test_an_intent_key_does_not():
    tape = Cassette(key_mode="intent")
    call = ToolCall(0, "queue.push", "board/triage", 0, "tag", "rid-a", 1)
    assert tape.tool_key(call, 0) == tape.tool_key(call, 5)


def test_a_payload_key_separates_the_two_things_you_did_not_want_separated():
    wire = retry_and_replay_are_the_same_bytes()
    assert wire["same_intent_all_three"] is True
    assert wire["same_payload_any_two"] is False
    assert wire["payload_differs_on"] == ["request_id", "issued_at", "attempt"]


def test_an_ordinal_key_cannot_separate_a_retry_either():
    """It is the same step, so it is the same position."""
    assert retry_and_replay_are_the_same_bytes()["ordinal_separates_the_retry"] is False


# ------------------------------------------------------------- the self-checks
def test_a_replay_harness_runs_five_checks_and_none_of_them_mentions_the_tape():
    assert len(SELF_CHECKS) == 5
    for name in SELF_CHECKS:
        assert "tape" not in name and "cassette" not in name.replace("cassette_loaded", "")


def test_the_control_passes_all_five_while_replaying_nothing():
    """THE CONTROL. This is the L4 shape of charge_without_key."""
    control = seed_only()
    assert control["calls_off_the_tape"] == 0
    assert control["self_checks_passed"] == control["self_checks_total"] == 5
    assert control["model_layer_is_actually_pinned"] is True


def test_the_seed_buys_a_percentage_point_and_a_half_over_no_replay_at_all():
    table = control_table()
    assert table["replays"] == 960
    assert table["real_reproduction"] == 1.0
    assert 0.0 < table["what_the_seed_buys"] < 0.05
    assert table["calls_the_control_took_off_the_tape"] == 0
    assert table["every_mode_passes_every_self_check"] is True


def test_the_other_control_is_run_it_twice_and_hope():
    plain = no_replay()
    assert plain["calls_off_the_tape"] == 0
    assert 0 <= plain["decisions_reproduced"] <= plain["of"]


# ---------------------------------------------------- replaying the same harness
def test_a_replay_of_the_code_that_recorded_it_makes_three_keys_look_fine():
    """Which is the trap. This is the only test a cassette usually gets."""
    matrix = key_matrix()
    assert matrix["n_clean"] == 4
    assert matrix["this_is_the_replay_that_proves_nothing"] is True


def test_the_payload_key_never_hits_at_all_as_it_ships():
    report, _, _ = record_and_replay(0, key_mode="payload", on_miss="live")
    assert report.tool_from_tape == 0
    assert report.model_from_tape == 0
    assert report.tool_live == DEFAULT_CONFIG.steps


def test_a_payload_keyed_cassette_is_numerically_no_cassette_at_all():
    payload = sweep_nonces(key_mode="payload")
    assert payload["calls_off_the_tape"] == 0
    assert payload["tape_share"] == 0.0


def test_the_intent_key_hits_and_conflates():
    report, _, _ = record_and_replay(0, key_mode="intent", on_miss="live")
    assert report.tool_from_tape > 0
    assert report.tool_conflated > 0
    assert report.honest is False


def test_strict_mode_refuses_rather_than_calling_the_thing_it_was_replaying():
    report, _, _ = record_and_replay(0, key_mode="payload", on_miss="strict")
    assert report.completed is False
    assert report.refused_at >= 0
    assert report.tool_live >= 0, "a refusal is not a negative live call"


def test_strict_mode_raises_a_named_exception_and_not_a_generic_one():
    tape = Cassette(key_mode="payload", on_miss="strict")
    run(0, all_live().at(0), DEFAULT_CONFIG, tape=tape)
    tape.seal()
    with pytest.raises(NotRecorded):
        run(0, all_live().at(1), DEFAULT_CONFIG, tape=tape)


# ----------------------------------------------- THE ONE THAT MATTERS: the drift
def test_the_two_drifts_change_no_decision():
    """Neither edit is a behaviour change. That is the whole point of choosing them."""
    ent = all_live().at(1)
    plain = run(0, ent, DEFAULT_CONFIG)
    revised = run(0, ent, DEFAULT_CONFIG.with_(revision=1))
    assert revised.decisions == plain.decisions
    assert revised.text == plain.text
    assert revised.payload != plain.payload


def test_no_key_survives_a_step_being_inserted():
    drift = tape_survives_a_change()
    assert drift["clean_after_an_inserted_step"] == 0
    assert drift["clean_when_nothing_changed"] > 0
    assert list(drift["drifts"]) == list(DRIFTS)
    assert list(drift["worlds"]) == list(WORLDS)


def test_an_ordinal_tape_answers_every_call_and_almost_all_of_them_are_wrong():
    row = tape_survives_a_change()["ordinal_after_an_extra_step"]
    assert row["called_live"] == 0, "it never once says it does not know"
    assert row["answers_recorded_for_something_else"] > 0
    assert row["silently_wrong"] is True


def test_a_field_that_changes_no_behaviour_empties_the_payload_tool_tape():
    drift = tape_survives_a_change()
    before = drift["payload_before_the_no_op_field"]
    after = drift["payload_after_a_no_op_field"]
    assert before["tool_from_tape"] > 0
    assert after["tool_from_tape"] == 0
    assert after["model_from_tape"] == before["model_from_tape"]
    assert after["answers_recorded_for_something_else"] == 0, "it fails loudly"


def test_the_clean_key_notices_the_drift_instead_of_serving_through_it():
    drift = tape_survives_a_change()
    clean = drift["intent_occurrence_after_an_extra_step"]
    ordinal = drift["ordinal_after_an_extra_step"]
    assert clean["called_live"] > ordinal["called_live"]


def test_a_stale_tape_lies_far_more_often_than_it_fails():
    stale = a_stale_tape_lies_more_often_than_it_fails()
    assert stale["trials_per_key"] == 60
    by_key = {r["key"]: r for r in stale["rows"]}
    assert by_key["ordinal"]["called_live"] == 0
    assert by_key["ordinal"]["lie_rate"] > 0.9
    assert stale["keys_that_never_lie"] == []


def test_and_only_two_of_the_four_keys_change_a_decision():
    stale = a_stale_tape_lies_more_often_than_it_fails()
    by_key = {r["key"]: r for r in stale["rows"]}
    assert by_key["intent_occurrence"]["replays_whose_decisions_were_not_what_the_new_code_does"] == 0
    assert by_key["payload"]["replays_whose_decisions_were_not_what_the_new_code_does"] == 0
    assert set(stale["keys_that_change_a_decision"]) == {"ordinal", "intent"}


# ------------------------------------------------------ what the tape leaves out
def test_every_http_level_cassette_recalls_the_model_on_every_step():
    recall = a_replay_that_recalls_the_model()
    assert recall["every_http_replay_recalls_the_model"] is True
    assert recall["http_level_replay_model_calls"] == DEFAULT_CONFIG.steps
    for row in recall["rows"]:
        assert row["tools_only_model_live"] == DEFAULT_CONFIG.steps


def test_the_tool_tape_is_full_three_rungs_before_the_model_tape_has_one_entry():
    ladder = what_makes_a_payload_key_hit()
    assert ladder["hits_nothing_until"] == "+ wall_clock"
    assert ladder["full_tool_tape_at"] == "+ wall_clock"
    assert ladder["full_model_tape_at"] == "+ the cache-buster"
    assert ladder["l0_volatile_fields"] == ["request_id", "issued_at", "attempt"]


def test_making_a_payload_key_work_means_deleting_l0s_volatile_fields():
    """A payload key with those removed IS an intent key."""
    rows = what_makes_a_payload_key_hit()["rows"]
    assert rows[0]["tool_from_tape"] == 0
    assert rows[-1]["tool_from_tape"] == DEFAULT_CONFIG.steps
    assert rows[-1]["model_from_tape"] == DEFAULT_CONFIG.steps


def test_the_clean_key_still_misses_the_document_window():
    """It canonicalises the prompt, so it cannot see which docs were actually shown."""
    missed = what_the_clean_key_still_misses()
    assert missed["model_from_tape"] > 0
    assert missed["different_document_window"] > 0
    assert missed["the_fix_is_not_a_better_hash"] is True


def test_a_sealed_tape_stops_writing():
    tape = Cassette(key_mode="intent_occurrence")
    run(0, all_live().at(0), DEFAULT_CONFIG, tape=tape)
    size = tape.size
    tape.seal()
    assert tape.recording is False
    run(0, all_live().at(1), DEFAULT_CONFIG, tape=tape)
    assert tape.size == size
