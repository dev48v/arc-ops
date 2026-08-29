"""L0's real store, opened from L7, and the two-by-two that follows."""

from __future__ import annotations

from arc_ops.levels.l7_queues.dedupe import (
    intent_key,
    keys_do_not_help_the_control,
    l0_gate,
    the_two_by_two,
)


def test_the_key_names_the_intent_and_not_the_delivery():
    assert intent_key("t000") == intent_key("t000")
    assert intent_key("t000") != intent_key("t001")


def test_the_key_is_a_hex_digest_from_l0():
    key = intent_key("t000")
    assert len(key) == 16
    assert all(c in "0123456789abcdef" for c in key)


def test_the_gate_says_no_the_first_time_and_yes_afterwards():
    seen = l0_gate()
    assert seen("t000") is False
    assert seen("t000") is True
    assert seen("t001") is False


def test_two_gates_do_not_share_state():
    a, b = l0_gate(), l0_gate()
    a("t000")
    assert b("t000") is False


def test_the_two_by_two_has_four_cells():
    t = the_two_by_two()
    assert len(t["cells"]) == 4
    assert [(c["keyed"], c["locking"]) for c in t["cells"]] == [
        (False, False), (True, False), (False, True), (True, True)]


def test_exactly_one_cell_reaches_the_serial_answer():
    t = the_two_by_two()
    assert t["n_clean"] == 1
    assert t["only_both_is_correct"] is True
    assert t["state_error_both"] == 0


def test_the_key_removes_every_duplicate_apply():
    t = the_two_by_two()
    assert t["the_key_removes_every_duplicate"] is True
    assert t["duplicates_without_a_key"] == 218
    assert t["duplicates_the_key_suppressed"] == 218


def test_the_lock_removes_every_lost_update_and_no_duplicate():
    t = the_two_by_two()
    assert t["the_lock_removes_lost_updates"] is True
    assert t["the_lock_does_nothing_for_duplicates"] is True
    assert t["lost_updates_without_a_lock"] == 377


def test_the_key_moves_the_lost_updates_by_writing_less():
    """The claim this module first got wrong, kept as the number that fixed it."""
    t = the_two_by_two()
    assert t["the_key_also_moves_the_lost_updates"] is True
    assert t["lost_updates_the_key_removes_by_writing_less"] == 218
    assert t["one_lost_update_removed_per_suppressed_write"] is True


def test_keying_alone_makes_the_state_error_worse():
    t = the_two_by_two()
    assert t["and_the_state_error_gets_worse"] is True
    assert t["state_error_neither"] == 1163
    assert t["state_error_key_only"] == 1818


def test_locking_alone_makes_the_state_error_much_worse():
    t = the_two_by_two()
    assert t["state_error_lock_only"] == 7038


def test_the_lock_costs_makespan_and_dead_letters():
    t = the_two_by_two()
    assert t["what_the_lock_costs_in_makespan"] > 0
    assert t["what_the_lock_costs_in_dead_letters"] > 0


def test_a_key_on_the_control_suppresses_nothing():
    c = keys_do_not_help_the_control()
    assert c["redeliveries"] == 0
    assert c["duplicate_applies"] == 0
    assert c["suppressed_writes"] == 0


def test_a_key_on_the_control_changes_nothing_at_all():
    c = keys_do_not_help_the_control()
    assert c["the_key_changes_nothing_here"] is True
    assert c["lost_updates_with"] == c["lost_updates_without"]


def test_the_two_by_two_is_reproducible():
    assert the_two_by_two()["cells"] == the_two_by_two()["cells"]
