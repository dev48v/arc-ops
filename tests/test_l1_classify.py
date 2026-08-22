"""Retry only what is retryable, and the L0 interaction measured in cents."""

from __future__ import annotations

import pytest

from arc_ops.levels.l1_retry_budgets.classify import (
    AMBIGUOUS,
    INTENDED_CENTS,
    NON_RETRYABLE,
    POLICIES,
    RETRYABLE,
    WORKLOAD,
    class_table,
    classify,
    interaction_matrix,
    retry_everything,
    retry_retryable_only,
    retry_retryable_or_idempotent,
    score_all,
    score_policy,
)


# ------------------------------------------------------------- the classifier
def test_every_status_lands_in_exactly_one_class():
    assert not set(RETRYABLE) & set(NON_RETRYABLE)
    assert not set(RETRYABLE) & set(AMBIGUOUS)
    assert not set(NON_RETRYABLE) & set(AMBIGUOUS)
    for s in RETRYABLE:
        assert classify(s) == "retryable"
    for s in NON_RETRYABLE:
        assert classify(s) == "non_retryable"
    for s in AMBIGUOUS:
        assert classify(s) == "ambiguous"


def test_an_unknown_status_raises_rather_than_defaulting_to_retryable():
    with pytest.raises(KeyError):
        classify("418")
    with pytest.raises(KeyError):
        classify("")


def test_a_409_is_not_retryable_because_it_is_l0_answering():
    assert classify("409") == "non_retryable"


# ---------------------------------------------------------------- the policies
def test_the_control_retries_absolutely_everything():
    for status in RETRYABLE + NON_RETRYABLE + AMBIGUOUS:
        assert retry_everything(status, False) is True
        assert retry_everything(status, True) is True


def test_the_middle_policy_stops_at_the_request_and_not_at_the_effect():
    assert retry_retryable_only("503", False) is True
    assert retry_retryable_only("400", True) is False
    assert retry_retryable_only("timeout", True) is False, "it retried an ambiguous call"


def test_the_full_rule_gates_the_ambiguous_class_on_the_key_and_nothing_else():
    assert retry_retryable_or_idempotent("503", False) is True
    assert retry_retryable_or_idempotent("400", True) is False
    assert retry_retryable_or_idempotent("timeout", True) is True
    assert retry_retryable_or_idempotent("timeout", False) is False
    assert retry_retryable_or_idempotent("lost_ack", False) is False


def test_all_three_policies_are_registered():
    assert set(POLICIES) == {
        "retry_everything",
        "retry_retryable_only",
        "retry_retryable_or_idempotent",
    }


# ----------------------------------------------------------------- the workload
def test_the_workload_covers_all_three_classes_with_the_answer_key_separate():
    kinds = [c.kind for c in WORKLOAD]
    assert kinds.count("retryable") == 5
    assert kinds.count("non_retryable") == 4
    assert kinds.count("ambiguous") == 3
    # every ambiguous call landed its effect; nothing else touched the ledger
    for c in WORKLOAD:
        assert c.effect_landed is (c.kind == "ambiguous")
    assert INTENDED_CENTS == 9500 + 12000 + 7700 == 29200


def test_two_of_the_three_ambiguous_calls_carry_no_key():
    ambiguous = [c for c in WORKLOAD if c.kind == "ambiguous"]
    assert sum(1 for c in ambiguous if not c.keyed) == 2


def test_the_class_table_labels_every_call():
    rows = class_table()
    assert len(rows) == len(WORKLOAD)
    assert {r["class"] for r in rows} == {"retryable", "non_retryable", "ambiguous"}


# ---------------------------------------------------- retrying the unretryable
def test_the_control_wastes_three_attempts_on_every_non_retryable_call():
    s = score_policy("retry_everything")
    assert s.wasted_retries == 4 * 3 == 12
    assert s.attempts == 32


def test_classifying_removes_every_wasted_attempt():
    for name in ("retry_retryable_only", "retry_retryable_or_idempotent"):
        assert score_policy(name).wasted_retries == 0


def test_all_three_policies_rescue_exactly_the_same_five_calls():
    """They do not differ in what they fix. They differ in what they break."""
    assert {score_policy(name).recovered for name in POLICIES} == {5}


def test_a_lower_per_call_limit_lowers_only_the_waste():
    for k in (1, 2, 3, 5):
        s = score_policy("retry_everything", max_retries=k)
        assert s.wasted_retries == 4 * k
        assert s.recovered == 5


# ------------------------------------------------------------ the L0 interaction
def test_the_control_double_charges_three_times_for_29200_cents():
    s = score_policy("retry_everything")
    assert s.duplicate_effects == 3
    assert s.duplicate_cents == 29200
    assert s.overcharge_cents == 29200
    assert s.charged_cents == 2 * INTENDED_CENTS


def test_the_correct_retry_policy_still_double_charges_without_l0():
    """L1 alone is not enough, and the number is the keyed ambiguous call."""
    s = score_policy("retry_retryable_or_idempotent")
    assert s.duplicate_effects == 1
    assert s.overcharge_cents == 7700


def test_l0_removes_every_duplicate_without_the_policy_changing_at_all():
    for name in POLICIES:
        s = score_policy(name, guarded=True)
        assert s.duplicate_effects == 0, name
        assert s.overcharge_cents == 0, name
        assert s.charged_cents == INTENDED_CENTS


def test_l0_does_nothing_about_the_wasted_attempts():
    s = score_policy("retry_everything", guarded=True)
    assert s.wasted_retries == 12
    assert s.attempts == 32


def test_the_two_by_two_shows_that_neither_mechanism_covers_the_other():
    m = interaction_matrix()
    assert m["neither"] == {
        "wasted_retries": 12,
        "duplicate_effects": 3,
        "overcharge_cents": 29200,
        "client_uncertain": 0,
        "attempts": 32,
    }
    assert m["l1_only"]["wasted_retries"] == 0
    assert m["l1_only"]["duplicate_effects"] == 1
    assert m["l0_only"]["wasted_retries"] == 12
    assert m["l0_only"]["duplicate_effects"] == 0
    assert m["both"]["wasted_retries"] == 0
    assert m["both"]["duplicate_effects"] == 0
    assert m["both"]["overcharge_cents"] == 0


def test_declining_to_retry_an_ambiguous_call_is_safe_and_leaves_the_client_blind():
    """The third cost, which the safe-looking policy pays instead."""
    safe = score_policy("retry_retryable_only")
    full = score_policy("retry_retryable_or_idempotent", guarded=True)
    assert safe.duplicate_effects == 0
    assert safe.client_uncertain == 3
    assert full.duplicate_effects == 0
    assert full.client_uncertain == 2, "only the unkeyed calls stay unresolved"


def test_the_ledger_always_ends_with_exactly_one_effect_per_ambiguous_call_when_guarded():
    for name in POLICIES:
        s = score_policy(name, guarded=True)
        assert s.resolved == len(WORKLOAD)


def test_score_all_covers_every_policy_in_both_configurations():
    rows = score_all()
    assert len(rows) == 6
    assert {r.guarded for r in rows} == {True, False}
    assert all(r.duplicate_effects == 0 for r in rows if r.guarded)
    assert sum(r.duplicate_effects for r in rows if not r.guarded) == 4


def test_the_scores_are_deterministic():
    assert score_policy("retry_everything").as_dict() == score_policy("retry_everything").as_dict()
    assert interaction_matrix() == interaction_matrix()
