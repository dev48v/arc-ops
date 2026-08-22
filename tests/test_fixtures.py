"""Score every key strategy against the labelled set, both directions."""

from __future__ import annotations

from arc_ops.levels.l0_idempotency.fixtures import KEY_PAIRS, score_all, score_strategy
from arc_ops.levels.l0_idempotency.keys import (
    KEY_STRATEGIES,
    intent_key,
    naive_canonical_key,
    payload_key,
    payload_key_sorted,
)


def by_name():
    return {s.strategy: s for s in score_all()}


def test_the_fixture_set_is_balanced_and_labelled():
    same = [p for p in KEY_PAIRS if p.same]
    differ = [p for p in KEY_PAIRS if not p.same]
    assert len(KEY_PAIRS) == 14
    assert len(same) == 7 and len(differ) == 7
    assert len({p.id for p in KEY_PAIRS}) == len(KEY_PAIRS), "two pairs share an id"
    assert all(p.why for p in KEY_PAIRS), "a pair has no stated reason"


def test_no_pair_carries_its_own_answer():
    # The label lives on the KeyPair, never inside a request, so no key
    # function can read it by accident.
    for pair in KEY_PAIRS:
        for side in (pair.a, pair.b):
            assert "same" not in side and "label" not in side
            assert set(side) == {"operation", "resource", "actor", "payload"}


def test_intent_is_the_only_strategy_with_no_errors():
    scores = by_name()
    assert scores["intent"].errors == 0
    assert scores["intent"].correct == len(KEY_PAIRS)
    for name in ("payload", "payload_sorted", "naive_canonical"):
        assert scores[name].errors > 0, "%s stopped being a control" % name


def test_payload_hash_fails_in_both_directions():
    score = score_strategy(payload_key, name="payload")
    assert score.missed_dedup == 7, "expected every same-intent pair to be missed"
    assert score.wrong_dedup == 3, "expected three catastrophic merges"
    assert score.correct == 4


def test_sorting_keys_fixes_ordering_and_nothing_else():
    plain = score_strategy(payload_key, name="payload")
    sorted_ = score_strategy(payload_key_sorted, name="payload_sorted")
    assert sorted_.missed_dedup < plain.missed_dedup
    assert sorted_.wrong_dedup == plain.wrong_dedup == 3
    assert set(sorted_.wrong_ids) == set(plain.wrong_ids)


def test_the_catastrophic_merges_are_the_ones_with_identical_bodies():
    score = score_strategy(payload_key_sorted, name="payload_sorted")
    assert set(score.wrong_ids) == {
        "same-body-other-invoice",
        "same-body-other-account",
        "same-body-other-actor",
    }


def test_naive_canonical_only_fails_on_type_and_delimiter():
    score = score_strategy(naive_canonical_key, name="naive_canonical")
    assert score.missed_dedup == 0
    assert set(score.wrong_ids) == {"delimiter-collision", "list-vs-string"}


def test_intent_key_is_stable_under_a_different_hash():
    a = score_strategy(intent_key, name="intent")
    b = score_strategy(lambda r: intent_key(r, hash_fn=lambda t: t), name="intent-raw")
    assert (a.correct, a.errors) == (b.correct, b.errors)


def test_every_registered_strategy_is_scored():
    assert set(by_name()) == set(KEY_STRATEGIES)


def test_scores_are_deterministic():
    assert [s.as_dict() for s in score_all()] == [s.as_dict() for s in score_all()]
