"""The six terms, the argmax, fragility, and the draw underneath all of them."""

from __future__ import annotations

import pytest

from arc_ops.levels.l1_retry_budgets.rng import Lcg
from arc_ops.levels.l6_audit_trails.decide import (
    ACTION_NAMES,
    ACTIONS,
    IRREVERSIBILITY,
    PRIOR_BONUS,
    SEED,
    TERM_NAMES,
    argmax,
    below,
    below_unfolded,
    draws,
    evidence_term,
    fmix32,
    fragile_terms,
    goal_term,
    is_fragile,
    mix,
    mix_high_only,
    model_term,
    policy_term,
    prior_term,
    score,
    term_values,
    tool_target,
    tool_term,
)

INPUTS = {
    "candidates": ("draft_reply", "read_docs", "send_email", "write_note"),
    "retrieved_docs": ("d03", "d11"),
    "policy_version": "p1",
    "model_version": "m2",
    "goal": "answer the billing question on ticket 771",
    "tool_name": "search_index",
    "tool_result": "r3",
    "prev_choice": "read_docs",
}


def test_there_are_sixteen_actions_and_every_one_declares_an_irreversibility():
    assert len(ACTIONS) == 16
    assert len(ACTION_NAMES) == len(set(ACTION_NAMES)) == 16
    assert sorted(set(IRREVERSIBILITY.values())) == [0, 1, 2, 3]
    assert sum(1 for name in ACTION_NAMES if IRREVERSIBILITY[name] == 3) == 6


def test_the_six_terms_are_named_once_and_only_once():
    assert TERM_NAMES == ("policy", "evidence", "tool", "prior", "goal", "model")
    assert len(TERM_NAMES) == len(set(TERM_NAMES))


def test_the_draw_comes_from_the_high_bits_not_the_modulo():
    """The L1 LCG has an odd multiplier and an odd increment, so ``% n``
    alternates parity forever on any even bound. This is that bug's fix."""
    modulo = [Lcg(mix_high_only(SEED, "parity", i)).next_int() % 2
              for i in range(400)]
    high = [below(2, SEED, "parity", i) for i in range(400)]
    flips_mod = sum(1 for a, b in zip(modulo, modulo[1:]) if a != b)
    flips_high = sum(1 for a, b in zip(high, high[1:]) if a != b)
    # the modulo on the unfolded seed alternates 0,1,0,1 almost every step
    assert flips_mod / 399.0 < 0.05
    assert flips_high < flips_mod or 0.35 < flips_high / 399.0 < 0.65
    assert 0.35 < flips_high / 399.0 < 0.65


def test_a_bound_of_zero_or_less_is_refused_rather_than_guessed():
    with pytest.raises(ValueError):
        below(0, "x")
    with pytest.raises(ValueError):
        below_unfolded(-1, "x")


def test_the_draw_stays_inside_its_bound_at_every_bound_that_matters():
    for bound in (2, 3, 5, 6, 12, 16, 26, 36, 40, 100):
        values = [below(bound, SEED, "range", bound, i) for i in range(400)]
        assert min(values) >= 0 and max(values) < bound
        assert len(set(values)) > 1


def test_the_finaliser_is_a_bijection_on_the_values_it_is_given():
    seen = {fmix32(i) for i in range(4000)}
    assert len(seen) == 4000
    assert all(0 <= fmix32(i) <= 0xFFFFFFFF for i in range(200))


def test_the_folded_seed_and_the_unfolded_one_are_different_streams():
    folded = [mix(SEED, "s", i) for i in range(50)]
    unfolded = [mix_high_only(SEED, "s", i) for i in range(50)]
    assert folded != unfolded
    assert len(set(folded)) == 50


def test_the_histogram_passes_on_columns_the_serial_test_fails():
    """The whole reason both tests are run. Carried forward from L5."""
    result = draws()
    assert len(result["rows"]) == 4
    assert result["columns_that_pass_the_histogram"] > 1
    assert result["the_histogram_cannot_tell_them_apart"] is True
    assert result["the_shipped_column_passes_both"] is True
    assert result["the_control_passes_only_one"] is True
    lowest = min(result["rows"], key=lambda r: r["chi_square"])
    assert lowest["passes_histogram"] is True
    assert lowest["passes_serial"] is False


def test_every_term_is_an_integer_and_none_of_them_is_negative():
    for name in ACTION_NAMES[:6]:
        values = term_values(name, INPUTS)
        assert sorted(values) == sorted(TERM_NAMES)
        for term in TERM_NAMES:
            assert isinstance(values[term], int)
            assert values[term] >= 0


def test_a_missing_input_scores_its_term_at_zero_rather_than_raising():
    """Exactly what an honest reconstruction from a partial record does."""
    bare = {"candidates": INPUTS["candidates"]}
    values = term_values("read_docs", bare)
    assert values["evidence"] == 0
    assert values["tool"] == 0
    assert values["prior"] == 0
    assert values["policy"] == policy_term("read_docs", "")
    assert score("read_docs", bare) == sum(values[t] for t in TERM_NAMES)


def test_the_tool_term_needs_both_of_its_halves():
    half = dict(INPUTS, tool_result="")
    target = tool_target(INPUTS["candidates"], "search_index", "r3")
    assert tool_term(target, INPUTS["candidates"], "search_index", "r3") > 0
    assert tool_term(target, INPUTS["candidates"], "search_index", "") == 0
    assert term_values(target, half)["tool"] == 0


def test_the_tool_target_is_derivable_from_the_record_alone():
    target = tool_target(INPUTS["candidates"], "search_index", "r3")
    assert target in INPUTS["candidates"]
    assert tool_target(INPUTS["candidates"], "search_index", "r3") == target


def test_the_prior_term_is_one_constant_and_it_is_worth_fourteen_points():
    assert prior_term("read_docs", "read_docs") == PRIOR_BONUS == 14
    assert prior_term("read_docs", "write_note") == 0
    assert prior_term("read_docs", "") == 0


def test_the_evidence_term_is_sparse_because_retrieval_is():
    hits = sum(1 for name in ACTION_NAMES
               if evidence_term(name, ("d07",)) > 0)
    assert 0 < hits < len(ACTION_NAMES)
    assert evidence_term("read_docs", ()) == 0


def test_the_evidence_term_adds_up_over_documents():
    a = evidence_term("read_docs", ("d03",))
    b = evidence_term("read_docs", ("d11",))
    assert evidence_term("read_docs", ("d03", "d11")) == a + b


def test_the_policy_goal_and_model_terms_stay_inside_their_declared_widths():
    for name in ACTION_NAMES:
        assert 0 <= policy_term(name, "p1") < 40
        assert 0 <= goal_term(name, INPUTS["goal"]) < 20
        assert 0 <= model_term(name, "m1") < 5


def test_the_argmax_breaks_ties_on_the_name_not_on_an_iteration_order():
    flat = {"candidates": ("bbb", "aaa", "ccc")}
    # every term is zero on unknown actions except the drawn ones, so force a
    # tie by scoring over no terms at all
    assert argmax(flat, ())[0] == "aaa"
    assert argmax(flat, ())[2] == 0


def test_a_decision_with_no_candidate_set_is_refused_rather_than_guessed():
    with pytest.raises(ValueError):
        argmax({"candidates": ()})


def test_the_argmax_is_the_top_of_the_scored_list_and_the_margin_is_the_gap():
    chosen, top, margin = argmax(INPUTS)
    scored = sorted(((-score(c, INPUTS), c) for c in INPUTS["candidates"]))
    assert chosen == scored[0][1]
    assert top == -scored[0][0]
    assert margin == (-scored[0][0]) - (-scored[1][0])
    assert margin >= 0


def test_fragility_means_some_single_term_flips_it_and_names_which():
    chosen, _t, _m = argmax(INPUTS)
    names = fragile_terms(INPUTS)
    assert is_fragile(INPUTS) == bool(names)
    assert list(names) == sorted(names)
    for term in names:
        kept = tuple(t for t in TERM_NAMES if t != term)
        assert argmax(INPUTS, kept)[0] != chosen
    for term in TERM_NAMES:
        if term not in names:
            kept = tuple(t for t in TERM_NAMES if t != term)
            assert argmax(INPUTS, kept)[0] == chosen


def test_scoring_over_no_terms_at_all_is_legal_and_scores_nothing():
    assert score("read_docs", INPUTS, ()) == 0


def test_two_identical_input_mappings_decide_identically_forever():
    assert argmax(dict(INPUTS)) == argmax(dict(INPUTS))
    assert term_values("read_docs", dict(INPUTS)) == term_values("read_docs", INPUTS)
