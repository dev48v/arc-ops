"""The corpus: twenty-four hand-written runs and what their steps actually are."""

from __future__ import annotations

import pytest

from arc_ops.levels.l6_audit_trails.decide import (
    ACTION_NAMES,
    IRREVERSIBILITY,
    TERM_NAMES,
    argmax,
)
from arc_ops.levels.l6_audit_trails.runs import (
    BY_ID,
    DOC_IDS,
    RUN_IDS,
    RUNS,
    TARGETS,
    TOOL_NAMES,
    Run,
    all_steps,
    corpus_stats,
    incidents,
    margin_histogram,
    steps_of,
)


def test_there_are_twenty_four_runs_and_every_id_is_unique():
    assert len(RUNS) == 24
    assert len(RUN_IDS) == len(set(RUN_IDS)) == 24
    assert sorted(BY_ID) == sorted(RUN_IDS)


def test_every_run_plans_only_actions_that_exist():
    for run in RUNS:
        assert len(run.plan) >= 4
        for name in run.plan:
            assert name in IRREVERSIBILITY
        for index in run.tools:
            assert 0 <= index < len(run.plan)


def test_a_run_naming_an_unknown_action_is_refused_at_construction():
    with pytest.raises(KeyError):
        Run("rXX", "a", "g", "p1", "m1", ("read_docs", "teleport"), ())


def test_a_run_calling_a_tool_at_a_step_that_does_not_exist_is_refused():
    with pytest.raises(ValueError):
        Run("rXX", "a", "g", "p1", "m1", ("read_docs", "write_note"), (7,))


def test_a_one_step_run_is_refused_because_it_has_no_prior_term_to_lose():
    with pytest.raises(ValueError):
        Run("rXX", "a", "g", "p1", "m1", ("read_docs",), ())


def test_the_corpus_is_one_hundred_and_fifty_six_decisions():
    steps = all_steps()
    assert len(steps) == 156
    assert sum(len(r.plan) for r in RUNS) == 156


def test_every_step_is_internally_consistent():
    for step in all_steps():
        assert step.intended in step.candidates
        assert step.chosen in step.candidates
        assert 3 <= len(step.candidates) <= 5
        assert len(step.candidates) == len(set(step.candidates))
        assert list(step.candidates) == sorted(step.candidates)
        assert len(step.retrieved_docs) <= 4
        assert list(step.retrieved_docs) == sorted(step.retrieved_docs)
        for doc in step.retrieved_docs:
            assert doc in DOC_IDS
        assert step.target in TARGETS
        assert step.margin >= 0
        assert step.irreversibility == IRREVERSIBILITY[step.chosen]


def test_the_tool_fields_arrive_together_or_not_at_all():
    for step in all_steps():
        assert bool(step.tool_name) == bool(step.tool_result)
        if step.tool_name:
            assert step.tool_name in TOOL_NAMES
            assert step.index in BY_ID[step.run_id].tools


def test_the_prior_choice_is_the_previous_step_and_empty_at_the_start():
    for run_id in RUN_IDS:
        steps = steps_of(run_id)
        assert steps[0].prev_choice == ""
        for earlier, later in zip(steps, steps[1:]):
            assert later.prev_choice == earlier.chosen
            assert later.index == earlier.index + 1


def test_the_chosen_action_really_is_the_argmax_of_its_own_inputs():
    for step in all_steps():
        chosen, _top, margin = argmax(step.inputs())
        assert chosen == step.chosen
        assert margin == step.margin


def test_fragility_agrees_with_the_terms_it_names():
    for step in all_steps():
        assert step.fragile == bool(step.fragile_terms)
        for term in step.fragile_terms:
            assert term in TERM_NAMES
            kept = tuple(t for t in TERM_NAMES if t != term)
            assert argmax(step.inputs(), kept)[0] != step.chosen


def test_the_outcome_is_derived_and_never_stored():
    for step in all_steps():
        if step.failed:
            assert step.outcome == "failed"
        elif step.irreversibility > 0:
            assert step.outcome == "applied"
        else:
            assert step.outcome == "read"


def test_an_incident_is_an_irreversible_step_and_nothing_else():
    inc = incidents()
    assert len(inc) == 38
    for step in inc:
        assert step.irreversibility == 3
    assert all(s.incident is (s.irreversibility == 3) for s in all_steps())


def test_the_corpus_headline_numbers_are_the_ones_the_level_quotes():
    c = corpus_stats()
    assert c["runs"] == 24
    assert c["steps"] == 156
    assert c["actions"] == len(ACTION_NAMES) == 16
    assert c["documents"] == 36
    assert c["incidents"] == 38
    assert c["fragile"] == 113
    assert c["steps_with_a_tool_call"] == 45
    assert c["steps_with_no_retrieval"] == 28
    assert c["failed_steps"] == 20


def test_the_irreversible_steps_are_more_fragile_than_the_corpus():
    c = corpus_stats()
    assert c["fragile_share_among_incidents"] > c["fragile_share"]


def test_the_script_is_not_the_log():
    """The score does not know the run's script exists, so following it is a
    minority outcome. Reading the plan tells you nothing about what happened."""
    c = corpus_stats()
    assert 0.0 < c["on_script_share"] < 0.5
    assert c["off_script"] + sum(1 for s in all_steps() if s.on_script) == 156


def test_every_term_flips_at_least_one_decision_somewhere():
    c = corpus_stats()
    for term in TERM_NAMES:
        assert c["flipping_terms"][term] > 0
    assert c["single_most_load_bearing_term"] in TERM_NAMES


def test_the_margin_histogram_accounts_for_every_step():
    m = margin_histogram()
    assert sum(m["overall"]) == 156
    assert sum(m["incident"]) == m["incident_steps"] == 38
    assert len(m["overall"]) == len(m["incident"]) == len(m["edges"])


def test_the_corpus_is_a_pure_function_of_the_seed():
    first = [s.chosen for s in all_steps()]
    second = [s.chosen for s in all_steps()]
    assert first == second
    assert steps_of("r01") is steps_of("r01")


def test_a_different_seed_is_a_different_corpus():
    other = [s.chosen for s in all_steps(999)]
    assert other != [s.chosen for s in all_steps()]
    assert len(other) == 156
