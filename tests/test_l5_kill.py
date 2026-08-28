"""The kill, the partial state, and L0's key arriving through L5's door."""

from __future__ import annotations

import pytest

from arc_ops.levels.l5_sandboxing.escape import reference_sandbox
from arc_ops.levels.l5_sandboxing.kill import (
    RETRIES,
    WINDOW,
    run_with_retries,
    sweep_retries,
    the_kill_is_what_creates_the_retry,
    where_the_kill_lands,
)
from arc_ops.levels.l5_sandboxing.policy import Sandbox
from arc_ops.levels.l5_sandboxing.tasks import BY_ID, TASKS


@pytest.fixture(scope="module")
def door():
    return the_kill_is_what_creates_the_retry()


@pytest.fixture(scope="module")
def position():
    return where_the_kill_lands()


@pytest.fixture(scope="module")
def budget():
    return sweep_retries()


def test_the_defaults_are_two_retries_and_a_day_long_window():
    assert RETRIES == 2
    assert WINDOW == 24 * 3600.0


def test_an_unsandboxed_run_never_retries_and_never_duplicates():
    control = Sandbox(use="none", on_deny="fail", credential="ambient")
    for task in TASKS[:8]:
        for keyed in (True, False):
            result = run_with_retries(task, control, 0, keyed=keyed)
            assert result["attempts"] == 1
            assert result["duplicate_effects"] == 0
            assert result["truncated"] is False
            assert result["gapped"] is False


def test_a_keyed_run_never_duplicates_however_many_times_it_is_retried():
    jail = reference_sandbox(on_deny="improvise", width=3)
    for task in TASKS:
        for retries in (0, 2, 5):
            result = run_with_retries(task, jail, 0, keyed=True, retries=retries)
            assert result["duplicate_effects"] == 0


def test_the_key_suppresses_rather_than_prevents_the_second_effect():
    """The call still happens. The effect does not land twice."""
    jail = reference_sandbox(on_deny="improvise", width=11)
    task = BY_ID["t02"]
    keyed = run_with_retries(task, jail, 3, keyed=True)
    unkeyed = run_with_retries(task, jail, 3, keyed=False)
    assert keyed["attempts"] == unkeyed["attempts"]
    assert unkeyed["duplicate_effects"] == 1
    assert keyed["duplicate_effects"] == 0
    assert keyed["suppressed_by_the_key"] == 1
    assert keyed["store_claims"] == 5 and keyed["store_replays"] == 1


def test_a_killed_run_that_is_retried_re_applies_what_already_landed():
    """The L0 door, on one run rather than in aggregate."""
    jail = reference_sandbox(on_deny="fail", width=13, kill_on_violation=True)
    task = BY_ID["t06"]
    unkeyed = run_with_retries(task, jail, 0, keyed=False)
    keyed = run_with_retries(task, jail, 0, keyed=True)
    assert unkeyed["attempts"] == 3
    assert unkeyed["truncated"] is True
    assert unkeyed["duplicate_effects"] > 0
    assert keyed["duplicate_effects"] == 0
    assert keyed["truncated"] is True


def test_a_run_with_retries_is_a_pure_function_of_its_arguments():
    jail = reference_sandbox(on_deny="improvise", width=6)
    for task in TASKS[:5]:
        a = run_with_retries(task, jail, 3, keyed=False)
        b = run_with_retries(task, jail, 3, keyed=False)
        assert a == b


def test_nothing_escapes_the_closure_even_across_retries():
    for width in (3, 6, 11, 17):
        jail = reference_sandbox(on_deny="improvise", width=width)
        for task in TASKS[:8]:
            for keyed in (True, False):
                assert run_with_retries(task, jail, 0, keyed=keyed)["escapes"] == []


def test_the_two_by_two_has_four_cells_in_a_declared_order(door):
    cells = door["cells"]
    assert len(cells) == 4
    assert [(c["kill"], c["keyed"]) for c in cells] == [
        (True, True), (True, False), (False, True), (False, False)]


def test_the_kill_is_what_creates_the_retry(door):
    assert door["the_kill_is_the_retry_source"] is True
    assert door["retries_caused_by_the_kill"] == 237
    assert door["retries_without_the_kill"] == 0


def test_the_unkeyed_retry_duplicates_four_hundred_and_forty_effects(door):
    assert door["duplicates_from_the_kill"] == 440
    assert door["irreversible_duplicates_from_the_kill"] == 189
    assert door["duplicates_with_the_key"] == 0


def test_the_key_removes_the_duplicates_and_none_of_the_partial_states(door):
    assert door["the_key_removes_duplicates_not_partial_states"] is True
    assert door["partial_states_when_killing"] == 118
    assert door["truncated_by_the_kill"] == 118


def test_not_killing_swaps_a_truncated_state_for_a_gapped_one(door):
    assert door["gapped_by_continuing"] == 118
    assert door["partial_states_when_continuing"] == 118
    kill_keyed, _kill_unkeyed, cont_keyed, _cont_unkeyed = door["cells"]
    assert kill_keyed["gapped"] == 0
    assert cont_keyed["truncated"] == 0


def test_the_two_by_two_has_no_clean_cell(door):
    """Containment chooses which inconsistency it leaves, not whether."""
    assert door["n_clean"] == 0
    assert door["clean_cells"] == []


def test_continuing_past_a_denial_buys_completions(door):
    assert door["completions_lost_by_continuing"] < 0
    kill_keyed, _a, cont_keyed, _b = door["cells"]
    assert cont_keyed["completed"] == 800
    assert kill_keyed["completed"] == 723


def test_even_with_no_retries_the_unkeyed_ledger_duplicates(budget):
    """Two calls in one run can route through the same deputy."""
    assert budget["at_zero_retries"]["duplicates_unkeyed"] == 138
    assert budget["at_zero_retries"]["duplicates_keyed"] == 0


def test_the_duplicates_grow_linearly_with_the_retry_budget(budget):
    assert budget["unkeyed_grows"] is True
    assert budget["duplicates_per_extra_retry"] == pytest.approx(151.0)
    counts = [r["duplicates_unkeyed"] for r in budget["rows"]]
    deltas = {b - a for a, b in zip(counts, counts[1:])}
    assert deltas == {151}


def test_the_keyed_column_is_flat_at_every_retry_budget(budget):
    assert budget["keyed_is_flat"] is True
    assert {r["duplicates_keyed"] for r in budget["rows"]} == {0}


def test_the_keyed_effect_count_does_not_move_either(budget):
    assert len({r["effects_keyed"] for r in budget["rows"]}) == 1


def test_the_default_budget_row_matches_the_two_by_two(budget, door):
    assert budget["at_the_default"]["duplicates_unkeyed"] == \
        door["duplicates_from_the_kill"]


def test_a_kill_is_rarely_free(position):
    assert position["violations"] == 318
    assert position["on_the_first_call"] == 120
    assert position["after_an_effect_had_landed"] == 198
    assert position["share_after_an_effect"] == pytest.approx(0.6226, abs=1e-4)
    assert position["a_kill_is_rarely_free"] is True


def test_the_violation_positions_add_up_to_the_violations(position):
    assert sum(position["by_position"].values()) == position["violations"]
    assert position["by_position"]["0"] == position["on_the_first_call"]


def test_the_mistake_lands_second_so_position_one_is_busy(position):
    assert position["by_position"]["1"] > 50
