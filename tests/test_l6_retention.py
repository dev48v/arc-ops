"""The L0 door: a retry writes a second record, and nobody keys the log."""

from __future__ import annotations

import pytest

from arc_ops.levels.l0_idempotency.keys import intent_key
from arc_ops.levels.l6_audit_trails.retention import (
    RETRIES,
    WINDOW_SECONDS,
    effectful_steps,
    one_cell,
    sweep_retries,
    the_log_is_not_the_ledger,
    where_the_duplicate_lands,
)
from arc_ops.levels.l6_audit_trails.runs import all_steps


def test_only_the_steps_that_change_something_are_in_scope():
    steps = effectful_steps()
    assert len(steps) == 88
    for step in steps:
        assert step.irreversibility > 0
    assert len(steps) < len(all_steps())


def test_the_key_is_l0s_real_key_and_the_window_never_expires_here():
    assert WINDOW_SECONDS == 86400.0
    step = effectful_steps()[0]
    request = {"operation": step.chosen, "resource": step.target,
               "actor": step.actor, "payload": {"run": step.run_id,
                                                "step": step.index}}
    assert len(intent_key(request)) == 64
    assert intent_key(request) == intent_key(dict(request))


def test_with_no_retries_at_all_every_cell_is_already_clean():
    for keyed_journal in (False, True):
        for keyed_effects in (False, True):
            cell = one_cell(keyed_journal, keyed_effects, retries=0)
            assert cell["attempts"] == cell["records"] == cell["effects"] == 88
            assert cell["clean"] is True


def test_the_two_by_two_has_exactly_one_clean_cell():
    result = the_log_is_not_the_ledger()
    assert len(result["cells"]) == 4
    assert result["n_clean"] == 1
    assert result["clean_cell"] == {"journal_keyed": True, "effects_keyed": True}


def test_the_log_can_be_wrong_in_both_directions():
    result = the_log_is_not_the_ledger()
    assert result["cells_that_overstate"] == 1
    assert result["cells_that_understate"] == 1
    assert result["the_log_can_be_wrong_in_both_directions"] is True
    assert result["worst_concealment"] == 13
    assert result["worst_invention"] == -13


def test_a_keyed_log_over_an_unkeyed_effect_conceals_the_duplicate():
    """The dangerous cell, and the one a careful team produces."""
    cell = one_cell(keyed_journal=True, keyed_effects=False)
    assert cell["effects"] == 101
    assert cell["records"] == 88
    assert cell["discrepancy"] == -13
    assert cell["log_understates"] is True
    assert cell["clean"] is False


def test_a_keyed_effect_under_an_unkeyed_log_invents_one():
    cell = one_cell(keyed_journal=False, keyed_effects=True)
    assert cell["effects"] == 88
    assert cell["records"] == 101
    assert cell["discrepancy"] == 13
    assert cell["log_overstates"] is True


def test_the_completeness_metric_is_best_in_the_duplicating_cells():
    result = the_log_is_not_the_ledger()
    assert result["best_record_coverage"] == 1.0
    assert result["best_record_coverage_is_a_duplicating_cell"] is True
    keyed = [c for c in result["cells"] if c["journal_keyed"]]
    for cell in keyed:
        assert cell["record_coverage"] < 1.0


def test_the_chain_verifies_in_every_cell_including_the_wrong_ones():
    result = the_log_is_not_the_ledger()
    assert result["chain_verifies_in_every_cell"] is True


def test_the_duplicate_count_grows_with_the_retries_and_the_key_does_not():
    result = sweep_retries()
    assert [row["retries"] for row in result["rows"]] == list(RETRIES)
    assert result["keyed_records_are_flat"] is True
    assert result["keyed_effects_are_flat"] is True
    assert result["records_per_extra_retry"] == 13.0
    assert result["concealment_per_extra_retry"] == 13.0
    assert result["worst_concealment"] == 52


def test_the_unkeyed_record_count_is_exactly_the_attempt_count():
    for row in sweep_retries()["rows"]:
        assert row["records_unkeyed"] == row["attempts"]
        assert row["records_keyed"] == 88


def test_the_duplicates_land_on_irreversible_actions_too():
    result = where_the_duplicate_lands()
    assert result["effectful_steps"] == 88
    assert result["failed_steps"] == 13
    assert result["irreversible_duplicates"] == 6
    assert sum(result["by_irreversibility"].values()) == result["failed_steps"]
    assert result["distinct_actions_duplicated"] > 1


def test_a_cell_is_a_pure_function_of_its_two_switches():
    assert one_cell(True, True) == one_cell(True, True)
    assert one_cell(True, False) != one_cell(False, True)


@pytest.mark.parametrize("retries", [0, 1, 2, 3, 4])
def test_the_clean_cell_is_clean_at_every_retry_count(retries):
    cell = one_cell(True, True, retries)
    assert cell["clean"] is True
    assert cell["records"] == cell["effects"] == 88
