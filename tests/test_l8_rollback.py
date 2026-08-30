"""What a restore repairs, what it throws away, and what it erases."""

from __future__ import annotations

import pytest

from arc_ops.levels.l8_incident_response.fleet import CHECKPOINT_EVERY, corpus
from arc_ops.levels.l8_incident_response.respond import respond
from arc_ops.levels.l8_incident_response.rollback import (
    ROLLBACK_MODES,
    checkpoint_before,
    repair,
    restore,
    sweep_rollback,
    the_faster_you_caught_it_the_less_you_can_say,
    the_repair_and_the_erasure,
)


def test_a_checkpoint_is_never_after_the_tick_it_is_asked_about():
    for tick in range(0, 200):
        point = checkpoint_before(tick)
        assert point <= tick < point + CHECKPOINT_EVERY
        assert point % CHECKPOINT_EVERY == 0


def test_an_unknown_rollback_mode_is_an_error_not_a_fallback():
    run = respond()
    with pytest.raises(KeyError):
        repair(run["outcomes"][0], corpus()[0], "restore_from_backup")


def test_no_rollback_repairs_nothing_and_erases_nothing():
    row = restore("none")
    assert row["repaired"] == 0
    assert row["records_destroyed"] == 0
    assert row["residual"] == row["harm"]


def test_an_undetected_incident_is_never_restored():
    run = respond(confirm=12)
    incidents = corpus()
    rows = [repair(o, incidents[o["index"]], "state_and_log")
            for o in run["outcomes"] if not o["detected"]]
    assert rows
    for row in rows:
        assert row["rollback_point"] is None
        assert row["repaired"] == 0
        assert row["records_destroyed"] == 0


def test_an_irreversible_incident_is_never_repaired():
    run = respond()
    incidents = corpus()
    rows = [repair(o, incidents[o["index"]], "state")
            for o in run["outcomes"]
            if o["detected"] and incidents[o["index"]].irreversible]
    assert rows
    assert all(row["repaired"] == 0 for row in rows)


def test_the_two_stores_repair_exactly_the_same_damage():
    """Reverting a log does not put anything back."""
    sweep = sweep_rollback()
    assert sweep["state_and_log_matches_state_on_damage"] is True
    assert sweep["residual_state"] == sweep["residual_state_and_log"]


def test_and_only_one_of_them_can_still_describe_the_incident():
    sweep = sweep_rollback()
    assert sweep["explained_state"] > sweep["explained_state_and_log"]
    assert sweep["evidence_cost_of_the_same_repair"] > 0
    assert sweep["records_destroyed"] > 0


def test_restoring_repairs_a_real_share_of_the_damage():
    row = restore("state")
    assert 0.3 < row["repaired_share"] < 0.9
    assert row["residual"] < row["harm"]


def test_a_restore_that_reaches_past_the_onset_throws_away_good_work():
    run = respond()
    incidents = corpus()
    rows = [repair(o, incidents[o["index"]], "state")
            for o in run["outcomes"] if o["detected"]]
    reaching = [r for r in rows if r["reached_before_onset"]]
    assert reaching
    # Zero only in the exact case where the checkpoint lands ON the onset.
    assert sum(1 for r in reaching if r["good_effects_reverted"] > 0) > 0
    assert all(r["collateral"] >= 0 for r in reaching)
    assert all(r["good_effects_reverted"] == 0
               for r in rows if not r["reached_before_onset"])


def test_a_full_restore_is_never_explicable_and_the_cell_is_counted():
    """The records that describe an incident live inside the window it reverts."""
    cells = the_repair_and_the_erasure()
    assert cells["impossible_cell_count"] == 0
    assert cells["a_full_restore_is_never_explicable"] is True
    assert cells["cells"]["full_and_explained"] == 0
    assert cells["cells"]["partial_and_dark"] == 0


def test_the_four_cells_add_up_to_the_detected_incidents():
    cells = the_repair_and_the_erasure()
    assert sum(cells["cells"][k] for k in sorted(cells["cells"])) == cells["detected"]


def test_a_separate_log_explains_every_detected_incident():
    cells = the_repair_and_the_erasure()
    assert cells["explained_with_a_separate_log"] == cells["detected"]


def test_some_full_restores_undid_nothing_at_all():
    """Irreversible work: the rollback deleted the record and repaired zero."""
    cells = the_repair_and_the_erasure()
    assert cells["irreversible_full_restores"] > 0
    assert cells["irreversible_repaired"] == 0


def test_the_incidents_caught_fastest_are_the_ones_that_go_dark():
    split = the_faster_you_caught_it_the_less_you_can_say()
    assert split["mean_detect_fast"] < split["mean_detect_slow"]
    assert split["fast_explained"] == 0
    assert split["slow_explained"] == split["slow"]
    assert split["caught_sooner_explains_less"] is True


def test_the_fast_group_is_the_one_that_pays_the_collateral():
    split = the_faster_you_caught_it_the_less_you_can_say()
    assert split["fast_collateral"] > 0
    assert split["slow_collateral"] == 0


def test_every_declared_mode_is_swept():
    sweep = sweep_rollback()
    assert [row["mode"] for row in sweep["rows"]] == list(ROLLBACK_MODES)


def test_the_sweep_is_reproducible():
    assert sweep_rollback() == sweep_rollback()
