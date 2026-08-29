"""The tick loop: what it produces, and that it produces it every time."""

from __future__ import annotations

import pytest

from arc_ops.levels.l7_queues.execute import (
    REFERENCE_LEASE,
    REFERENCE_MAX_REDELIVERIES,
    REFERENCE_WORKERS,
    control_run,
    reference_run,
    run,
)
from arc_ops.levels.l7_queues.work import corpus


def test_a_worker_pool_of_zero_is_refused():
    with pytest.raises(ValueError):
        run(lease_seconds=30, max_redeliveries=5, workers=0)


def test_an_unknown_conflict_rule_is_an_error_not_a_fallback():
    with pytest.raises(KeyError):
        run(lease_seconds=30, max_redeliveries=5, on_conflict="spin")


def test_the_run_is_deterministic():
    a = reference_run()
    b = reference_run()
    for key in ("makespan", "lost_updates", "duplicate_applies", "state_error",
                "redeliveries", "dead_letters", "applied_exactly_once"):
        assert a[key] == b[key]


def test_the_reference_run_is_the_row_the_page_quotes():
    row = reference_run()
    assert row["broker"]["deliveries"] == 483
    assert row["redeliveries"] == 243
    assert row["broker"]["expiries"] == 289
    assert row["dead_letters"] == 46
    assert row["duplicate_applies"] == 218
    assert row["applied_exactly_once"] == 194
    assert row["lost_updates"] == 377
    assert row["never_applied"] == 0
    assert row["makespan"] == 3048


def test_the_reference_run_loses_no_task_at_all():
    assert reference_run()["never_applied"] == 0


def test_every_dead_letter_in_the_reference_run_had_already_run():
    row = reference_run()
    assert row["dead_lettered_but_applied"] == row["dead_letters"] == 46
    assert row["dead_lettered_and_really_lost"] == 0


def test_the_dead_letter_queue_is_exactly_the_tasks_slower_than_the_lease():
    row = reference_run()
    slow = sorted(t.task_id for t in corpus() if t.service > REFERENCE_LEASE)
    assert row["broker"]["dead_lettered_ids"] == slow


def test_nine_tenths_of_the_reference_redeliveries_are_false():
    row = reference_run()
    assert row["false_redeliveries"] == 219
    assert row["true_redeliveries"] == 24
    assert row["false_redelivery_share"] > 0.9


def test_the_true_redeliveries_are_the_ones_that_rescue_a_dead_worker():
    row = reference_run()
    assert row["true_redeliveries"] <= row["deaths"]


def test_acknowledgements_arrive_after_the_lease_has_already_gone():
    """The worker has no way of finding that out before it writes."""
    assert reference_run()["completions_without_a_lease"] == 264


def test_the_in_flight_count_exceeds_the_worker_pool():
    row = reference_run()
    assert row["broker"]["max_inflight"] > REFERENCE_WORKERS


def test_the_control_has_no_lease_no_redelivery_and_no_dead_letter():
    row = control_run()
    assert row["redeliveries"] == 0
    assert row["dead_letters"] == 0
    assert row["duplicate_applies"] == 0
    assert row["broker"]["leasing"] is False


def test_the_control_is_the_only_one_of_the_two_that_loses_work():
    control, reference = control_run(), reference_run()
    assert control["never_applied"] == 17
    assert reference["never_applied"] == 0
    assert control["dead_letters"] < reference["dead_letters"]


def test_the_control_loses_exactly_the_tasks_whose_execution_died():
    control = control_run()
    assert control["never_applied"] == control["deaths"]


def test_one_worker_produces_no_lost_update_at_all():
    row = run(lease_seconds=REFERENCE_LEASE,
              max_redeliveries=REFERENCE_MAX_REDELIVERIES, workers=1)
    assert row["lost_updates"] == 0


def test_widening_the_pool_does_not_move_the_broker():
    a = run(lease_seconds=REFERENCE_LEASE,
            max_redeliveries=REFERENCE_MAX_REDELIVERIES, workers=1)
    b = run(lease_seconds=REFERENCE_LEASE,
            max_redeliveries=REFERENCE_MAX_REDELIVERIES, workers=24)
    for key in ("deliveries", "redeliveries", "expiries", "dead_letters"):
        assert a["broker"][key] == b["broker"][key]
    assert a["duplicate_applies"] == b["duplicate_applies"]
    assert a["applied_exactly_once"] == b["applied_exactly_once"]


def test_widening_the_pool_moves_the_thing_the_broker_cannot_see():
    a = run(lease_seconds=REFERENCE_LEASE,
            max_redeliveries=REFERENCE_MAX_REDELIVERIES, workers=1)
    b = run(lease_seconds=REFERENCE_LEASE,
            max_redeliveries=REFERENCE_MAX_REDELIVERIES, workers=24)
    assert a["lost_updates"] == 0 and b["lost_updates"] == 1710
    assert b["makespan"] < a["makespan"]


def test_no_two_workers_run_one_message_at_once_at_the_reference_width():
    assert reference_run()["double_execution_events"] == 0


def test_a_lease_longer_than_the_longest_task_duplicates_nothing():
    row = run(lease_seconds=108, max_redeliveries=REFERENCE_MAX_REDELIVERIES,
              workers=REFERENCE_WORKERS)
    assert row["duplicate_applies"] == 0
    assert row["applied_exactly_once"] == 240
    assert row["false_redeliveries"] == 0


def test_a_lease_at_the_observed_p99_still_duplicates():
    row = run(lease_seconds=96, max_redeliveries=REFERENCE_MAX_REDELIVERIES,
              workers=REFERENCE_WORKERS)
    assert row["duplicate_applies"] == 4
    assert row["applied_exactly_once"] == 238


def test_the_lock_removes_every_lost_update():
    row = run(lease_seconds=REFERENCE_LEASE,
              max_redeliveries=REFERENCE_MAX_REDELIVERIES, workers=REFERENCE_WORKERS,
              locking=True, on_conflict="block")
    assert row["lost_updates"] == 0


def test_the_lock_makes_the_world_further_from_the_truth():
    plain = reference_run()
    locked = run(lease_seconds=REFERENCE_LEASE,
                 max_redeliveries=REFERENCE_MAX_REDELIVERIES,
                 workers=REFERENCE_WORKERS, locking=True, on_conflict="block")
    assert locked["state_error"] > plain["state_error"]
    assert locked["makespan"] > plain["makespan"]
    assert locked["applied_exactly_once"] < plain["applied_exactly_once"]


def test_skipping_on_a_conflict_loses_tasks_outright():
    row = run(lease_seconds=REFERENCE_LEASE,
              max_redeliveries=REFERENCE_MAX_REDELIVERIES, workers=REFERENCE_WORKERS,
              locking=True, on_conflict="skip")
    assert row["never_applied"] == 60
    assert row["skips"] > 0
    assert row["lost_updates"] == 0


def test_no_run_ever_reaches_the_horizon():
    for lease in (0, 12, 30, 108, 480):
        assert run(lease_seconds=lease, max_redeliveries=5,
                   workers=REFERENCE_WORKERS)["horizon_hit"] is False


def test_the_run_reports_both_halves_and_keeps_them_apart():
    row = reference_run()
    assert set(row["broker"]) >= {"deliveries", "redeliveries", "dead_letters"}
    assert "lost_updates" in row and "lost_updates" not in row["broker"]


def test_utilisation_is_a_share_of_worker_ticks():
    row = reference_run()
    assert 0.0 < row["utilisation"] <= 1.0


def test_a_fair_scheduler_changes_the_order_but_not_the_corpus():
    fifo = reference_run()
    fair = run(lease_seconds=REFERENCE_LEASE,
               max_redeliveries=REFERENCE_MAX_REDELIVERIES,
               workers=REFERENCE_WORKERS, scheduler="fair")
    assert fair["applied_exactly_once"] == fifo["applied_exactly_once"]
    assert fair["first_apply"] != fifo["first_apply"]
