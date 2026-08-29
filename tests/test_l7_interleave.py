"""The world, the version check, and the two different ways of being wrong."""

from __future__ import annotations

from arc_ops.levels.l7_queues.interleave import World, audit, damage
from arc_ops.levels.l7_queues.work import RESOURCES, corpus, serial_truth


def _write(world, task_id, resource, delta, read, version, *, suppress=False,
           tick=0, worker=0, delivery=1):
    return world.write(tick=tick, task_id=task_id, resource=resource, worker=worker,
                       delivery=delivery, read_value=read, read_version=version,
                       delta=delta, suppress=suppress)


def test_a_fresh_world_starts_at_zero_everywhere():
    world = World()
    assert set(world.values) == set(RESOURCES)
    assert sum(world.values.values()) == 0
    assert sum(world.versions.values()) == 0


def test_reading_returns_the_value_and_the_version_together():
    world = World()
    assert world.read("ledger:main") == (0, 0)


def test_a_write_lands_and_bumps_the_version():
    world = World()
    value, version = world.read("ledger:main")
    _write(world, "t000", "ledger:main", 5, value, version)
    assert world.values["ledger:main"] == 5
    assert world.versions["ledger:main"] == 1
    assert world.applies["t000"] == 1


def test_two_sequential_writes_both_land_and_neither_clobbers():
    world = World()
    for task in ("t000", "t001"):
        value, version = world.read("ledger:main")
        record = _write(world, task, "ledger:main", 5, value, version)
        assert record.clobbered == 0
    assert world.values["ledger:main"] == 10


def test_an_interleaved_write_clobbers_exactly_one():
    world = World()
    a_value, a_version = world.read("ledger:main")
    b_value, b_version = world.read("ledger:main")
    _write(world, "t000", "ledger:main", 5, a_value, a_version)
    record = _write(world, "t001", "ledger:main", 7, b_value, b_version)
    assert record.clobbered == 1
    assert world.values["ledger:main"] == 7


def test_the_clobber_count_is_the_number_of_writes_destroyed():
    world = World()
    stale_value, stale_version = world.read("ledger:main")
    for task in ("t000", "t001", "t002"):
        value, version = world.read("ledger:main")
        _write(world, task, "ledger:main", 1, value, version)
    record = _write(world, "t003", "ledger:main", 1, stale_value, stale_version)
    assert record.clobbered == 3


def test_a_suppressed_write_does_not_land_and_clobbers_nothing():
    world = World()
    value, version = world.read("ledger:main")
    _write(world, "t000", "ledger:main", 5, value, version)
    stale = _write(world, "t000", "ledger:main", 5, value, version, suppress=True)
    assert stale.clobbered == 0
    assert world.values["ledger:main"] == 5
    assert world.suppressed == 1
    assert world.applies["t000"] == 1


def test_a_suppressed_write_is_still_recorded():
    world = World()
    _write(world, "t000", "ledger:main", 5, 0, 0, suppress=True)
    assert len(world.writes) == 1


def test_a_perfect_run_audits_as_correct():
    world = World()
    for task in corpus():
        value, version = world.read(task.resource)
        _write(world, task.task_id, task.resource, task.delta, value, version)
    row = audit(world)
    assert row["correct"] is True
    assert row["state_error"] == 0
    assert row["lost_updates"] == 0
    assert row["applied_exactly_once"] == len(corpus())
    assert row["never_applied"] == 0
    assert row["duplicate_applies"] == 0


def test_the_audit_scores_against_the_serial_truth_and_not_a_log():
    world = World()
    for task in corpus():
        value, version = world.read(task.resource)
        _write(world, task.task_id, task.resource, task.delta, value, version)
    assert world.values == serial_truth()


def test_a_missing_task_shows_up_as_never_applied():
    world = World()
    for task in corpus()[1:]:
        value, version = world.read(task.resource)
        _write(world, task.task_id, task.resource, task.delta, value, version)
    row = audit(world)
    assert row["never_applied"] == 1
    assert row["never_applied_ids"] == ["t000"]
    assert row["correct"] is False


def test_a_duplicated_task_shows_up_as_a_duplicate_apply():
    world = World()
    for task in corpus():
        value, version = world.read(task.resource)
        _write(world, task.task_id, task.resource, task.delta, value, version)
    value, version = world.read("ledger:main")
    _write(world, "t000", "ledger:main", corpus()[0].delta, value, version)
    row = audit(world)
    assert row["duplicate_applies"] == 1
    assert row["applied_more_than_once"] == 1


def test_the_audit_reports_which_resources_are_wrong():
    world = World()
    row = audit(world)
    assert row["resources_corrupted"] == len([r for r in RESOURCES
                                              if serial_truth()[r] != 0])
    assert row["corrupted_resources"] == sorted(row["corrupted_resources"])


def test_a_dead_letter_that_ran_is_reported_as_such():
    world = World()
    for task in corpus():
        value, version = world.read(task.resource)
        _write(world, task.task_id, task.resource, task.delta, value, version)
    row = audit(world, ["t000", "t001"])
    assert row["dead_lettered"] == 2
    assert row["dead_lettered_but_applied"] == 2
    assert row["dead_lettered_and_really_lost"] == 0
    assert row["the_dead_letter_queue_overstates_loss"] is True


def test_damage_adds_the_writes_destroyed_to_the_work_never_done():
    row = {"lost_updates": 12, "never_applied": 5}
    assert damage(row) == 17


def test_the_irreversible_rate_is_reported_separately():
    world = World()
    row = audit(world)
    assert row["irreversible"] == 63
    assert row["irreversible_wrong"] == 63
    assert row["irreversible_wrong_rate"] == 1.0


def test_the_expected_and_observed_totals_are_both_reported():
    world = World()
    row = audit(world)
    assert row["expected_total"] == 4999
    assert row["observed_total"] == 0
