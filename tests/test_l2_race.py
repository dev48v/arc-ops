"""One budget, N workers: the L0 claim race denominated in money."""

from __future__ import annotations

import pytest

from arc_ops.levels.l2_cost_caps.race import (
    METERS,
    AtomicCostMeter,
    NaiveCostMeter,
    ShardedCostMeter,
    compare_meters,
    race_budget,
    sharding_cliff,
    sweep_workers,
)


def test_the_three_meters_are_the_three_designs_people_actually_write():
    assert METERS == ("check_then_act", "atomic", "sharded")
    with pytest.raises(KeyError):
        race_budget("redis")


def test_single_threaded_every_meter_is_correct():
    """The easy case, which is why the bug survives code review."""
    for name in METERS:
        r = race_budget(name, cap=1000, workers=1, cost_each=200)
        assert r.committed == 200
        assert r.overspend == 0


def test_check_then_act_lets_eight_workers_through_a_five_call_budget():
    r = race_budget("check_then_act", cap=1000, workers=8, cost_each=200)
    assert r.admitted == 8
    assert r.refused == 0
    assert r.committed == 1600
    assert r.overspend == 600


def test_the_naive_counter_is_also_wrong_about_what_it_spent():
    """The silent half: the overspend is invisible on the meter that caused it."""
    r = race_budget("check_then_act", cap=1000, workers=8, cost_each=200)
    assert r.counter == 200
    assert r.report_error == 1400
    assert r.exact is False


def test_an_atomic_reservation_spends_the_budget_exactly():
    r = race_budget("atomic", cap=1000, workers=8, cost_each=200)
    assert r.admitted == 5
    assert r.refused == 3
    assert r.committed == 1000
    assert r.counter == 1000
    assert r.overspend == 0
    assert r.report_error == 0
    assert r.exact is True


def test_sharding_the_budget_makes_it_unable_to_fund_a_single_call():
    r = race_budget("sharded", cap=1000, workers=8, cost_each=200)
    assert r.admitted == 0
    assert r.committed == 0
    assert r.overspend == 0
    assert r.underspend == 1000


def test_the_race_is_deterministic_rather_than_flaky():
    """The barrier forces every read before any write, ten runs out of ten."""
    for _ in range(10):
        assert race_budget("check_then_act", cap=1000, workers=8, cost_each=200).committed == 1600
        assert race_budget("atomic", cap=1000, workers=8, cost_each=200).committed == 1000


def test_no_worker_errors_in_any_meter():
    for name in METERS:
        assert race_budget(name, cap=1000, workers=8, cost_each=200).errors == 0


def test_the_atomic_meter_has_no_interleaving_seam_to_hold_open():
    assert hasattr(NaiveCostMeter(100), "interleave_hook")
    assert not hasattr(AtomicCostMeter(100), "interleave_hook")
    assert not hasattr(ShardedCostMeter(100), "interleave_hook")


def test_without_the_forced_interleaving_the_bug_is_merely_likely():
    """Which is exactly why it survives testing. The number is not asserted here."""
    r = race_budget("check_then_act", cap=1000, workers=8, cost_each=200,
                    force_interleave=False)
    assert r.committed >= 1000
    assert r.errors == 0


def test_the_naive_overspend_grows_linearly_with_the_worker_count():
    rows = {r["workers"]: r for r in sweep_workers()}
    assert rows[6]["naive_overspend"] == 200
    assert rows[8]["naive_overspend"] == 600
    assert rows[12]["naive_overspend"] == 1400
    assert rows[16]["naive_overspend"] == 2200
    for n in (6, 8, 12, 16):
        assert rows[n]["naive_overspend"] == (n * 200) - 1000


def test_the_atomic_meter_spends_exactly_what_is_asked_of_it_up_to_the_cap():
    """min(demand, budget) at every worker count. Never a cent more."""
    for row in sweep_workers():
        assert row["atomic_committed"] == min(row["workers"] * 200, 1000)
        assert row["atomic_overspend"] == 0


def test_the_sharding_cliff_is_where_the_share_drops_below_one_call():
    c = sharding_cliff()
    assert c["cliff_at_workers"] == c["predicted_cliff"] == 6
    assert c["worker_counts_with_a_dead_budget"] == [6, 8, 12, 16]


def test_below_the_cliff_sharding_is_indistinguishable_from_atomic():
    rows = {r["workers"]: r for r in sweep_workers()}
    for n in (2, 3, 4, 5):
        assert rows[n]["sharded_committed"] == rows[n]["atomic_committed"]


def test_the_two_failures_move_in_opposite_directions():
    rows = sweep_workers()
    over = [r["naive_overspend"] for r in rows]
    under = [r["sharded_underspend"] for r in rows]
    assert over == sorted(over)
    assert under == sorted(under)
    assert over[-1] > 0 and under[-1] > 0


def test_compare_meters_runs_the_identical_race_three_times():
    results = compare_meters()
    assert set(results) == set(METERS)
    assert {r.cap for r in results.values()} == {1000}
    assert {r.workers for r in results.values()} == {8}


def test_a_meter_never_reports_spending_more_than_it_committed():
    for name in METERS:
        r = race_budget(name, cap=1000, workers=8, cost_each=200)
        assert r.counter <= r.committed


def test_only_the_atomic_meter_is_exact():
    results = compare_meters()
    assert [name for name, r in results.items() if r.exact] == ["atomic"]
