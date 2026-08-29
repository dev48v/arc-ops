"""Percentiles, per-tenant completion times, and what fair share does to them."""

from __future__ import annotations

from arc_ops.levels.l7_queues.execute import control_run, reference_run
from arc_ops.levels.l7_queues.latency import (
    blocked_tasks,
    fairness,
    latencies,
    latency_profile,
    percentiles,
)


def test_percentiles_of_nothing_are_zero_rather_than_an_error():
    assert percentiles([])["n"] == 0


def test_percentiles_are_exact_order_statistics_with_no_interpolation():
    values = list(range(1, 101))
    p = percentiles(values)
    assert p["p50"] == values[int(0.50 * 99)]
    assert p["p90"] == values[int(0.90 * 99)]
    assert p["p99"] == values[int(0.99 * 99)]
    assert p["max"] == 100


def test_percentiles_do_not_care_about_input_order():
    assert percentiles([3, 1, 2]) == percentiles([1, 2, 3])


def test_the_mean_is_the_mean():
    assert percentiles([1, 2, 3, 4])["mean"] == 2.5


def test_latencies_are_the_tick_the_write_first_landed():
    row = reference_run()
    landed = latencies(row)
    assert len(landed) == 240
    assert min(landed.values()) > 0


def test_the_control_lands_fewer_tasks_than_it_has():
    landed = latencies(control_run())
    assert len(landed) == 240 - 17


def test_the_profile_splits_irreversible_from_reversible():
    profile = latency_profile(reference_run())
    assert profile["irreversible"]["n"] + profile["reversible"]["n"] == 240
    assert profile["irreversible"]["n"] == 63


def test_the_profile_reports_one_row_per_tenant():
    profile = latency_profile(reference_run())
    assert sorted(profile["tenants"]) == ["acme", "borealis", "corvus", "delta"]


def test_the_profile_carries_the_makespan_and_the_utilisation():
    profile = latency_profile(reference_run())
    assert profile["makespan"] == 3048
    assert 0 < profile["utilisation"] <= 1


def test_fair_share_does_not_narrow_the_per_tenant_spread():
    """It widens it forty-fold, because equal rate on a burst is not equal wait."""
    f = fairness()
    assert f["fair_narrows_the_tenant_spread"] is False
    assert f["fifo_spread"] == 36
    assert f["fair_spread"] == 1440


def test_fair_share_makes_the_urgent_work_wait_longer():
    f = fairness()
    assert f["fair_helps_the_urgent_work"] is False
    assert f["fifo_irreversible_p99"] == 1169
    assert f["fair_irreversible_p99"] == 1908
    assert f["irreversible_p99_delta"] == 739


def test_the_largest_tenant_pays_and_the_smallest_gains():
    f = fairness()
    assert f["largest_tenant"] == "acme" and f["smallest_tenant"] == "delta"
    assert f["largest_tenant_pays"] > 0
    assert f["smallest_tenant_gains"] > 0


def test_the_urgent_work_is_spread_by_kind_and_not_by_tenant():
    f = fairness()
    counts = f["and_the_urgent_work_is_spread_by_kind_not_by_tenant"]
    assert sum(counts.values()) == 63
    assert len(set(counts.values())) > 1


def test_both_schedulers_do_the_same_amount_of_work():
    f = fairness()
    fifo, fair = f["rows"]
    assert fifo["applied_exactly_once"] == fair["applied_exactly_once"]


def test_blocked_tasks_itemises_what_never_landed():
    b = blocked_tasks(control_run())
    assert b["n"] == 17
    assert len(b["ids"]) == 17
    assert sum(b["tenants"].values()) == 17


def test_nothing_is_blocked_in_the_reference_run():
    assert blocked_tasks(reference_run())["n"] == 0
