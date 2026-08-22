"""The retry storm: amplification, metastability, and what the budget changes."""

from __future__ import annotations

import pytest

from arc_ops.levels.l1_retry_budgets.backoff import BACKOFFS
from arc_ops.levels.l1_retry_budgets.storm import (
    CapacityPlan,
    RetryConfig,
    compare_configs,
    default_configs,
    simulate,
    sweep_max_retries,
)

PLAN = CapacityPlan()


# ------------------------------------------------------------- the plan itself
def test_the_capacity_plan_dips_only_inside_its_window():
    assert PLAN.at(0) == PLAN.at(9) == PLAN.at(20) == PLAN.at(59) == 120
    assert PLAN.at(10) == PLAN.at(19) == 40
    assert PLAN.duration == 10


def test_a_healthy_dependency_generates_no_retries_at_all():
    """Sanity floor: with no dip, nothing amplifies and nothing is lost."""
    flat = CapacityPlan(normal=120, degraded=120, start=0, end=0)
    r = simulate(default_configs()["no_budget"], plan=flat)
    assert r.attempts == r.intents
    assert r.amplification == 1.0
    assert r.total_failures == 0
    assert r.lost == 0


def test_the_dip_alone_can_only_fail_a_fixed_number_of_requests():
    r = simulate(default_configs()["no_budget"])
    assert r.unavoidable_failures == (100 - 40) * 10 == 600


# ------------------------------------------------------ the control amplifies
def test_the_unbudgeted_control_amplifies_the_offered_load():
    r = compare_configs()["no_budget"]
    assert r.amplification == pytest.approx(1.757167, abs=1e-5)
    assert r.peak_offered == 289
    assert r.peak_amplification == pytest.approx(2.89, abs=1e-6)
    assert r.peak_offered > PLAN.normal, "the peak never even exceeded capacity"


def test_the_control_turns_a_ten_tick_dip_into_a_thirty_nine_tick_outage():
    """THE metastable measurement: the outage outlives its own cause."""
    r = compare_configs()["no_budget"]
    assert r.recovery_lag == 29
    assert r.failing_ticks_after_cause_cleared == 29
    assert r.recovery_lag > PLAN.duration


def test_the_control_multiplies_the_damage_by_more_than_seven():
    r = compare_configs()["no_budget"]
    assert r.total_failures == 4543
    assert r.damage_multiple == pytest.approx(7.5717, abs=1e-3)
    assert r.failures_after_cause_cleared == 2989


def test_most_of_the_damage_lands_on_traffic_that_missed_the_incident():
    """Collateral: requests that first arrived when the dependency was healthy."""
    r = compare_configs()["no_budget"]
    assert r.collateral_retried == 2443
    assert r.collateral_rate > 0.6
    assert r.failures_after_cause_cleared > r.unavoidable_failures


# ------------------------------------------------------------ the budget holds
def test_the_budget_keeps_the_offered_load_near_its_ceiling():
    r = compare_configs()["budget"]
    assert r.ceiling == pytest.approx(110.0)
    assert r.amplification == pytest.approx(1.022667, abs=1e-5)
    assert r.peak_offered == 137
    assert r.peak_offered < compare_configs()["no_budget"].peak_offered


def test_the_budget_recovers_the_instant_the_cause_clears():
    r = compare_configs()["budget"]
    assert r.recovery_lag == 0
    assert r.failures_after_cause_cleared == 0
    assert r.collateral_retried == 0


def test_the_budget_confines_the_damage_to_roughly_what_the_dip_could_do():
    r = compare_configs()["budget"]
    assert r.total_failures == 730
    assert r.damage_multiple < 1.25
    assert r.total_failures > r.unavoidable_failures, "it cannot be below the floor"


def test_the_budget_denies_retries_and_that_is_how_it_works():
    r = compare_configs()["budget"]
    assert r.retries_denied > 0
    assert compare_configs()["no_budget"].retries_denied == 0


# ------------------------------------------ the honest half, measured not hidden
def test_the_budget_permanently_drops_requests_that_the_control_rescues():
    """The trade is real and it points the other way. Do not hide it."""
    control = compare_configs()["no_budget"]
    budget = compare_configs()["budget"]
    assert control.lost == 0
    assert budget.lost == 594
    assert budget.lost <= budget.unavoidable_failures
    assert control.total_failures > 6 * budget.total_failures


def test_stacking_a_breaker_on_top_of_the_budget_made_this_workload_worse():
    budget = compare_configs()["budget"]
    both = compare_configs()["budget_and_breaker"]
    assert both.lost > budget.lost
    assert both.total_failures > budget.total_failures
    assert both.recovery_lag is not None and both.recovery_lag > 0


def test_the_breaker_suppresses_first_attempts_so_amplification_falls_below_one():
    both = compare_configs()["budget_and_breaker"]
    assert both.amplification < 1.0
    assert both.shed > 0


# ------------------------------------------------- the per-call limit sweep
def test_without_a_budget_the_per_call_limit_saturates_and_stops_helping():
    rows = {r.config: r for r in sweep_max_retries()}
    for k in (3, 5, 8):
        assert rows["max_retries=%d" % k].recovery_lag == 29
        assert rows["max_retries=%d" % k].amplification == pytest.approx(1.757167, abs=1e-5)


def test_turning_the_per_call_limit_down_only_helps_by_losing_requests():
    rows = {r.config: r for r in sweep_max_retries()}
    assert rows["max_retries=0"].lost == 600 and rows["max_retries=0"].recovery_lag == 0
    assert rows["max_retries=1"].lost == 425 and rows["max_retries=1"].recovery_lag == 8
    assert rows["max_retries=2"].lost == 105 and rows["max_retries=2"].recovery_lag == 24
    assert rows["max_retries=3"].lost == 0 and rows["max_retries=3"].recovery_lag == 29


def test_with_a_budget_the_per_call_limit_stops_mattering_entirely():
    rows = sweep_max_retries(budget_ratio=0.1)
    lags = {r.recovery_lag for r in rows}
    assert lags == {0}
    amps = {round(r.amplification, 2) for r in rows if "=0" not in r.config}
    assert len(amps) == 1


# --------------------------------------------------------------- determinism
def test_the_simulation_is_deterministic():
    a = simulate(default_configs()["no_budget"]).as_dict()
    b = simulate(default_configs()["no_budget"]).as_dict()
    assert a == b


def test_a_different_seed_moves_only_the_jitter():
    a = simulate(default_configs()["no_budget"], seed=1)
    b = simulate(default_configs()["no_budget"], seed=2)
    assert a.intents == b.intents
    assert a.rows[0].offered == b.rows[0].offered
    assert a.peak_offered != b.peak_offered or a.total_failures != b.total_failures


def test_no_jitter_changes_the_shape_of_the_storm():
    """Same budget, same limit, only the schedule differs."""
    jittered = compare_configs()["no_budget"]
    lockstep = compare_configs()["no_budget_no_jitter"]
    assert lockstep.peak_offered != jittered.peak_offered
    assert lockstep.total_failures == 2840
    assert lockstep.collateral_retried == 1720


def test_every_tick_row_balances():
    r = simulate(default_configs()["no_budget"])
    for row in r.rows:
        assert row.offered == row.new + row.retries
        assert row.served + row.failed + row.shed == row.offered
        assert row.served <= row.capacity


def test_attempts_are_bounded_by_the_per_call_limit():
    cfg = RetryConfig(name="t", max_retries=2, backoff=BACKOFFS["exponential_full_jitter"])
    r = simulate(cfg)
    assert r.attempts <= r.intents * (1 + cfg.max_retries)


def test_the_ceiling_reported_matches_the_configuration():
    assert default_configs()["no_budget"].ceiling(100.0) == 400.0
    assert default_configs()["budget"].ceiling(100.0) == pytest.approx(110.0)


def test_the_report_serialises_every_headline_number():
    d = compare_configs()["no_budget"].as_dict()
    for key in (
        "amplification",
        "peak_offered",
        "total_failures",
        "damage_multiple",
        "collateral_retried",
        "recovery_lag",
        "ceiling",
        "lost",
    ):
        assert key in d
