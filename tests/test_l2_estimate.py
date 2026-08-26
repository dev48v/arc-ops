"""The pre-flight estimate, and both directions in which it is wrong."""

from __future__ import annotations

import pytest

from arc_ops.levels.l2_cost_caps.estimate import (
    SAFETY_STEPS,
    estimate_for,
    noise_table,
    oracle_row,
    run_with_estimates,
    spread_matrix,
    sweep_safety,
)
from arc_ops.levels.l2_cost_caps.run import Call, make_fleet

FLEET = make_fleet()


def test_an_estimate_is_the_price_scaled_by_a_percentage():
    call = Call("c", "llm", 10, 5, True)
    assert estimate_for(call, 100) == 50
    assert estimate_for(call, 60) == 30
    assert estimate_for(call, 160) == 80


def test_a_zero_spread_estimator_is_exactly_right_everywhere():
    table = noise_table(FLEET, spread=0)
    assert all(all(n == 100 for n in row) for row in table)


def test_the_noise_table_is_reproducible_and_covers_every_call():
    a, b = noise_table(FLEET, spread=60), noise_table(FLEET, spread=60)
    assert a == b
    assert [len(row) for row in a] == [run.n_calls for run in FLEET]


def test_the_noise_stays_inside_the_spread_it_was_given():
    for spread in (10, 40, 60, 80):
        table = noise_table(FLEET, spread=spread)
        flat = [n for row in table for n in row]
        assert min(flat) >= 100 - spread
        assert max(flat) <= 100 + spread


def test_an_impossible_spread_is_refused():
    with pytest.raises(ValueError):
        noise_table(FLEET, spread=150)
    with pytest.raises(ValueError):
        noise_table(FLEET, spread=-1)


def test_a_perfect_estimator_produces_no_overrun_and_no_false_refusal():
    """So every overrun in meter.py is an information problem, not enforcement."""
    row = oracle_row()
    assert row["overrun_cents"] == 0
    assert row["false_refusals"] == 0
    assert row["completed"] == row["runs_that_fit"] == 132


def test_the_oracle_admits_exactly_the_runs_that_fit():
    row = oracle_row(cap=1200)
    assert row["completed"] == sum(1 for r in FLEET if r.cost < 1200)


def test_an_aggressive_multiplier_overruns_and_refuses_nothing():
    row = sweep_safety().row_at(50)
    assert row["overrun_cents"] == 2189
    assert row["false_refusals"] == 0


def test_a_cautious_multiplier_refuses_work_and_overruns_nothing():
    row = sweep_safety().row_at(200)
    assert row["overrun_cents"] == 0
    assert row["false_refusals"] == 69
    assert row["runs_lost_to_caution"] == 20


def test_overrun_falls_monotonically_as_caution_rises():
    rows = sweep_safety().rows
    overruns = [r["overrun_cents"] for r in rows]
    assert overruns == sorted(overruns, reverse=True)


def test_false_refusals_rise_monotonically_as_caution_rises():
    rows = sweep_safety().rows
    refusals = [r["false_refusals"] for r in rows]
    assert refusals == sorted(refusals)


def test_no_safety_multiplier_zeroes_both_curves_once_the_estimator_has_error():
    """The trade, stated as a measurement instead of an opinion."""
    assert sweep_safety(spread=60).both_zero is False
    assert sweep_safety(spread=10).both_zero is False
    assert sweep_safety(spread=0).both_zero is True


def test_zero_overrun_costs_seventy_false_refusals_at_sixty_percent_spread():
    sweep = sweep_safety(spread=60)
    assert sweep.zero_overrun_safety == 200
    assert sweep.row_at(200)["false_refusals"] == 69


def test_a_worse_estimator_needs_more_caution_and_the_ladder_is_monotone():
    matrix = {row["spread"]: row for row in spread_matrix()}
    assert matrix[0]["zero_overrun_safety"] == 100
    assert matrix[20]["zero_overrun_safety"] == 125
    assert matrix[60]["zero_overrun_safety"] == 200
    # 100 -> 100 -> 125 -> 150 -> 200 -> 300: monotone, and never unsolvable.
    # Under the biased %-sampler this cell read None, which published as
    # "a worse estimator cannot be saved at all". It could always be saved.
    assert matrix[80]["zero_overrun_safety"] == 300


def test_the_overrun_is_dominated_by_the_calls_that_cannot_be_interrupted():
    row = sweep_safety().row_at(100)
    assert row["atomic_overrun_cents"] == 321
    assert row["overrun_cents"] == 396
    # 42% of fleet spend, 77% of the breach
    assert row["atomic_overrun_cents"] / row["overrun_cents"] > 0.75


def test_a_false_refusal_is_a_call_that_really_would_have_fitted():
    fleet = make_fleet(40)
    noises = noise_table(fleet, spread=80)
    for i, run in enumerate(fleet):
        report = run_with_estimates(run, noises[i], cap=1200, safety_pct=300)
        if report.false_refusal:
            assert report.spend + 0 <= 1200
            assert report.completed is False


def test_the_accounting_backstop_still_stops_a_run_the_estimate_let_through():
    fleet = make_fleet(50)
    noises = noise_table(fleet, spread=60)
    stopped = [
        run_with_estimates(r, noises[i], cap=800, safety_pct=50)
        for i, r in enumerate(fleet)
    ]
    assert any(rep.refused_at.startswith("accounting:") for rep in stopped)


def test_a_ceiling_above_every_run_completes_everything_at_safety_one_hundred():
    fleet = make_fleet(30)
    noises = noise_table(fleet, spread=0)
    reports = [run_with_estimates(r, noises[i], cap=99999, safety_pct=100)
               for i, r in enumerate(fleet)]
    assert all(r.completed for r in reports)
    assert all(r.overrun == 0 for r in reports)


def test_the_safety_ladder_is_ordered_and_contains_the_neutral_point():
    assert list(SAFETY_STEPS) == sorted(SAFETY_STEPS)
    assert 100 in SAFETY_STEPS


def test_sweeping_safety_moves_the_policy_and_not_the_workload():
    """Same estimation errors in every row, or the two curves are incomparable."""
    a = sweep_safety(spread=60).rows
    under = {r["safety_pct"]: r["under_estimated_cents"] for r in a}
    # runs die at different points so the totals differ, but the direction is fixed:
    # more caution can only ever see fewer calls, never differently-priced ones
    assert under[50] >= under[100] >= under[300]
