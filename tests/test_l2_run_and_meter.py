"""The run model and the four places a cap can be checked."""

from __future__ import annotations

import pytest

from arc_ops.levels.l2_cost_caps.meter import (
    CHECK_POINTS,
    best_possible_overrun,
    compare_check_points,
    execute,
    granularity_agreement,
    sweep_caps,
    unbounded,
)
from arc_ops.levels.l2_cost_caps.run import (
    REFERENCE_RUN,
    Call,
    Run,
    Step,
    fleet_stats,
    make_fleet,
    make_run,
)


# --------------------------------------------------------------- the run model
def test_a_call_prices_as_chunks_times_cents():
    assert Call("c", "llm", 8, 3, True).cost == 24
    assert Call("c", "tool", 1, 400, False).cost == 400


def test_an_interruptible_call_is_many_billing_units_and_an_atomic_one_is_exactly_one():
    assert Call("c", "llm", 8, 3, True).units == (3,) * 8
    assert Call("c", "tool", 1, 400, False).units == (400,)


def test_an_uninterruptible_call_cannot_be_billed_in_pieces():
    """If it can be billed in pieces it can be stopped in pieces."""
    with pytest.raises(ValueError):
        Call("c", "tool", 4, 100, False)


def test_a_call_refuses_nonsense_prices():
    with pytest.raises(ValueError):
        Call("c", "llm", 0, 3, True)
    with pytest.raises(ValueError):
        Call("c", "llm", 3, -1, True)


def test_the_reference_run_is_the_shape_the_level_is_about():
    run = REFERENCE_RUN
    assert len(run.steps) == 6
    assert run.n_calls == 8
    assert run.cost == 741
    assert len(run.units) == 72
    assert run.largest_unit == 400


def test_more_than_half_the_reference_bill_cannot_be_interrupted():
    assert REFERENCE_RUN.atomic_cost == 427
    assert REFERENCE_RUN.atomic_cost / REFERENCE_RUN.cost > 0.5


def test_the_prefix_is_the_timeline_a_cap_watches():
    prefix = REFERENCE_RUN.prefix
    assert prefix[0] == 3
    assert prefix[-1] == REFERENCE_RUN.cost
    assert list(prefix) == sorted(prefix)
    # the single 400 cent jump is visible as one step in the cumulative sum
    jumps = [b - a for a, b in zip(prefix, prefix[1:])]
    assert max(jumps) == 400


def test_cost_through_step_is_what_a_resume_does_not_have_to_pay_again():
    assert REFERENCE_RUN.cost_through_step(0) == 0
    assert REFERENCE_RUN.cost_through_step(3) == 121
    assert REFERENCE_RUN.cost_through_step(6) == REFERENCE_RUN.cost


def test_the_fleet_is_reproducible_and_heavy_tailed():
    a, b = make_fleet(30), make_fleet(30)
    assert [r.cost for r in a] == [r.cost for r in b]
    stats = fleet_stats(make_fleet())
    assert stats["runs"] == 200
    assert stats["total_cents"] == 205541
    assert stats["max_cents"] > 2 * stats["median_cents"]


def test_the_fleet_seed_actually_matters():
    assert [r.cost for r in make_fleet(10)] != [r.cost for r in make_fleet(10, seed=1)]


def test_every_generated_run_is_well_formed():
    for run in make_fleet(60):
        assert run.cost == sum(run.units)
        assert run.cost > 0
        assert len(run.steps) >= 3
        assert run.largest_unit <= run.cost


def test_a_generated_run_is_a_pure_function_of_its_index():
    assert make_run(7).as_dict() == make_run(7).as_dict()


# ------------------------------------------------------------------- the meter
def test_the_check_point_has_no_default_that_can_be_guessed_wrong():
    with pytest.raises(KeyError):
        execute(REFERENCE_RUN, cap=100, check_at="whenever")


def test_a_cap_of_none_is_the_unbounded_control_and_bills_everything():
    r = unbounded()
    assert r.spend == 741
    assert r.completed is True
    assert r.enforced is False
    assert r.overrun == 0  # there is no ceiling to be over


def test_run_end_enforcement_is_a_dashboard_and_stops_nothing():
    r = execute(REFERENCE_RUN, cap=250, check_at="run_end")
    assert r.completed is True
    assert r.spend == 741
    assert r.overrun == 491
    assert r.enforced is False


@pytest.mark.parametrize(
    "check_at,spend,overrun",
    [("run_end", 741, 641), ("step", 121, 21), ("call", 109, 9), ("chunk", 101, 1)],
)
def test_the_four_check_points_bill_four_different_amounts_at_ceiling_100(
    check_at, spend, overrun
):
    r = execute(REFERENCE_RUN, cap=100, check_at=check_at)
    assert (r.spend, r.overrun) == (spend, overrun)


def test_even_the_finest_cap_overruns_by_up_to_one_billing_unit():
    r = execute(REFERENCE_RUN, cap=100, check_at="chunk")
    assert r.overrun == 1
    assert r.overrun <= REFERENCE_RUN.largest_unit


def test_at_ceiling_250_per_chunk_buys_exactly_nothing_over_per_call():
    """The crossing lands inside the 400 cent call, which cannot be split."""
    reports = compare_check_points(cap=250)
    assert reports["chunk"].spend == reports["call"].spend == 521
    assert reports["chunk"].overrun == reports["call"].overrun == 271
    assert reports["step"].overrun == 331
    assert reports["run_end"].overrun == 491


def test_a_ceiling_of_122_produces_a_bill_of_521_however_finely_it_is_checked():
    for point in ("call", "chunk"):
        r = execute(REFERENCE_RUN, cap=122, check_at=point)
        assert r.spend == 521
        assert r.bill_multiple > 4.2


def test_finer_checking_is_never_worse_than_coarser_checking():
    for cap in range(1, REFERENCE_RUN.cost + 1, 7):
        spends = [execute(REFERENCE_RUN, cap=cap, check_at=p).spend for p in CHECK_POINTS]
        assert spends == sorted(spends, reverse=True), cap


def test_a_ceiling_at_or_above_the_price_of_the_run_completes_it_everywhere():
    for point in CHECK_POINTS:
        r = execute(REFERENCE_RUN, cap=741, check_at=point)
        assert r.completed is True
        assert r.spend == 741
        assert r.overrun == 0


def test_wasted_spend_is_everything_a_killed_run_billed():
    r = execute(REFERENCE_RUN, cap=250, check_at="call")
    assert r.completed is False
    assert r.wasted == r.spend == 521


def test_a_completed_run_wastes_nothing():
    assert execute(REFERENCE_RUN, cap=1000, check_at="call").wasted == 0


def test_the_crossing_tick_is_recorded_even_when_nothing_enforces():
    r = execute(REFERENCE_RUN, cap=250, check_at="run_end")
    assert r.crossed_at_unit == 30  # the 400 cent unit, zero-based
    assert r.crossed_at_step == 3


# ------------------------------------------------------------------ the sweeps
def test_the_sweep_covers_every_possible_ceiling():
    sweeps = sweep_caps()
    for point in CHECK_POINTS:
        assert len(sweeps[point].caps) == REFERENCE_RUN.cost


def test_mean_overrun_falls_monotonically_as_the_check_moves_closer_to_the_money():
    means = [sweep_caps()[p].mean_overrun for p in CHECK_POINTS]
    assert means == sorted(means, reverse=True)


def test_the_finest_cap_has_the_same_worst_case_as_the_cheap_one():
    """THE finding: the money is in the calls neither of them can split."""
    sweeps = sweep_caps()
    assert sweeps["chunk"].max_overrun == sweeps["call"].max_overrun == 399
    assert sweeps["step"].max_overrun == 459


def test_per_chunk_checking_is_identical_to_per_call_at_most_ceilings():
    g = granularity_agreement()
    assert g["caps"] == 741
    assert g["chunk_equals_call"] == 445
    assert g["chunk_equals_call_pct"] > 60.0
    assert g["cents_saved_by_chunking"] == 15787


def test_the_worst_bill_multiple_is_bounded_by_the_largest_indivisible_unit():
    sweeps = sweep_caps()
    assert sweeps["chunk"].worst_bill_multiple == pytest.approx(521 / 122, abs=1e-3)
    assert sweeps["chunk"].worst_cap == 122
    assert best_possible_overrun() == 400


def test_no_check_point_can_beat_cap_plus_the_largest_unit():
    for cap in range(1, REFERENCE_RUN.cost + 1, 13):
        r = execute(REFERENCE_RUN, cap=cap, check_at="chunk")
        assert r.overrun <= REFERENCE_RUN.largest_unit


def test_the_control_is_the_worst_row_at_every_ceiling_it_is_measured_at():
    sweeps = sweep_caps()
    for i in range(0, len(sweeps["run_end"].caps), 11):
        assert sweeps["run_end"].overruns[i] >= sweeps["step"].overruns[i]


def test_a_run_with_one_atomic_call_cannot_be_capped_at_all():
    """A single indivisible call is either paid for in full or not started."""
    run = Run("one_shot", (Step("s", (Call("big", "tool", 1, 5000, False),)),))
    for point in CHECK_POINTS:
        r = execute(run, cap=1, check_at=point)
        assert r.spend in (0, 5000)
    assert execute(run, cap=1, check_at="chunk").spend == 5000
