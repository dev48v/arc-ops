"""A dashboard is not a cap: reporting granularity, aggregation lag, poll interval."""

from __future__ import annotations

import pytest

from arc_ops.levels.l2_cost_caps.observe import (
    PUBLISH_POINTS,
    Observer,
    dashboard_versus_cap,
    lag_is_not_a_time,
    poll_lag_matrix,
    poll_swallows_lag,
    react,
    timeline,
)
from arc_ops.levels.l2_cost_caps.run import REFERENCE_RUN


def test_the_timeline_is_the_run_flattened_into_billing_ticks():
    tl = timeline()
    assert tl.ticks == 72
    assert tl.total == 741
    assert tl.spend_after(0) == 0
    assert tl.spend_after(1) == 3
    assert tl.spend_after(72) == 741
    assert tl.spend_after(9999) == 741


def test_the_boundaries_are_where_a_meter_is_able_to_publish():
    tl = timeline()
    assert tl.boundaries("chunk") == tuple(range(1, 73))
    assert tl.boundaries("call") == (8, 9, 29, 30, 31, 41, 71, 72)
    assert tl.boundaries("step") == (8, 9, 30, 41, 71, 72)
    assert tl.boundaries("run_end") == (72,)


def test_an_unknown_publish_point_is_an_error_not_a_fallback():
    with pytest.raises(KeyError):
        timeline().boundaries("hourly")
    assert PUBLISH_POINTS == ("chunk", "call", "step", "run_end")


def test_the_crossing_tick_is_where_a_perfect_observer_would_have_known():
    tl = timeline()
    assert tl.crossing_tick(250) == 31
    assert tl.crossing_tick(1) == 1
    assert tl.crossing_tick(741) == 72
    assert tl.crossing_tick(9999) == -1


def test_the_control_reads_once_at_the_end_and_bills_the_whole_run():
    r = react(250, Observer(poll_every=0), timeline())
    assert r.spend == 741
    assert r.overrun == 491
    assert r.reacted_tick == 72


def test_the_best_possible_observer_still_overruns_by_the_indivisible_unit():
    r = react(250, Observer(1, 0, "chunk"), timeline())
    assert r.ticks_late == 0
    assert r.overrun == 271  # the 400 cent call had already started
    assert r.overrun < REFERENCE_RUN.largest_unit


def test_publishing_per_step_costs_money_even_with_a_perfect_reader():
    """Aggregation granularity is an enforcement granularity in disguise."""
    tl = timeline()
    fine = react(250, Observer(1, 0, "chunk"), tl)
    coarse = react(250, Observer(1, 0, "step"), tl)
    assert coarse.overrun > fine.overrun
    assert (coarse.overrun, fine.overrun) == (331, 271)


def test_overrun_grows_with_the_lag_and_never_shrinks():
    tl = timeline()
    seen = [react(250, Observer(1, lag, "chunk"), tl).overrun for lag in range(0, 12)]
    assert seen == sorted(seen)
    assert seen[0] == 271


def test_overrun_grows_with_the_poll_interval_and_never_shrinks():
    tl = timeline()
    seen = [react(250, Observer(poll, 0, "chunk"), tl).overrun for poll in (1, 2, 5, 10, 20)]
    assert seen == sorted(seen)


def test_the_poll_lag_matrix_is_complete():
    rows = poll_lag_matrix(250)
    assert len(rows) == 25
    assert min(r["overrun"] for r in rows) == 271
    assert max(r["overrun"] for r in rows) == 426


def test_one_tick_of_lag_costs_between_three_cents_and_four_hundred():
    """THE panel-1 measurement: a fixed delay does not have a fixed price."""
    d = lag_is_not_a_time(1)
    assert d["min_marginal"] == 3
    assert d["max_marginal"] == 400
    assert d["spread_multiple"] == pytest.approx(133.33, abs=0.01)
    assert d["worst_cap"] == 110
    assert d["worst_burnt"] == [400]


def test_the_ticks_late_are_identical_across_that_whole_spread():
    """The delay is constant. Only the money moves."""
    d = lag_is_not_a_time(1)
    live = [r for r in d["rows"] if r["room"]]
    assert {r["ticks_late"] for r in live} == {1}


def test_a_longer_lag_costs_more_on_average_but_spreads_less():
    one, five = lag_is_not_a_time(1), lag_is_not_a_time(5)
    assert five["mean_marginal"] > one["mean_marginal"]
    assert five["spread_multiple"] < one["spread_multiple"]


def test_a_slow_poll_swallows_the_aggregation_lag_entirely():
    """Buying faster telemetry buys nothing until the read loop is faster too."""
    d = poll_swallows_lag(250)
    by_poll = {r["poll"]: r for r in d["rows"]}
    assert by_poll[1]["lag5"] > 0
    assert by_poll[10]["lag5"] == 0
    assert by_poll[20]["lag5"] == 0
    assert d["polls_where_lag5_is_free"] == 2


def test_enforcing_at_all_is_worth_more_than_making_the_telemetry_fast():
    d = dashboard_versus_cap(250)
    assert d["worth_of_enforcing"] == 220
    assert d["worth_of_fast_telemetry"] == 105
    assert d["worth_of_enforcing"] > d["worth_of_fast_telemetry"]


def test_a_ceiling_above_the_run_never_fires_anywhere():
    tl = timeline()
    for poll in (0, 1, 5):
        r = react(9999, Observer(poll, 0, "chunk"), tl)
        assert r.reacted_tick == -1
        assert r.overrun == 0
        assert r.spend == 741


def test_the_observer_name_says_which_row_is_the_control():
    assert "control" in Observer(poll_every=0).name
    assert "control" not in Observer(1, 0, "chunk").name
