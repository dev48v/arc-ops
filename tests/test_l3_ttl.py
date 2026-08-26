"""An expiry is a proxy for a fact, and this is how good a proxy it is."""

from __future__ import annotations

import pytest

from arc_ops.levels.l3_approval_gates.effects import BY_IRREVERSIBILITY, make_shift
from arc_ops.levels.l3_approval_gates.gate import FOREVER
from arc_ops.levels.l3_approval_gates.ttl import (
    DEFAULT_MAX_DELAY,
    Pending,
    compare_expiry_strategies,
    freshness_check,
    measure,
    pending_queue,
    per_kind_ttl,
    scope_reach,
    sweep_ttl,
    ttl_is_a_proxy,
)


# ------------------------------------------------------------------- the queue
def test_the_queue_is_the_irreversible_half_of_a_shift_and_is_reproducible():
    a, b = pending_queue(), pending_queue()
    assert len(a) == 92
    assert [(p.effect.id, p.commit_tick) for p in a] == [(p.effect.id, p.commit_tick)
                                                         for p in b]


def test_a_pending_approval_knows_how_long_it_waited_and_whether_it_went_stale():
    from arc_ops.levels.l3_approval_gates.effects import Effect
    moving = Effect("x", "refund", "order/1", "p", 100, tick=0, world_change_tick=5)
    assert Pending(moving, 0, 4).waited == 4 and Pending(moving, 0, 4).stale is False
    assert Pending(moving, 0, 5).stale is True
    still = Effect("y", "refund", "order/2", "p", 100, tick=0, world_change_tick=-1)
    assert Pending(still, 0, 10 ** 6).stale is False
    assert Pending(still, 0, 3).goes_stale_after == -1
    assert Pending(moving, 0, 3).goes_stale_after == 5


def test_the_delay_is_drawn_once_so_the_sweep_moves_only_the_ttl():
    queue = pending_queue()
    a = sweep_ttl(queue)
    b = sweep_ttl(queue)
    assert a["rows"] == b["rows"]


# --------------------------------------------------------------------- the sweep
def test_a_yes_with_no_expiry_admits_every_stale_approval_there_is():
    sw = sweep_ttl()
    assert sw["forever"]["ttl"] == FOREVER
    assert sw["forever"]["expired"] == 0
    assert sw["forever"]["stale_admitted"] == sw["stale_total"] == 16


def test_the_only_expiry_that_admits_no_stale_approval_refuses_most_of_the_work():
    sw = sweep_ttl()
    assert sw["zero_stale_ttl"] == 1
    assert sw["zero_stale_refusal_rate"] == pytest.approx(0.9783, abs=0.001)
    assert sw["zero_stale_admitted"] == 2


def test_and_almost_every_one_of_those_refusals_bought_nothing():
    sw = sweep_ttl()
    assert sw["zero_stale_wasted"] == 74
    row = next(r for r in sw["rows"] if r["ttl"] == sw["zero_stale_ttl"])
    assert row["wasted_reprompts"] + row["stale_caught"] == row["expired"]
    assert row["precision"] < 0.2


def test_a_ttl_is_a_bad_detector_everywhere_it_is_actually_doing_something():
    """The flattering precision at the long tail is eighteen expiries wide."""
    sw = sweep_ttl()
    assert sw["best_precision_expired"] <= 18
    assert sw["best_useful_precision"] <= 0.5


def test_admissions_only_ever_grow_as_the_expiry_grows():
    rows = [r for r in sweep_ttl()["rows"] if r["ttl"] != FOREVER]
    admitted = [r["admitted"] for r in rows]
    assert admitted == sorted(admitted)
    assert rows[-1]["ttl"] == DEFAULT_MAX_DELAY


def test_stale_admissions_only_ever_grow_as_the_expiry_grows():
    rows = [r for r in sweep_ttl()["rows"] if r["ttl"] != FOREVER]
    stale = [r["stale_admitted"] for r in rows]
    assert stale == sorted(stale)


# ------------------------------------------------------------------- the spread
def test_the_thing_one_number_is_being_asked_to_cover_is_not_one_number():
    proxy = ttl_is_a_proxy()
    assert proxy["never_go_stale"] == 56
    assert proxy["with_a_deadline"] == 36
    assert proxy["min_life"] == 6 and proxy["max_life"] == 62
    assert proxy["spread_multiple"] == pytest.approx(10.33, abs=0.01)
    assert proxy["distinct_lives"] == 29


def test_per_kind_expiries_help_a_lot_and_are_an_oracle():
    pk = per_kind_ttl()
    assert pk["per_kind_admitted"] == 33
    assert pk["global_admitted"] == 2
    assert pk["gain"] == 31
    assert pk["distinct_ttls_needed"] == 4
    assert set(pk["per_kind"]) == set(BY_IRREVERSIBILITY[:5])


def test_the_control_is_not_a_proxy_at_all_and_costs_one_round_trip_each():
    fresh = freshness_check()
    assert fresh["round_trips"] == fresh["queue"] == 92
    assert fresh["stale_admitted"] == 0
    assert fresh["wasted_reprompts"] == 0
    assert fresh["stale_caught"] == 16
    assert fresh["precision"] == 1.0


def test_re_checking_the_fact_dominates_every_expiry_in_the_table():
    rows = {r["strategy"]: r for r in compare_expiry_strategies()}
    control = rows["re-check the fact at commit time (control)"]
    for name, row in rows.items():
        if name == control["strategy"]:
            continue
        assert row["admitted"] <= control["admitted"] or row["stale_admitted"] > 0
    assert control["admitted"] == 76 and control["wasted_reprompts"] == 0


def test_the_oracle_row_says_it_is_an_oracle_where_anybody_can_see_it():
    names = [r["strategy"] for r in compare_expiry_strategies()]
    assert any("ORACLE" in n for n in names)


# -------------------------------------------------------------------- the scope
def test_a_blanket_yes_reaches_the_whole_shift_and_one_kind_reaches_two_actions():
    reach = scope_reach()
    assert reach["one_kind_reaches"] == 3
    assert reach["blanket_reaches"] == 240
    assert reach["reach_multiple"] == pytest.approx(80.0, abs=0.01)


def test_widening_the_scope_stops_adding_irreversible_reach_after_five_kinds():
    rows = scope_reach()["rows"]
    assert rows[5]["irreversible_eligible"] == 92
    assert rows[6]["irreversible_eligible"] == 92
    assert rows[7]["irreversible_eligible"] == 92
    assert rows[7]["eligible"] == 240


def test_the_summary_carries_every_panel():
    m = measure(make_shift())
    assert m.sweep["stale_total"] == 16
    assert m.proxy["distinct_lives"] == 29
    assert m.per_kind["gain"] == 31
    assert len(m.strategies) == 5
    assert m.scope["blanket_reaches"] == 240
