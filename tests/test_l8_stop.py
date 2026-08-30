"""The four mechanisms, the one switch, and the one ledger."""

from __future__ import annotations

import pytest

from arc_ops.levels.l8_incident_response.fleet import HORIZON, corpus
from arc_ops.levels.l8_incident_response.stop import (
    DRAIN_PER_EFFECT,
    KILL_LATENCY,
    MECHANISMS,
    POLL_INTERVALS,
    RESTART_MODES,
    Ledger,
    Switch,
    poll_wait,
    settle,
    stop_legs,
)


def test_the_four_mechanisms_are_the_ones_the_spec_names():
    assert MECHANISMS == ("kill_switch", "drain", "config_reload", "none")


def test_the_switch_records_every_halt_once():
    switch = Switch()
    switch.halt("i000", 40)
    switch.halt("i001", 41)
    assert switch.report()["halts"] == 2
    assert switch.report()["halted"] == 2


def test_the_ledger_splits_harm_three_ways_and_totals_it():
    ledger = Ledger()
    assert ledger.charge("i000", 10, 3, 2) == 15
    ledger.charge("i001", 4, 0, 0)
    report = ledger.report()
    assert report["harm"] == 19
    assert (report["before_stop"], report["in_the_tail"], report["after_restart"]) \
        == (14, 3, 2)
    assert report["incidents_charged"] == 2


def test_a_pushed_signal_has_no_poll_wait():
    assert poll_wait("kill_switch", 37, 8) == 0
    assert poll_wait("drain", 37, 8) == 0
    assert poll_wait("config_reload", 37, 0) == 0


def test_a_polled_signal_waits_between_one_and_the_whole_interval():
    for decided in range(64):
        for interval in (1, 2, 4, 8, 16):
            wait = poll_wait("config_reload", decided, interval)
            assert 1 <= wait <= interval


def test_the_control_never_stops_anything():
    inc = corpus()[0]
    legs = stop_legs(inc, "none", 100, 8)
    assert legs["stopped"] is False
    assert legs["stop_local"] == HORIZON


def test_an_undetected_incident_runs_to_the_horizon_under_every_mechanism():
    inc = corpus()[0]
    for mechanism in MECHANISMS:
        legs = stop_legs(inc, mechanism, None, 8)
        assert legs["stopped"] is False
        assert legs["stop_local"] == HORIZON


def test_new_harm_stops_at_the_same_tick_for_a_kill_and_a_drain():
    """A drain does not start new work; it only finishes what it holds."""
    inc = corpus()[0]
    kill = stop_legs(inc, "kill_switch", inc.start + 90, 0)
    drain = stop_legs(inc, "drain", inc.start + 90, 0)
    assert kill["stop_abs"] == drain["stop_abs"]
    assert drain["resolved_abs"] > kill["resolved_abs"]
    assert drain["drain_ticks"] == inc.in_flight * DRAIN_PER_EFFECT


def test_the_kill_latency_is_one_tick_after_the_signal():
    inc = corpus()[2]
    legs = stop_legs(inc, "kill_switch", inc.start + 80, 0)
    assert legs["stop_abs"] == legs["signal_abs"] + KILL_LATENCY


def test_a_wider_poll_interval_never_stops_sooner():
    inc = corpus()[4]
    stops = [stop_legs(inc, "config_reload", inc.start + 90, poll)["stop_abs"]
             for poll in POLL_INTERVALS]
    assert stops == sorted(stops)


def _settled(mechanism, on_restart, decided=None):
    inc = corpus()[1]
    switch, ledger = Switch(), Ledger()
    return inc, settle(inc, switch=switch, ledger=ledger, mechanism=mechanism,
                       decided_abs=decided if decided is not None
                       else inc.start + inc.onset + 30,
                       poll_seconds=0, on_restart=on_restart)


def test_an_unknown_mechanism_is_an_error_not_a_fallback():
    inc = corpus()[0]
    with pytest.raises(KeyError):
        settle(inc, switch=Switch(), ledger=Ledger(), mechanism="pagerduty",
               decided_abs=None, poll_seconds=0, on_restart="replay")


def test_an_unknown_restart_mode_is_an_error_not_a_fallback():
    inc = corpus()[0]
    with pytest.raises(KeyError):
        settle(inc, switch=Switch(), ledger=Ledger(), mechanism="kill_switch",
               decided_abs=None, poll_seconds=0, on_restart="just_reboot")


def test_a_kill_leaves_every_in_flight_effect_unacknowledged():
    inc, row = _settled("kill_switch", "replay")
    assert row["orphans"] == inc.in_flight
    assert row["duplicates"] == inc.already_landed()


def test_a_keyed_replay_leaves_no_duplicate():
    inc, row = _settled("kill_switch", "replay_keyed")
    assert row["duplicates"] == 0
    assert row["harm_after_restart"] == row["pending"] * inc.severity


def test_staying_down_costs_nothing_afterwards_and_loses_the_pending_work():
    inc, row = _settled("kill_switch", "none")
    assert row["harm_after_restart"] == 0
    assert row["lost_effects"] == inc.in_flight - inc.already_landed()


def test_a_drain_leaves_no_orphan_and_pays_the_tail_at_the_time():
    inc, row = _settled("drain", "replay")
    assert row["orphans"] == 0
    assert row["harm_in_the_tail"] == row["pending"] * inc.severity


def test_a_keyed_kill_and_a_drain_cost_the_same_on_one_incident():
    _inc, kill = _settled("kill_switch", "replay_keyed")
    _inc2, drain = _settled("drain", "replay")
    assert kill["harm"] == drain["harm"]


def test_every_restart_mode_is_accepted_and_nothing_else_is():
    for mode in RESTART_MODES:
        _inc, row = _settled("kill_switch", mode)
        assert row["harm"] >= row["harm_before_stop"]


def test_the_ledger_total_is_the_sum_of_its_three_parts():
    _inc, row = _settled("kill_switch", "replay")
    assert row["harm"] == (row["harm_before_stop"] + row["harm_in_the_tail"]
                           + row["harm_after_restart"])


def test_prevented_is_the_ceiling_minus_what_was_actually_spent():
    inc, row = _settled("kill_switch", "replay")
    assert row["prevented"] == inc.unstopped_harm - row["harm"]


def test_an_unstopped_incident_prevents_nothing():
    inc = corpus()[0]
    switch, ledger = Switch(), Ledger()
    row = settle(inc, switch=switch, ledger=ledger, mechanism="none",
                 decided_abs=None, poll_seconds=0, on_restart="replay")
    assert row["harm"] == inc.unstopped_harm
    assert row["prevented"] == 0
    assert switch.report()["halts"] == 0
    assert switch.never_halted == 1
