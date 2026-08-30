"""L0's real store in front of L7's redelivery, at the end of the incident."""

from __future__ import annotations

from arc_ops.levels.l0_idempotency.keys import fnv1a64
from arc_ops.levels.l8_incident_response.fleet import corpus
from arc_ops.levels.l8_incident_response.restart import (
    intent_key,
    l0_gate,
    replay_orphans,
    the_stop_is_not_the_end,
    the_two_by_two,
)


def test_the_key_names_the_intent_and_not_the_delivery():
    assert intent_key("i000", 0) == fnv1a64("arc-ops|l8|i000|0")
    assert intent_key("i000", 0) != intent_key("i000", 1)
    assert intent_key("i000", 0) != intent_key("i001", 0)


def test_the_key_is_stable_across_calls():
    assert intent_key("i042", 3) == intent_key("i042", 3)


def test_l0s_gate_claims_as_it_answers():
    gate = l0_gate()
    assert gate("i000", 0) is False
    assert gate("i000", 0) is True


def test_two_gates_do_not_share_a_store():
    first, second = l0_gate(), l0_gate()
    first("i000", 0)
    assert second("i000", 0) is False


def test_the_orphan_count_is_the_in_flight_work():
    keyed = replay_orphans(True)
    assert keyed["orphans"] == sum(inc.in_flight for inc in corpus())
    assert keyed["already_landed"] + keyed["pending"] == keyed["orphans"]


def test_the_key_suppresses_exactly_the_effects_that_had_landed():
    """Measured with L0's real store, not asserted."""
    keyed = replay_orphans(True)
    assert keyed["the_key_suppressed_exactly_the_landed_effects"] is True
    assert keyed["replayed_and_suppressed"] == keyed["already_landed"]
    assert keyed["replayed_and_applied"] == keyed["pending"]


def test_without_a_key_every_orphan_re_executes():
    unkeyed = replay_orphans(False)
    assert unkeyed["replayed_and_applied"] == unkeyed["orphans"]
    assert unkeyed["replayed_and_suppressed"] == 0
    assert unkeyed["duplicates"] == unkeyed["already_landed"]


def test_the_two_by_two_is_six_rows_because_staying_down_is_an_answer():
    table = the_two_by_two()
    assert len(table["rows"]) == 6


def test_a_keyed_kill_costs_exactly_what_a_drain_costs():
    table = the_two_by_two()
    assert table["a_keyed_kill_costs_what_a_drain_costs"] is True
    assert table["kill_keyed_harm"] == table["drain_harm"]


def test_an_unkeyed_kill_costs_the_drains_price_plus_the_duplicates():
    table = the_two_by_two()
    assert table["the_unkeyed_kill_costs_more_than_the_drain"] > 0
    assert table["duplicates_on_the_unkeyed_kill"] > 0
    assert table["kill_replay_harm"] > table["kill_keyed_harm"]


def test_the_cheapest_row_is_the_one_that_loses_work():
    """L7's control, arriving one level later with the same trap."""
    table = the_two_by_two()
    assert table["the_cheapest_row_loses_work"] is True
    assert table["lost_effects_staying_down"] > 0


def test_a_drain_leaves_no_orphan_so_its_restart_policy_changes_nothing():
    table = the_two_by_two()
    drains = [r for r in table["rows"] if r["mechanism"] == "drain"]
    assert len({r["harm"] for r in drains}) == 1
    assert all(r["orphans"] == 0 for r in drains)


def test_some_harm_arrives_after_the_incident_was_closed():
    after = the_stop_is_not_the_end()
    assert after["harm_after_restart"] > 0
    assert 0 < after["after_share"] < 0.1
    assert after["incidents_leaving_orphans"] > 0


def test_the_replay_measurement_is_reproducible():
    assert replay_orphans(True) == replay_orphans(True)
    assert the_two_by_two() == the_two_by_two()
