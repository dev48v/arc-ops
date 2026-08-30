"""One on-call, a queue in front of them, and the end-to-end run."""

from __future__ import annotations

import pytest

from arc_ops.levels.l8_incident_response.fleet import corpus
from arc_ops.levels.l8_incident_response.respond import (
    CLEAR_AT,
    DECIDE_BASE,
    FALSE_PAGE_COST,
    decide_lag,
    incident_rows,
    measure,
    reference_run,
    respond,
    summarise,
    the_responder_is_a_queue_with_one_worker,
    worst_incidents,
)


def test_an_unmistakable_failure_costs_the_floor():
    assert decide_lag(CLEAR_AT) == DECIDE_BASE
    assert decide_lag(CLEAR_AT + 10) == DECIDE_BASE


def test_a_murkier_signal_costs_more_and_the_slope_is_a_parameter():
    assert decide_lag(CLEAR_AT - 5) > decide_lag(CLEAR_AT)
    assert decide_lag(CLEAR_AT - 5, 0) == DECIDE_BASE


def test_decide_lag_is_monotone_downward_in_loudness():
    values = [decide_lag(loudness) for loudness in range(1, 30)]
    assert values == sorted(values, reverse=True)


def test_an_unknown_mechanism_is_an_error_not_a_fallback():
    with pytest.raises(KeyError):
        respond(mechanism="restart_the_pod")


def test_every_incident_gets_an_outcome_whether_it_paged_or_not():
    run = respond()
    assert len(run["outcomes"]) == len(corpus())
    assert {o["incident_id"] for o in run["outcomes"]} == \
        {inc.incident_id for inc in corpus()}


def test_the_ledger_total_matches_the_summarised_harm():
    run = respond()
    assert summarise(run)["harm"] == run["ledger"]["harm"]


def test_the_detected_and_missed_partition_the_fleet():
    row = measure()
    assert row["incidents_recorded"] + row["missed"] == len(corpus())


def test_a_page_is_never_acknowledged_before_it_rings():
    for outcome in incident_rows():
        if outcome["detected"]:
            assert outcome["queue_wait"] >= 0
            assert outcome["decided_abs"] >= outcome["page_abs"]


def test_a_stop_is_never_before_the_decision():
    for outcome in incident_rows():
        if outcome["stopped"]:
            assert outcome["stop_abs"] > outcome["decided_abs"]


def test_the_harm_never_exceeds_the_do_nothing_ceiling_for_that_incident():
    for outcome in incident_rows():
        assert outcome["harm_before_stop"] <= outcome["unstopped_harm"]


def test_an_undetected_incident_costs_its_whole_ceiling():
    run = respond(confirm=12)
    missed = [o for o in run["outcomes"] if not o["detected"]]
    assert missed
    for outcome in missed:
        assert outcome["harm"] == outcome["unstopped_harm"]


def test_the_false_pages_occupy_the_only_on_call_there_is():
    q = the_responder_is_a_queue_with_one_worker()
    busiest = q["rows"][0]
    assert busiest["responder_ticks_on_false_pages"] == \
        busiest["false_pages"] * FALSE_PAGE_COST
    assert q["false_page_cost"] == FALSE_PAGE_COST


def test_the_queue_wait_collapses_when_the_false_pages_stop():
    q = the_responder_is_a_queue_with_one_worker()
    assert q["queue_wait_collapses"] is True
    assert q["queue_wait_first"] > 10 * q["queue_wait_last"]


def test_the_decide_lag_falls_too_because_the_slow_ones_stopped_being_incidents():
    q = the_responder_is_a_queue_with_one_worker()
    assert q["decide_lag_falls_too"] is True
    assert q["both_legs_of_mttr_improve"] is True


def test_the_queue_is_the_largest_share_of_the_mttr_when_it_is_busy():
    q = the_responder_is_a_queue_with_one_worker()
    assert q["rows"][0]["queue_share_of_mttr"] > 0.5


def test_the_reference_run_prevents_a_real_share_of_the_ceiling():
    row = reference_run()
    assert 0.3 < row["prevented_share"] < 0.7
    assert row["harm"] + row["prevented"] == row["unstopped_harm"]


def test_the_worst_incidents_are_sorted_and_stable():
    worst = worst_incidents(count=10)
    assert len(worst) == 10
    assert [o["harm"] for o in worst] == sorted(
        [o["harm"] for o in worst], reverse=True)


def test_the_run_is_reproducible():
    assert measure() == measure()


def test_the_summary_carries_both_families_of_column():
    row = measure()
    for key in ("pages", "false_pages", "precision", "mttd", "mttr",
                "within_slo_share", "recorded_harm", "missed", "missed_harm",
                "harm", "harm_share_of_ceiling"):
        assert key in row
