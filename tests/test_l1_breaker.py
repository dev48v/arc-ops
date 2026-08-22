"""The circuit breaker state machine, and both halves of what it trades."""

from __future__ import annotations

import pytest

from arc_ops.levels.l1_retry_budgets.breaker import (
    CLOSED,
    HALF_OPEN,
    OPEN,
    CircuitBreaker,
    half_open_trace,
    score_breaker,
    sweep_healthy_error_rate,
    sweep_thresholds,
)


# --------------------------------------------------------- the state machine
def test_a_breaker_refuses_a_configuration_that_cannot_work():
    with pytest.raises(ValueError):
        CircuitBreaker(failure_threshold=0)
    with pytest.raises(ValueError):
        CircuitBreaker(cooldown=0)
    with pytest.raises(ValueError):
        CircuitBreaker(probes=0)


def test_it_starts_closed_and_passes_everything():
    b = CircuitBreaker(failure_threshold=3, cooldown=5)
    assert b.state == CLOSED
    for t in range(10):
        assert b.allow(t) is True
        b.record(True, t)
    assert b.trips == 0 and b.shed == 0


def test_it_opens_on_consecutive_failures_and_not_on_scattered_ones():
    b = CircuitBreaker(failure_threshold=3, cooldown=5)
    for t, ok in enumerate([False, False, True, False, False, True, False, False]):
        b.allow(t)
        b.record(ok, t)
    assert b.trips == 0, "a success in between must reset the run"
    b.allow(9)
    b.record(False, 9)
    b.allow(9)
    b.record(False, 9)
    b.allow(9)
    b.record(False, 9)
    assert b.state == OPEN and b.trips == 1


def test_an_open_breaker_sheds_and_does_not_call_the_dependency():
    b = CircuitBreaker(failure_threshold=1, cooldown=4)
    b.allow(0)
    b.record(False, 0)
    assert b.state == OPEN
    for t in range(1, 4):
        assert b.allow(t) is False
    assert b.shed == 3


def test_after_the_cooldown_it_half_opens_and_admits_exactly_one_probe():
    b = CircuitBreaker(failure_threshold=1, cooldown=3, probes=1)
    b.allow(0)
    b.record(False, 0)
    assert b.allow(3) is True, "the cooldown expired and nothing was let through"
    assert b.state == HALF_OPEN
    assert b.allow(3) is False, "half-open admitted a second probe"


def test_one_probe_success_closes_it_and_one_probe_failure_reopens_it():
    b = CircuitBreaker(failure_threshold=1, cooldown=2)
    b.allow(0)
    b.record(False, 0)
    b.allow(2)
    b.record(True, 2)
    assert b.state == CLOSED and b.probe_successes == 1

    c = CircuitBreaker(failure_threshold=1, cooldown=2)
    c.allow(0)
    c.record(False, 0)
    c.allow(2)
    c.record(False, 2)
    assert c.state == OPEN and c.probe_failures == 1
    assert c.trips == 1, "a failed probe is not a new trip"


def test_a_failed_probe_costs_another_whole_cooldown():
    b = CircuitBreaker(failure_threshold=1, cooldown=3)
    b.allow(0)
    b.record(False, 0)
    b.allow(3)
    b.record(False, 3)  # probe failed at t=3, reopened
    assert b.allow(5) is False
    assert b.allow(6) is True


def test_more_probes_can_be_configured_and_are_honoured():
    b = CircuitBreaker(failure_threshold=1, cooldown=1, probes=3)
    b.allow(0)
    b.record(False, 0)
    assert [b.allow(1) for _ in range(4)] == [True, True, True, False]


def test_every_state_change_is_recorded_for_the_trace():
    b = CircuitBreaker(failure_threshold=1, cooldown=1)
    b.allow(0)
    b.record(False, 0)
    b.allow(1)
    b.record(True, 1)
    assert [(a, c) for _t, a, c in b.transitions] == [
        (CLOSED, OPEN),
        (OPEN, HALF_OPEN),
        (HALF_OPEN, CLOSED),
    ]


# ------------------------------------------------------------- the half-open
def test_the_probe_is_the_only_thing_that_ends_an_outage():
    rows = half_open_trace(threshold=3, cooldown=4, heal_at=12, ticks=30)
    healed = [r for r in rows if r["dependency"] == "healthy"]
    assert healed[0]["state_before"] == OPEN, "the breaker noticed before it could have"
    assert healed[0]["sent"] is False
    closed_at = next(r["tick"] for r in rows if r["state_after"] == CLOSED and r["tick"] >= 12)
    assert closed_at == 14
    assert closed_at - 12 <= 4, "the recovery lag exceeded the cooldown"


def test_the_trace_never_sends_while_open_between_probes():
    rows = half_open_trace()
    for r in rows:
        if r["state_before"] == OPEN and r["sent"]:
            assert r["outcome"] in ("success", "failure")  # this tick was the probe


# --------------------------------------------------------------- the scoring
def test_the_scorer_counts_the_answers_it_threw_away_rather_than_estimating_them():
    s = score_breaker(threshold=2, cooldown=5)
    assert s.partial.shed_successes > 0
    assert s.partial.shed_successes <= s.partial.shed
    assert 0.0 <= s.partial.shed_waste <= 1.0


def test_shedding_never_changes_the_ground_truth():
    """Every request draws its outcome whether it is sent or not."""
    s = score_breaker(threshold=2, cooldown=5)
    for phase in (s.healthy, s.partial, s.outage):
        assert phase.sent + phase.shed == phase.requests


def test_a_consecutive_failure_breaker_barely_false_trips_on_a_healthy_dependency():
    """A measured result that contradicts the usual framing of the cost."""
    for s in sweep_thresholds():
        assert s.healthy.trips == 0, "threshold %d false-tripped at 2%%" % s.threshold
        assert s.healthy.shed_successes == 0


def test_the_real_cost_shows_up_on_a_partially_broken_dependency():
    scores = {s.threshold: s for s in sweep_thresholds()}
    assert scores[2].partial.trips == 9
    assert scores[2].partial.shed_successes == 114
    assert scores[3].partial.shed_successes == 63
    assert scores[5].partial.shed_successes == 0
    assert scores[20].partial.trips == 0


def test_a_low_threshold_trades_answers_for_load_and_a_high_one_does_not():
    scores = {s.threshold: s for s in sweep_thresholds()}
    assert scores[2].cost > scores[3].cost > scores[5].cost == 0
    assert scores[2].saved >= scores[20].saved


def test_the_breaker_saves_real_load_during_a_total_outage():
    s = score_breaker(threshold=5, cooldown=5)
    assert s.outage.sent < s.outage.requests
    assert s.saved == s.outage.requests - s.outage.sent
    assert s.saved > 0.8 * s.outage.requests, "it barely reduced the load at all"


def test_a_higher_threshold_detects_later_and_therefore_saves_less():
    scores = sweep_thresholds()
    saved = [s.saved for s in scores]
    assert saved == sorted(saved, reverse=True)
    lags = [s.detect_lag for s in scores]
    assert lags[0] is not None and lags[-1] is not None
    assert lags[-1] > lags[0]


def test_the_recovery_lag_is_bounded_by_the_cooldown():
    for cooldown in (2, 5, 9):
        s = score_breaker(threshold=3, cooldown=cooldown)
        assert s.recover_lag is not None
        assert s.recover_lag <= cooldown


def test_a_healthy_dependency_has_to_be_quite_broken_before_it_trips():
    rows = sweep_healthy_error_rate()
    rates = {r: (trips, thrown) for r, trips, thrown in rows}
    assert rates[0.02] == (0, 0)
    assert rates[0.05] == (0, 0)
    assert rates[0.10][0] > 0, "a 10% error rate did not trip a threshold-3 breaker"
    assert rates[0.35][0] > rates[0.20][0] > rates[0.10][0]
    assert rates[0.35][1] > 500


def test_the_score_is_reproducible_and_seed_dependent():
    a = score_breaker(threshold=3, cooldown=5, seed=1).as_dict()
    b = score_breaker(threshold=3, cooldown=5, seed=1).as_dict()
    c = score_breaker(threshold=3, cooldown=5, seed=2).as_dict()
    assert a == b
    assert a != c


def test_worth_it_compares_the_two_currencies_it_is_given():
    s = score_breaker(threshold=5, cooldown=5)
    assert s.worth_it is (s.saved > s.cost)
