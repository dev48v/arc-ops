"""A budget is not a count, and the tests say so in numbers."""

from __future__ import annotations

import pytest

from arc_ops.levels.l1_retry_budgets.budget import (
    BUDGETS,
    NoBudget,
    RetryCountOnly,
    TokenBucketBudget,
    total_outage_retries,
)


def test_the_token_bucket_refuses_a_ratio_that_is_not_a_fraction():
    with pytest.raises(ValueError):
        TokenBucketBudget(ratio=1.0)
    with pytest.raises(ValueError):
        TokenBucketBudget(ratio=-0.1)
    with pytest.raises(ValueError):
        TokenBucketBudget(ratio=0.1, min_tokens=-1)


def test_a_ratio_of_zero_is_legal_and_means_never_retry():
    b = TokenBucketBudget(ratio=0.0, min_tokens=0.0)
    assert b.allow_retry().allowed is False
    b.on_success(10_000)
    assert b.allow_retry().allowed is False


def test_the_bucket_starts_at_its_floor_and_spends_one_token_per_retry():
    b = TokenBucketBudget(ratio=0.1, min_tokens=3.0)
    assert b.tokens == 3.0
    assert [b.allow_retry().allowed for _ in range(4)] == [True, True, True, False]
    assert b.granted == 3 and b.denied == 1


def test_successes_are_what_fund_retries():
    b = TokenBucketBudget(ratio=0.1, min_tokens=0.0)
    assert b.allow_retry().allowed is False
    b.on_success(10)  # ten successes mint one token at ratio 0.1
    assert b.allow_retry().allowed is True
    assert b.allow_retry().allowed is False


def test_the_bucket_cannot_hoard_without_limit():
    b = TokenBucketBudget(ratio=0.5, min_tokens=2.0)
    b.on_success(100_000)
    assert b.tokens == b.cap
    assert b.cap == 20.0


def test_an_explicit_burst_overrides_the_derived_cap():
    b = TokenBucketBudget(ratio=0.5, min_tokens=2.0, burst=4.0)
    b.on_success(100_000)
    assert b.tokens == 4.0


def test_the_decision_reports_the_tokens_on_both_sides():
    b = TokenBucketBudget(ratio=0.1, min_tokens=2.0)
    d = b.allow_retry()
    assert (d.tokens_before, d.tokens_after) == (2.0, 1.0)
    assert d.reason


# --------------------------------------------------------------- the ceilings
def test_a_per_call_limit_multiplies_by_the_fleet_and_the_budget_does_not():
    """The claim of the level, as arithmetic. Same max_retries in both rows."""
    assert NoBudget().ceiling(100.0, 3) == 400.0
    assert RetryCountOnly(max_retries=3).ceiling(100.0, 3) == 400.0
    assert TokenBucketBudget(ratio=0.1).ceiling(100.0, 3) == pytest.approx(110.0)


def test_the_budget_ceiling_does_not_depend_on_max_retries_at_all():
    b = TokenBucketBudget(ratio=0.1)
    ceilings = [b.ceiling(100.0, k) for k in (0, 1, 3, 10, 100)]
    assert len(set(ceilings)) == 1
    assert ceilings[0] == pytest.approx(110.0)


def test_the_count_only_ceiling_depends_on_nothing_else():
    n = NoBudget()
    assert [n.ceiling(100.0, k) for k in (0, 1, 3, 10)] == [100.0, 200.0, 400.0, 1100.0]


def test_raising_the_budget_ratio_raises_the_ceiling_proportionally():
    for ratio, expected in ((0.05, 105.0), (0.1, 110.0), (0.25, 125.0), (0.5, 150.0)):
        assert TokenBucketBudget(ratio=ratio).ceiling(100.0, 3) == pytest.approx(expected)


# ------------------------------------------------------ the total outage case
def test_during_a_total_outage_a_count_keeps_retrying_forever():
    """Nothing succeeds, so nothing funds a retry -- and a count does not care."""
    d = total_outage_retries(RetryCountOnly(3), calls=1000, max_retries=3)
    assert d["retries_allowed"] == 3000
    assert d["retries_allowed"] == d["per_call_limit_would_allow"]
    assert d["attempts_total"] == 4000


def test_during_a_total_outage_a_budget_drains_and_stops_by_construction():
    d = total_outage_retries(TokenBucketBudget(ratio=0.1, min_tokens=10.0), 1000, 3)
    assert d["retries_allowed"] == 10, "the budget spent more than its floor with no successes"
    assert d["per_call_limit_would_allow"] == 3000
    assert d["attempts_total"] == 1010


def test_the_total_outage_gap_is_the_whole_point_of_the_level():
    count = total_outage_retries(RetryCountOnly(3), 1000, 3)["retries_allowed"]
    budget = total_outage_retries(TokenBucketBudget(ratio=0.1, min_tokens=10.0), 1000, 3)[
        "retries_allowed"
    ]
    assert count == 300 * budget


def test_the_budget_floor_is_the_only_amplification_it_permits_under_total_failure():
    for floor in (0.0, 1.0, 5.0, 50.0):
        d = total_outage_retries(TokenBucketBudget(ratio=0.1, min_tokens=floor), 1000, 3)
        assert d["retries_allowed"] == int(floor)


# ---------------------------------------------------------------- the control
def test_the_control_allows_everything_and_is_selectable_on_purpose():
    n = NoBudget()
    assert all(n.allow_retry().allowed for _ in range(1000))
    assert n.granted == 1000 and n.denied == 0
    assert "none" in BUDGETS and BUDGETS["none"] is NoBudget


def test_the_control_and_the_count_only_budget_are_behaviourally_identical():
    a, b = NoBudget(), RetryCountOnly(max_retries=3)
    assert [a.allow_retry().allowed for _ in range(50)] == [
        b.allow_retry().allowed for _ in range(50)
    ]
    assert a.ceiling(100.0, 3) == b.ceiling(100.0, 3)


def test_feeding_successes_to_the_control_changes_nothing():
    n = NoBudget()
    n.on_success(10_000)
    assert n.allow_retry().allowed is True


def test_every_registered_budget_name_builds():
    assert set(BUDGETS) == {"token_bucket", "count_only", "none"}
    assert BUDGETS["token_bucket"](ratio=0.1).name == "token_bucket"
    assert BUDGETS["count_only"]().name == "count_only"
