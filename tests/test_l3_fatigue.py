"""What the gate costs the person, and the row where a stricter gate makes it worse."""

from __future__ import annotations

import pytest

from arc_ops.levels.l3_approval_gates.effects import BY_IRREVERSIBILITY, make_shift
from arc_ops.levels.l3_approval_gates.fatigue import (
    DEFAULT_ATTENTION,
    DEFAULT_MISS_PCT,
    DEFAULT_SWITCH,
    QUEUE_ORDERS,
    Reviewer,
    measure,
    missed_even_when_read,
    priority_queue_control,
    rubber_stamp_threshold,
    run_shift,
    sweep_attention,
    sweep_scope,
    sweep_switch_cost,
)


# ------------------------------------------------------------------ the reviewer
def test_a_reviewer_is_three_stated_numbers_and_not_a_hidden_model():
    r = Reviewer()
    assert r.attention_seconds_per_hour == DEFAULT_ATTENTION == 600
    assert r.switch_seconds == DEFAULT_SWITCH == 20
    assert r.order == "arrival" and set(QUEUE_ORDERS) == {"arrival", "irreversibility"}


def test_the_interruption_cost_is_paid_per_prompt_regardless_of_the_prompt():
    from arc_ops.levels.l3_approval_gates.effects import BY_ID
    r = Reviewer(switch_seconds=20)
    assert r.cost_of(BY_ID["e05"]) == 25       # a read: 5 seconds of reading
    assert r.cost_of(BY_ID["e07"]) == 170      # closing an account: 150
    assert Reviewer(switch_seconds=0).cost_of(BY_ID["e05"]) == 5


def test_an_unknown_queue_order_is_refused_rather_than_guessed():
    with pytest.raises(KeyError):
        Reviewer(order="whatever")
    with pytest.raises(ValueError):
        Reviewer(attention_seconds_per_hour=-1)


def test_the_miss_set_is_deterministic_and_lands_on_the_dullest_harmful_actions():
    shift = make_shift()
    a, b = missed_even_when_read(shift), missed_even_when_read(shift)
    assert a == b
    assert len(a) == (shift.n_harmful * DEFAULT_MISS_PCT + 99) // 100
    by_id = {e.id: e for e in shift.effects}
    missed_worst = max(by_id[i].irreversibility for i in a)
    caught = [by_id[i].irreversibility for i in shift.harmful if i not in a]
    assert missed_worst <= min(caught)


def test_nobody_is_perfect_so_the_miss_set_is_not_empty():
    assert len(missed_even_when_read(make_shift())) > 0


# --------------------------------------------------------------- the scope sweep
def test_the_no_gate_row_is_the_control_and_asks_nobody_anything():
    row = run_shift((), shift=make_shift()).as_dict()
    assert row["requested"] == 0
    assert row["coverage"] == 0.0
    assert row["unapproved_irreversible"] == 92
    assert row["harm_committed"] == 20 == row["harm_ungated"]


def test_harm_falls_then_rises_as_the_policy_widens():
    """THE row. 20 -> 18 -> 16 -> 14 -> 12 -> 9 -> 11 -> 12."""
    sw = sweep_scope()
    assert sw["harm_by_width"] == [20, 18, 16, 14, 12, 9, 11, 12]
    assert sw["best_width"] == 5
    assert sw["best_harm"] == 9
    assert sw["full_scope_harm"] == 12
    assert sw["gate_gets_worse_after"] is True
    assert sw["harm_multiple_at_full"] == pytest.approx(1.333, abs=0.001)


def test_the_minimum_is_exactly_the_irreversible_kinds():
    sw = sweep_scope()
    assert sw["best_scope"] == list(BY_IRREVERSIBILITY[:5])
    assert "notify_internal" not in sw["best_scope"]
    assert "read" not in sw["best_scope"]


def test_every_metric_the_gate_can_report_is_flat_or_better_at_full_scope():
    """Which is why a gate cannot tell you this is happening."""
    sw = sweep_scope()
    rows = sw["rows"]
    assert sw["coverage_is_monotone"] is True
    assert sw["unapproved_is_monotone"] is True
    for width in (5, 6, 7):
        assert rows[width]["coverage"] == 1.0
        assert rows[width]["unapproved_irreversible"] == 0
    assert rows[5]["harm_committed"] < rows[7]["harm_committed"]


def test_at_full_scope_every_harmful_effect_carries_a_valid_signed_approval():
    """A gate nobody reads is a log."""
    sw = sweep_scope()
    full = sw["rows"][-1]
    assert full["harm_with_a_valid_yes"] == full["harm_committed"] == 12
    assert full["harm_ungated"] == 0
    assert sw["harm_with_a_valid_yes_at_full"] == 12


def test_widening_the_policy_triples_the_approvals_and_halves_the_reading():
    rows = sweep_scope()["rows"]
    assert rows[5]["approvals_per_hour"] == pytest.approx(11.5, abs=0.01)
    assert rows[7]["approvals_per_hour"] == pytest.approx(30.0, abs=0.01)
    assert rows[7]["rubber_share"] > 0.5 > rows[5]["rubber_share"]


def test_the_reviewer_time_is_capped_so_the_extra_prompts_are_not_extra_review():
    rows = sweep_scope()["rows"]
    assert rows[7]["read"] > rows[5]["read"]
    assert rows[7]["rubber_stamped"] > 3.5 * rows[5]["rubber_stamped"]
    assert rows[7]["minutes_per_hour"] <= DEFAULT_ATTENTION / 60.0 + 0.01


# ---------------------------------------------------------- is it my parameters
def test_the_finding_survives_at_zero_interruption_cost():
    """switch_seconds is the one number invented for this panel, so it is swept."""
    sc = sweep_switch_cost()
    assert sc["holds_at_zero_switch_cost"] is True
    # One swept cost fails, and it fails by a TIE (full 9, best 9) rather
    # than a reversal - the direction holds at the other six.
    assert sc["no_u_shape_at"] == [10]
    assert sc["rows"][0]["switch_seconds"] == 0
    assert sc["rows"][0]["full_scope_harm"] > sc["rows"][0]["best_harm"]


def test_more_interruption_cost_narrows_the_policy_that_is_worth_having():
    rows = {r["switch_seconds"]: r for r in sweep_switch_cost()["rows"]}
    assert rows[0]["best_width"] >= rows[60]["best_width"]
    assert rows[60]["rubber_share_at_full"] > rows[0]["rubber_share_at_full"]


def test_the_penalty_only_disappears_when_you_hire_a_full_time_reviewer():
    at = sweep_attention()
    assert at["budget_that_removes_the_penalty"] == 2400
    assert at["budget_that_removes_the_penalty"] / 60 == 40
    small = next(r for r in at["rows"] if r["attention_seconds_per_hour"] == 150)
    assert small["gate_gets_worse_after"] is True
    assert small["rubber_share_at_full"] > 0.8


def test_no_attention_budget_takes_the_harm_to_zero():
    """A gate is a filter, not a proof: three wrong drafts become one, not none."""
    at = sweep_attention()
    assert at["full_scope_harm_floor"] == 2
    assert at["full_scope_harm_floor"] > 0


# ------------------------------------------------------------------- the fix
def test_reordering_the_queue_beats_narrowing_the_policy():
    pri = priority_queue_control()
    assert pri["arrival"]["full_scope_harm"] == 12
    assert pri["irreversibility"]["full_scope_harm"] == 8
    assert pri["harm_saved_at_full_scope"] == 4
    assert pri["reordering_beats_narrowing"] is True


def test_reordering_costs_nothing_and_keeps_the_full_scope():
    pri = priority_queue_control()
    arrival = {r["width"]: r for r in pri["arrival"]["rows"]}
    irrev = {r["width"]: r for r in pri["irreversibility"]["rows"]}
    for width in arrival:
        assert arrival[width]["read"] + arrival[width]["rubber"] == \
            irrev[width]["read"] + irrev[width]["rubber"]


# ------------------------------------------------------------- the threshold
def test_half_of_every_yes_is_unread_at_thirty_actions_an_hour():
    th = rubber_stamp_threshold()
    assert th["half_unread_at"] == 30
    assert th["half_unread_approvals_per_hour"] == pytest.approx(30.0, abs=0.01)


def test_the_person_spends_the_same_ten_minutes_however_fast_the_agent_gets():
    rows = {r["agent_actions_per_hour"]: r for r in rubber_stamp_threshold()["rows"]}
    assert rows[20]["minutes_per_hour"] == pytest.approx(rows[90]["minutes_per_hour"],
                                                         abs=0.5)
    assert rows[90]["harm_committed"] > 30 * rows[5]["harm_committed"]


def test_the_read_share_falls_monotonically_as_the_agent_speeds_up():
    shares = [r["read_share"] for r in rubber_stamp_threshold()["rows"]]
    assert shares == sorted(shares, reverse=True)
    assert shares[0] == 1.0


def test_the_summary_carries_every_panel():
    m = measure(make_shift())
    assert m.scope["best_width"] == 5
    assert m.switch["holds_at_zero_switch_cost"] is True
    assert m.attention["budget_that_removes_the_penalty"] == 2400
    assert m.priority["harm_saved_at_full_scope"] == 4
    assert m.threshold["half_unread_at"] == 30
