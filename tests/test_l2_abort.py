"""What a hard abort throws away, and the L0 door a resume opens."""

from __future__ import annotations

import pytest

from arc_ops.levels.l2_cost_caps.abort import (
    RECOVERY_MODES,
    checkpoint_breakeven,
    compare_recovery,
    fleet_under_cap,
    recover,
    replay_effects,
    replay_matrix,
    sweep_fleet_caps,
    unsatisfiable_runs,
)
from arc_ops.levels.l2_cost_caps.run import REFERENCE_RUN, Call, Run, Step, make_fleet

FLEET = make_fleet()


# ------------------------------------------------------------- the economics
def test_the_control_completes_everything_and_wastes_nothing():
    control = fleet_under_cap(FLEET, cap=None)
    assert control.completed == 200
    assert control.spend == 209244
    assert control.wasted == 0
    assert control.cost_per_completed == pytest.approx(1046.22, abs=0.01)


def test_a_tight_cap_spends_ninety_per_cent_of_its_money_on_nothing():
    outcome = fleet_under_cap(FLEET, cap=400)
    assert outcome.completed == 24
    assert outcome.wasted == 84520
    assert outcome.waste_share > 0.89


def test_the_cap_makes_cost_per_delivered_task_worse_at_every_ceiling_that_bites():
    """THE inversion. The invoice falls and the price of a finished task rises."""
    swept = sweep_fleet_caps(fleet=FLEET)
    assert swept["caps_where_the_cap_costs_more_per_task"] == [
        400, 600, 800, 1000, 1200, 1500, 2000
    ]
    assert swept["worst_cap"] == 400


def test_the_worst_ceiling_is_almost_four_times_the_control_per_delivered_task():
    row = [r for r in sweep_fleet_caps(fleet=FLEET)["rows"] if r["cap"] == 400][0]
    assert row["cost_per_completed"] == pytest.approx(3917.96, abs=0.01)
    assert row["cpc_vs_control"] > 3.7


def test_a_ceiling_above_every_run_is_indistinguishable_from_the_control():
    swept = sweep_fleet_caps(fleet=FLEET)
    top = swept["rows"][-1]
    assert top["completed"] == 200
    assert top["cpc_vs_control"] == 1.0
    assert top["wasted"] == 0


def test_spend_saved_and_tasks_lost_move_together():
    rows = sweep_fleet_caps(fleet=FLEET)["rows"]
    saved = [r["spend_saved"] for r in rows]
    lost = [r["tasks_lost"] for r in rows]
    assert saved == sorted(saved, reverse=True)
    assert lost == sorted(lost, reverse=True)


def test_every_cent_saved_by_a_tight_cap_is_bought_with_a_lost_task():
    for row in sweep_fleet_caps(fleet=FLEET)["rows"]:
        if row["tasks_lost"]:
            assert row["cents_wasted_per_task_lost"] > 0


# ---------------------------------------------------------------- recovery
def test_the_recovery_modes_are_the_three_things_you_can_do():
    assert RECOVERY_MODES == ("drop", "restart", "resume")
    with pytest.raises(KeyError):
        recover(REFERENCE_RUN, cap=100, mode="pray")


def test_dropping_the_run_keeps_the_whole_bill_and_delivers_nothing():
    rows = {r["mode"]: r for r in compare_recovery(cap=1200, fleet=FLEET)["rows"]}
    assert rows["drop"]["completed"] == 0
    assert rows["drop"]["wasted"] == 74327


def test_restarting_under_the_same_ceiling_never_finishes_anything():
    rows = {r["mode"]: r for r in compare_recovery(cap=1200, fleet=FLEET)["rows"]}
    assert rows["restart"]["completed"] == 0
    assert rows["restart"]["never_completes"] == 58
    assert rows["restart"]["spend"] == 891924


def test_every_restart_attempt_bills_the_identical_amount():
    """More attempts is not slow progress. It is no progress, with an invoice."""
    rows = {r["mode"]: r for r in compare_recovery(cap=1200, fleet=FLEET)["rows"]}
    assert rows["restart"]["every_attempt_identical"] is True
    one = recover(FLEET[0], cap=200, mode="restart", max_attempts=5)
    assert one.completed is False
    assert len(set(one.attempt_spends)) == 1


def test_resuming_from_a_checkpoint_finishes_all_of_them():
    rows = {r["mode"]: r for r in compare_recovery(cap=1200, fleet=FLEET)["rows"]}
    assert rows["resume"]["completed"] == 58
    assert rows["resume"]["stuck"] == 0
    assert rows["resume"]["spend"] == 102198


def test_resume_costs_less_than_restart_by_almost_an_order_of_magnitude():
    rows = {r["mode"]: r for r in compare_recovery(cap=1200, fleet=FLEET)["rows"]}
    assert rows["restart"]["spend"] / rows["resume"]["spend"] > 8.0


def test_resume_lands_within_a_tenth_of_the_uncapped_price():
    result = compare_recovery(cap=1200, fleet=FLEET)
    resume = [r for r in result["rows"] if r["mode"] == "resume"][0]
    assert resume["total"] / result["uncapped_cost_of_the_aborted_runs"] < 1.10


def test_an_accounting_cap_admits_a_single_call_however_large_it_is():
    """The cap said 100. The bill is 910, and the run finished."""
    run = Run("wall", (
        Step("cheap", (Call("a", "llm", 2, 5, True),)),
        Step("wall", (Call("b", "tool", 1, 900, False),)),
    ))
    rec = recover(run, cap=100, mode="resume")
    assert rec.completed is True
    assert rec.spend == 910


def test_a_resume_that_knows_the_price_refuses_a_step_bigger_than_the_budget():
    run = Run("wall", (
        Step("wall", (Call("b", "tool", 1, 900, False),)),
        Step("more", (Call("c", "tool", 1, 900, False),)),
    ))
    rec = recover(run, cap=100, mode="resume", refuse_known_oversize=True)
    assert rec.stuck is True
    assert rec.completed is False
    assert rec.spend == 900  # the first one was already bought before anyone knew


def test_some_runs_cannot_be_brought_under_the_ceiling_by_any_strategy():
    tight = unsatisfiable_runs(cap=400, fleet=FLEET)
    loose = unsatisfiable_runs(cap=3000, fleet=FLEET)
    assert tight["blocked"] > 0
    assert loose["blocked"] == 0
    assert tight["blocked"] > loose["blocked"]
    assert tight["worst_step"] >= tight["largest_unit"]


def test_the_checkpoint_breakeven_is_solved_not_guessed():
    b = checkpoint_breakeven(fleet=FLEET)
    assert b["aborted_runs"] == 58
    assert b["checkpoints_written"] == 408
    assert b["exact_breakeven"] == 164
    assert b["give_up_total"] == 169168


def test_resume_stops_paying_once_a_checkpoint_costs_more_than_the_work_it_saves():
    b = checkpoint_breakeven(fleet=FLEET)
    rows = {r["overhead_per_step"]: r for r in b["rows"]}
    assert rows[160]["beats_giving_up"] is True
    assert rows[200]["beats_giving_up"] is False
    assert b["first_overhead_that_loses"] == 200


def test_checkpoint_overhead_only_ever_adds_cost():
    b = checkpoint_breakeven(fleet=FLEET)
    totals = [r["total"] for r in b["rows"]]
    assert totals == sorted(totals)


def test_restart_is_never_the_answer_at_any_overhead():
    b = checkpoint_breakeven(fleet=FLEET)
    assert b["restart_completed"] == 0
    assert all(r["beats_restart"] for r in b["rows"])


# ------------------------------------------------------------- the L0 door
def test_a_restart_re_commits_every_effect_it_already_committed():
    score = replay_effects(cap=1200, mode="restart", guarded=False, fleet=FLEET)
    assert score.duplicate_effects == 259
    assert score.duplicate_cents == 662900
    assert score.overcharge_cents == score.intended_cents


def test_a_resume_only_re_commits_the_step_that_was_in_flight():
    score = replay_effects(cap=1200, mode="resume", guarded=False, fleet=FLEET)
    assert score.duplicate_effects == 18
    assert score.duplicate_cents == 44900
    assert score.replayed_calls == 49


def test_checkpointing_cuts_the_duplicate_money_by_ninety_three_per_cent_and_not_to_zero():
    m = replay_matrix(fleet=FLEET)
    cut = 1 - m["resume_unkeyed"]["duplicate_cents"] / m["restart_unkeyed"]["duplicate_cents"]
    assert cut > 0.93
    assert m["resume_unkeyed"]["duplicate_cents"] > 0


def test_only_an_l0_key_removes_the_duplicate_entirely():
    m = replay_matrix(fleet=FLEET)
    assert m["restart_keyed"]["duplicate_cents"] == 0
    assert m["resume_keyed"]["duplicate_cents"] == 0
    assert m["restart_keyed"]["overcharge_cents"] == 0
    assert m["resume_keyed"]["overcharge_cents"] == 0


def test_the_key_does_nothing_about_the_money_a_restart_re_spends():
    """Neither mechanism covers the other failure. The L0 and L1 conclusion again."""
    rows = {r["mode"]: r for r in compare_recovery(cap=1200, fleet=FLEET)["rows"]}
    m = replay_matrix(fleet=FLEET)
    assert m["restart_keyed"]["duplicate_cents"] == 0        # L0 fixed the effect
    assert rows["restart"]["completed"] == 0                 # and not the bill


def test_a_checkpoint_does_nothing_about_the_effect_the_replayed_step_commits_twice():
    m = replay_matrix(fleet=FLEET)
    assert m["resume_unkeyed"]["duplicate_effects"] > 0


def test_dropping_the_run_commits_no_duplicate_because_it_does_nothing_at_all():
    score = replay_effects(cap=1200, mode="drop", guarded=False, fleet=FLEET)
    assert score.duplicate_effects == 0
    assert score.replayed_calls == 0


def test_the_ledger_totals_add_up_in_every_row():
    for label, row in replay_matrix(fleet=FLEET).items():
        assert row["charged_cents"] == row["intended_cents"] + row["duplicate_cents"], label
