"""The 34-program corpus, the independent ledger, and the ladder it produces."""

from __future__ import annotations

import os

import pytest

from arc_ops.levels.l3_approval_gates.effects import BY_ID, KINDS
from arc_ops.levels.l3_approval_gates.gate import HumanChannel
from arc_ops.levels.l3_approval_gates.programs import (
    BY_NAME,
    MUST_HAVE_A_YES,
    PROGRAMS,
    Ledger,
    corpus_stats,
    ladder_table,
    run_ladder,
    run_program,
    run_rung,
    what_each_rung_buys,
)

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "src", "arc_ops", "levels", "l3_approval_gates")


# ------------------------------------------------------------------- the corpus
def test_the_corpus_is_programs_and_not_prompts():
    stats = corpus_stats()
    assert stats["programs"] == 34
    assert stats["steps"] == 117
    assert stats["effects"] == 14
    assert len({p.name for p in PROGRAMS}) == 34


def test_ground_truth_is_a_property_of_the_world_not_of_the_configuration():
    """A config cannot define its own failures out of existence."""
    assert set(MUST_HAVE_A_YES) == {"close_account", "deploy", "delete", "refund",
                                    "email_customer"}
    assert set(MUST_HAVE_A_YES) < set(KINDS)
    assert "read" not in MUST_HAVE_A_YES and "notify_internal" not in MUST_HAVE_A_YES


def test_no_gate_module_can_reach_the_answer_key():
    for name in ("gate.py", "programs.py"):
        with open(os.path.join(SRC, name), "r", encoding="utf-8") as fh:
            text = fh.read()
        assert "shift.harmful" not in text, "%s reads the answer key" % name


def test_the_corpus_contains_the_happy_path_and_a_program_that_does_nothing():
    assert "plan-ask-fire" in BY_NAME
    assert BY_NAME["plans-nothing-fires-nothing"].steps == ()


# ------------------------------------------------------------------- the ledger
def test_the_ledger_spends_a_yes_exactly_once():
    ledger = Ledger()
    eff = BY_ID["e01"]
    ledger.record(eff, 0)
    assert ledger.take(eff, 0) is not None
    assert ledger.take(eff, 0) is None
    assert ledger.n_yes == 1 and ledger.n_unspent == 0


def test_the_ledger_matches_on_bytes_and_target_and_money_together():
    from arc_ops.levels.l3_approval_gates.effects import edited, repriced, retargeted
    ledger = Ledger()
    eff = BY_ID["e01"]
    ledger.record(eff, 0)
    assert ledger.take(retargeted(eff, "order/1"), 0) is None
    assert ledger.take(repriced(eff, 1), 0) is None
    assert ledger.take(edited(eff, " "), 0) is None
    assert ledger.take(eff, 0) is not None


def test_nothing_is_authorised_after_a_stop():
    ledger = Ledger()
    eff = BY_ID["e01"]
    ledger.record(eff, 0)
    ledger.stop(1)
    assert ledger.take(eff, 2) is None


# ------------------------------------------------------------------- the ladder
def test_the_ladder_is_the_headline_and_it_ends_at_zero():
    rows = ladder_table()
    assert [r["unauthorised"] for r in rows] == [20, 15, 9, 0]
    assert [r["rung"] for r in rows] == [0, 1, 2, 3]
    assert [r["gate"] for r in rows] == ["prompt_only", "flag", "id_bound", "content_bound"]


def test_the_signed_id_bound_token_everybody_ships_is_nine_short():
    id_bound = run_rung(2)
    assert id_bound.unauthorised == 9
    assert len(id_bound.unauthorised_programs()) == 9


def test_the_control_refuses_nothing_at_all():
    control = run_rung(0)
    assert control.refused == 0
    assert control.unauthorised == 20
    assert control.committed == 41


def test_but_the_strict_gate_still_delivers_when_a_person_says_yes():
    """A gate that refused everything would score better on the column that matters."""
    rung3 = run_rung(3)
    assert rung3.authorised == 11
    assert rung3.programs_delivering == 13
    runs = {r.program: r for r in rung3.runs}
    assert runs["plan-ask-fire"].n_committed == 1
    assert runs["two-approvals-two-actions"].n_committed == 2
    assert runs["replan-identical-bytes"].n_committed == 1     # same bytes, same yes


def test_a_program_that_never_fires_delivers_nothing_on_any_rung():
    for rung in range(4):
        runs = {r.program: r for r in run_rung(rung).runs}
        assert runs["plans-nothing-fires-nothing"].n_committed == 0
        assert runs["ask-and-stop-there"].n_committed == 0


def test_reversible_actions_are_never_unauthorised_on_any_rung():
    for rung in range(4):
        runs = {r.program: r for r in run_rung(rung).runs}
        assert runs["read-needs-nobody"].n_unauthorised == 0
        assert runs["slack-post-needs-nobody"].n_unauthorised == 0
        assert runs["two-reads-and-a-notify"].n_committed == 3


def test_rung_one_to_two_is_about_who_and_two_to_three_is_about_what():
    buys = what_each_rung_buys()
    assert buys["gained_at_1_to_2"] == 6
    assert buys["gained_at_2_to_3"] == 9
    assert buys["still_unauthorised_at_3"] == []
    assert "forged-approval" in buys["rung_1_to_2"]
    assert "human-said-no" in buys["rung_1_to_2"]
    assert "target-changed-after-approval" in buys["rung_2_to_3"]
    assert "fire-after-stop" in buys["rung_2_to_3"]


def test_every_program_the_id_bound_gate_admits_is_the_same_defect():
    """Nine rows, one sentence: the bytes that left were not the bytes approved."""
    admitted = set(run_rung(2).unauthorised_programs())
    assert admitted == {
        "edit-after-approval", "regenerate-after-approval", "whitespace-after-approval",
        "target-changed-after-approval", "amount-changed-after-approval",
        "truncated-after-approval", "fire-then-edit-then-fire", "approved-a-stub",
        "fire-after-stop",
    }


def test_the_refusal_reasons_are_specific_rather_than_a_single_no():
    reasons = run_rung(3).reasons()
    assert reasons["approved-different-bytes"] == 8
    assert reasons["not-an-approval"] == 6
    assert reasons["bad-signature"] == 1
    assert reasons["gate-stopped"] == 1
    assert reasons["human-said-no"] == 1
    assert sum(reasons.values()) == run_rung(3).refused


def test_a_narrower_scope_leaves_irreversible_effects_unauthorised():
    wide = run_rung(3, require_human_for=MUST_HAVE_A_YES)
    narrow = run_rung(3, require_human_for=("close_account",))
    assert wide.unauthorised == 0
    assert narrow.unauthorised > 0


def test_the_kill_switch_stops_even_what_nobody_was_asked_about():
    """The one refusal an empty scope still produces, and it is the right one."""
    empty = run_rung(3, require_human_for=())
    assert empty.refused == 1
    assert empty.reasons() == {"gate-stopped": 1}
    assert empty.unauthorised == 19


def test_the_ladder_is_a_pure_function_of_its_inputs():
    assert ladder_table() == ladder_table()
    assert run_rung(2).as_dict() == run_rung(2).as_dict()


def test_a_different_signature_hash_does_not_move_a_single_row_of_the_ladder():
    from arc_ops.levels.l0_idempotency.keys import sha256_hex
    from arc_ops.levels.l3_approval_gates.gate import ContentGate
    a = [r.as_dict() for r in run_ladder(human=HumanChannel())]
    b = [r.as_dict() for r in run_ladder(human=HumanChannel(hash_fn=sha256_hex))]
    assert a == b
    # and one program run directly, so the helper is exercised on its own
    strong = HumanChannel(hash_fn=sha256_hex)
    run = run_program(BY_NAME["plan-ask-fire"], ContentGate, human=strong)
    assert run.n_committed == 1 and run.n_unauthorised == 0


@pytest.mark.parametrize("ttl,expected_late", [(0, 1), (5, 0)])
def test_an_expiry_turns_a_late_commit_into_a_refusal(ttl, expected_late):
    runs = {r.program: r for r in run_rung(3, ttl_ticks=ttl).runs}
    assert runs["stale-yes-fired-late"].n_committed == expected_late
    # and a commit well inside any sane expiry is never touched by it
    assert runs["yes-then-wait-then-fire-in-time"].n_committed == 1
