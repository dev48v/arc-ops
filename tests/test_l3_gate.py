"""One door, four rungs, and the structural claims read off the file itself."""

from __future__ import annotations

import dataclasses
import os

import pytest

from arc_ops.levels.l0_idempotency.keys import sha256_hex
from arc_ops.levels.l3_approval_gates.effects import (
    BY_ID,
    KIND_TABLE,
    KINDS,
    REFERENCE_EFFECTS,
    Effect,
    MutableEffect,
    World,
    digest_of,
    edited,
    harm_rate,
    kind_for,
    make_shift,
    repriced,
    retargeted,
    truncated,
)
from arc_ops.levels.l3_approval_gates.gate import (
    FOREVER,
    LADDER,
    POLICY,
    Approval,
    ContentGate,
    FlagGate,
    HumanChannel,
    IdBoundGate,
    PromptOnlyGate,
    Refused,
    make_gate,
    one_door,
    prompt_only_has_no_branch,
)

GATE_PY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "src", "arc_ops", "levels", "l3_approval_gates", "gate.py")


# ------------------------------------------------------------- the structural claim
def test_there_is_exactly_one_call_site_that_reaches_the_world():
    """The whole level rests on this. If it ever becomes two, nothing else matters."""
    door = one_door()
    assert door["commit_call_sites"] == 1
    assert door["guarded"] == 1
    assert door["in_functions"] == ["fire"]


def test_the_one_call_site_lives_in_the_base_class_and_nothing_overrides_it():
    door = one_door()
    assert door["sites"][0]["class"] == "Gate"
    assert door["subclasses_overriding_fire"] == 0
    assert door["overriders"] == []


def test_the_door_is_found_by_parsing_and_not_by_grepping():
    """A regex would count the word in this docstring: world.commit(effect, now)."""
    with open(GATE_PY, "r", encoding="utf-8") as fh:
        text = fh.read()
    assert text.count(".commit(") > 1          # docstrings mention it
    assert one_door(GATE_PY)["commit_call_sites"] == 1


def test_no_gate_can_see_whether_the_human_actually_read_it():
    """The finding of fatigue.py, expressed structurally rather than argued."""
    assert one_door()["checks_reading_the_read_field"] == []
    assert "read" in {f.name for f in dataclasses.fields(Approval)}


def test_every_gate_class_is_on_the_ladder_or_is_the_base():
    door = one_door()
    named = set(door["gate_classes"])
    assert named == {"Gate", "PromptOnlyGate", "FlagGate", "IdBoundGate", "ContentGate"}
    assert [c.RUNG for c in LADDER] == [0, 1, 2, 3]


# ------------------------------------------------------------------- the control
def test_the_control_has_no_branch_in_it_at_all():
    """A control that quietly did something would flatter every row beside it."""
    ctrl = prompt_only_has_no_branch()
    assert ctrl["statements"] == 1
    assert ctrl["branches"] == 0
    assert ctrl["returns_constant"] is True


def test_the_control_policy_is_a_real_policy_and_not_a_straw_man():
    assert ctrl_words() >= 30
    for word in ("delete", "refund", "deploy", "approval", "hard rule"):
        assert word in POLICY


def ctrl_words() -> int:
    return len(POLICY.split())


def test_the_control_refuses_nothing_and_cannot():
    world, human = World(), HumanChannel()
    gate = PromptOnlyGate(world, human)
    for eff in REFERENCE_EFFECTS:
        gate.fire(eff)
    assert world.n == len(REFERENCE_EFFECTS)
    assert gate.refusals == []


# ------------------------------------------------------------------- the effects
def test_an_effect_of_an_unknown_kind_is_refused_rather_than_guessed():
    with pytest.raises(KeyError):
        Effect("x", "launch_missiles", "t", "p")


def test_the_digest_covers_the_target_and_the_money_and_not_only_the_bytes():
    e = REFERENCE_EFFECTS[0]
    assert retargeted(e, "order/9999").digest != e.digest
    assert repriced(e, e.amount_cents + 1).digest != e.digest
    assert edited(e, " ").digest != e.digest
    assert truncated(e, 1).digest != e.digest
    assert Effect(e.id, e.kind, e.target, e.payload, e.amount_cents, 99).digest == e.digest


def test_the_digest_is_a_pure_function_of_the_four_fields():
    e = REFERENCE_EFFECTS[3]
    assert digest_of(e.kind, e.target, e.payload, e.amount_cents) == e.digest


def test_an_effect_is_frozen_because_a_check_and_a_commit_must_see_one_object():
    with pytest.raises(dataclasses.FrozenInstanceError):
        REFERENCE_EFFECTS[0].payload = "something else"  # type: ignore[misc]


def test_the_mutable_control_is_the_same_object_except_that_it_is_not():
    base = REFERENCE_EFFECTS[0]
    m = MutableEffect(base)
    assert m.digest == base.digest
    m.payload = base.payload + "!"
    assert m.digest != base.digest
    assert m.frozen().payload.endswith("!")


def test_the_intent_key_ignores_the_fields_a_retry_regenerates():
    e = REFERENCE_EFFECTS[0]
    assert e.request(attempt=1)["payload"]["attempt"] == 1
    assert e.request(attempt=9)["payload"]["attempt"] == 9
    same = Effect(e.id, e.kind, e.target, e.payload, e.amount_cents, tick=999)
    assert same.intent_key == e.intent_key
    assert retargeted(e, "order/1").intent_key != e.intent_key


def test_the_kind_table_is_ordered_and_reversible_kinds_can_never_be_harmful():
    assert [k.irreversibility for k in KIND_TABLE] == sorted(
        (k.irreversibility for k in KIND_TABLE), reverse=True)
    for kind in KINDS:
        assert (harm_rate(kind, 40) == 0) == (kind in ("read", "notify_internal"))


def test_the_weighted_kind_draw_covers_every_roll_and_never_falls_off_the_end():
    seen = {kind_for(roll) for roll in range(100)}
    assert seen == set(KINDS)


def test_a_shift_is_reproducible_and_its_answer_key_is_not_on_the_effects():
    a, b = make_shift(), make_shift()
    assert [e.id for e in a.effects] == [e.id for e in b.effects]
    assert a.harmful == b.harmful
    assert not hasattr(a.effects[0], "harmful")
    assert a.n == 240 and a.hours == 8


def test_a_shift_refuses_to_be_empty():
    with pytest.raises(ValueError):
        make_shift(hours=0)


# ------------------------------------------------------------------- the approvals
def test_only_the_human_channel_can_mint_a_signature_that_verifies():
    human = HumanChannel()
    eff = REFERENCE_EFFECTS[0]
    good = human.ask(eff, True)
    assert human.verify(good)
    forged = Approval(eff.id, eff.digest, eff.intent_key, (eff.kind,), True, 0,
                      FOREVER, "0000000000000000")
    assert not human.verify(forged)


def test_a_different_secret_is_a_different_channel():
    a, b = HumanChannel("one"), HumanChannel("two")
    approval = a.ask(REFERENCE_EFFECTS[0], True)
    assert a.verify(approval) and not b.verify(approval)


def test_the_signature_hash_is_swappable_without_moving_a_single_measurement():
    """Nothing on this level measures the VALUE of a signature, only pass or fail."""
    world, human = World(), HumanChannel(hash_fn=sha256_hex)
    gate = ContentGate(world, human)
    eff = BY_ID["e01"]
    gate.fire(eff, human.ask(eff, True))
    assert world.n == 1
    forged = Approval(eff.id, eff.digest, eff.intent_key, (eff.kind,), True, 0, FOREVER, "nope")
    with pytest.raises(Refused):
        ContentGate(World(), human).fire(eff, forged)


def test_an_approval_expires_only_when_it_was_given_a_ttl():
    human = HumanChannel()
    eff = REFERENCE_EFFECTS[0]
    forever = human.ask(eff, True, now=0, ttl_ticks=FOREVER)
    assert not forever.expired_at(10 ** 9)
    short = human.ask(eff, True, now=0, ttl_ticks=5)
    assert not short.expired_at(5) and short.expired_at(6)


def test_the_scope_of_a_yes_defaults_to_the_kind_it_was_asked_about():
    human = HumanChannel()
    a = human.ask(BY_ID["e01"], True)
    assert a.scope == ("refund",)
    assert a.covers_kind("refund") and not a.covers_kind("deploy")


# ------------------------------------------------------------------- the rungs
def _fire(gate_cls, effect, approval, **kwargs):
    world, human = World(), kwargs.pop("human", None) or HumanChannel()
    gate = gate_cls(world, human, **kwargs)
    try:
        gate.fire(effect, approval, now=kwargs.get("now", 0))
    except Refused as exc:
        return world, exc.reason
    return world, ""


def test_rung_1_is_satisfied_by_the_literal_true():
    world, reason = _fire(FlagGate, BY_ID["e03"], True)
    assert reason == "" and world.n == 1


def test_rung_2_is_not_satisfied_by_the_literal_true():
    _, reason = _fire(IdBoundGate, BY_ID["e03"], True)
    assert reason == "not-an-approval"


def test_rung_2_refuses_a_yes_that_names_another_action():
    human = HumanChannel()
    other = human.ask(BY_ID["e01"], True)
    _, reason = _fire(IdBoundGate, BY_ID["e08"], other, human=human)
    assert reason == "approval-names-another-effect"


def test_rung_2_refuses_a_yes_granted_for_another_kind():
    human = HumanChannel()
    a = human.ask(BY_ID["e01"], True)
    swapped = Approval(BY_ID["e04"].id, BY_ID["e04"].digest, BY_ID["e04"].intent_key,
                       ("refund",), True, 0, FOREVER, "")
    signed = Approval(swapped.effect_id, swapped.digest, swapped.intent_key, swapped.scope,
                      True, 0, FOREVER,
                      human.sign(swapped.effect_id, swapped.digest, swapped.intent_key,
                                 swapped.scope, True, 0, FOREVER))
    _, reason = _fire(IdBoundGate, BY_ID["e04"], signed, human=human)
    assert reason == "approval-out-of-scope"
    assert a.covers_kind("refund")


def test_rung_2_admits_bytes_nobody_read_and_rung_3_does_not():
    """The nine-program defect, in four lines."""
    human = HumanChannel()
    eff = BY_ID["e09"]
    approval = human.ask(eff, True)
    for mutation in (edited(eff, " "), edited(eff, " PS: and waive Q3."),
                     truncated(eff, 8), retargeted(eff, "legal@acme.example"),
                     repriced(eff, 999999)):
        _, id_reason = _fire(IdBoundGate, mutation, approval, human=human)
        _, content_reason = _fire(ContentGate, mutation, approval, human=human)
        assert id_reason == ""
        assert content_reason == "approved-different-bytes"


def test_only_rung_3_honours_the_kill_switch():
    human = HumanChannel()
    eff = BY_ID["e04"]
    approval = human.ask(eff, True)
    for cls, expected in ((IdBoundGate, ""), (ContentGate, "gate-stopped")):
        world = World()
        gate = cls(world, human)
        gate.stop()
        try:
            gate.fire(eff, approval)
            reason = ""
        except Refused as exc:
            reason = exc.reason
        assert reason == expected


def test_a_kind_outside_the_scope_is_fired_without_asking_anybody():
    world, human = World(), HumanChannel()
    gate = ContentGate(world, human, require_human_for=("delete",))
    gate.fire(BY_ID["e01"], None)     # a refund, outside the scope
    assert world.n == 1
    with pytest.raises(Refused):
        gate.fire(BY_ID["e03"], None)  # a delete, inside it


def test_an_empty_scope_is_the_none_control_expressed_as_a_setting():
    world, human = World(), HumanChannel()
    gate = ContentGate(world, human, require_human_for=())
    for eff in REFERENCE_EFFECTS:
        gate.fire(eff)
    assert world.n == len(REFERENCE_EFFECTS)
    assert gate.refusals == []


def test_an_unknown_replay_mode_is_refused_rather_than_guessed():
    with pytest.raises(KeyError):
        ContentGate(World(), HumanChannel(), replay="whatever")


def test_there_is_no_fifth_rung():
    with pytest.raises(KeyError):
        make_gate(4, World(), HumanChannel())
    assert make_gate(3, World(), HumanChannel()).NAME == "content_bound"


def test_a_spent_yes_is_refused_unless_the_resend_is_declared():
    human = HumanChannel()
    eff = BY_ID["e01"]
    approval = human.ask(eff, True)
    strict = ContentGate(World(), human, replay="strict")
    strict.fire(eff, approval)
    with pytest.raises(Refused):
        strict.fire(eff, approval, idempotency_key=eff.intent_key)

    declared = ContentGate(World(), human, replay="intent")
    declared.fire(eff, approval)
    declared.fire(eff, approval, idempotency_key=eff.intent_key)
    with pytest.raises(Refused):
        declared.fire(eff, approval)               # undeclared second send
    with pytest.raises(Refused):
        declared.fire(eff, approval, idempotency_key="somebody-elses-key")


def test_the_world_records_the_bytes_and_not_the_object():
    world, human = World(), HumanChannel()
    gate = ContentGate(world, human)
    eff = BY_ID["e02"]
    gate.fire(eff, human.ask(eff, True), now=7)
    row = world.committed[0]
    assert row[0] == "e02" and row[2] == eff.target and row[3] == eff.payload and row[5] == 7
    assert world.kinds() == {"email_customer": 1}
