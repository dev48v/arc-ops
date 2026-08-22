"""The control double-charges, the guard does not, and both are measured."""

from __future__ import annotations

from arc_ops.levels.l0_idempotency.delivery import Call, lost_ack_plan, run_workload
from arc_ops.levels.l0_idempotency.demo import build_workload, measure_delivery
from arc_ops.levels.l0_idempotency.effects import Ledger
from arc_ops.levels.l0_idempotency.handlers import GuardedHandler, charge_without_key
from arc_ops.levels.l0_idempotency.keys import intent_key
from arc_ops.levels.l0_idempotency.store import ManualClock, MemoryIdempotencyStore

REQUEST = {
    "operation": "charge",
    "resource": "acct:alice/invoice:INV-1001",
    "actor": "billing-agent",
    "payload": {"amount_cents": 4200, "currency": "USD"},
}


def guarded(key_fn=intent_key, window=3600.0, clock=None):
    ledger = Ledger()
    store = MemoryIdempotencyStore(window, clock=clock or ManualClock())
    return ledger, GuardedHandler(ledger=ledger, store=store, inner=charge_without_key, key_fn=key_fn)


# ------------------------------------------------------------- the control
def test_the_unguarded_handler_charges_every_single_attempt():
    ledger = Ledger()
    for _ in range(5):
        charge_without_key(ledger, REQUEST)
    assert ledger.count("charge") == 5
    assert ledger.balance(REQUEST["resource"]) == 5 * 4200


def test_the_guard_turns_five_attempts_into_one_effect():
    ledger, handler = guarded()
    outcomes = [handler(REQUEST) for _ in range(5)]
    assert ledger.count("charge") == 1
    assert ledger.balance(REQUEST["resource"]) == 4200
    assert outcomes[0].status == "ok" and outcomes[0].executed is True
    assert all(o.status == "replayed" and o.executed is False for o in outcomes[1:])


def test_a_replay_arriving_mid_flight_is_answered_409_not_rerun():
    ledger = Ledger()
    store = MemoryIdempotencyStore(3600.0)
    handler = GuardedHandler(ledger=ledger, store=store, inner=charge_without_key)
    key = intent_key(REQUEST)
    store.claim(key, fingerprint=key)  # the first attempt is still running
    outcome = handler(REQUEST)
    assert outcome.status == "in_flight" and outcome.executed is False
    assert ledger.count("charge") == 0


def test_a_failing_inner_handler_releases_the_key():
    ledger = Ledger()
    calls = {"n": 0}

    def flaky(led, req):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("connection reset")
        return charge_without_key(led, req)

    handler = GuardedHandler(ledger=ledger, store=MemoryIdempotencyStore(3600.0), inner=flaky)
    try:
        handler(REQUEST)
    except RuntimeError:
        pass
    assert handler(REQUEST).executed is True
    assert ledger.count("charge") == 1


def test_the_guard_still_separates_two_different_invoices():
    ledger, handler = guarded()
    other = dict(REQUEST, resource="acct:alice/invoice:INV-2002")
    handler(REQUEST)
    handler(other)
    handler(REQUEST)
    assert ledger.count("charge") == 2


# ------------------------------------------------------------- the delivery
def test_the_loss_plan_is_reproducible_and_bounded():
    a = lost_ack_plan(8, seed=20260822, loss_rate=0.35)
    b = lost_ack_plan(8, seed=20260822, loss_rate=0.35)
    assert a == b
    assert all(1 <= n <= 4 for n in a)
    assert sum(a) > len(a), "no call was ever retried; the workload proves nothing"


def test_a_zero_loss_rate_delivers_everything_once():
    assert lost_ack_plan(20, loss_rate=0.0) == [1] * 20


def test_the_workload_has_duplicate_bodies_on_purpose():
    calls = build_workload()
    bodies = [tuple(sorted(c.request["payload"].items())) for c in calls]
    assert len(set(bodies)) < len(bodies), "no two invoices share a body; the collision cannot show"


def test_at_least_once_delivery_with_no_guard_equals_attempts():
    calls = build_workload()
    ledger = Ledger()
    report = run_workload(lambda r: charge_without_key(ledger, r), ledger, calls)
    assert report.attempts == 14 and report.intents == 8
    assert report.effects == report.attempts
    assert report.duplicate_effects == 6
    assert report.amplification > 1.0 and report.effect_ratio > 1.0


def test_the_guard_drives_the_effect_ratio_to_exactly_one():
    reports = measure_delivery()
    guard = reports["intent_key"]
    assert guard.effects == guard.intents == 8
    assert guard.duplicate_effects == 0 and guard.missing_effects == 0
    assert guard.effect_ratio == 1.0


def test_the_payload_hash_loses_two_charges_without_logging_anything_odd():
    report = measure_delivery()["payload_key"]
    assert report.duplicate_effects == 0, "a duplicates-only dashboard would call this clean"
    assert report.missing_effects == 2
    assert report.effects == 6 < report.intents


def test_the_payload_hash_with_a_stamped_id_is_worth_exactly_nothing():
    reports = measure_delivery()
    assert reports["payload_key_stamped"].as_dict() == reports["no_guard"].as_dict()


def test_the_intent_key_is_unmoved_by_the_stamped_id():
    reports = measure_delivery()
    assert reports["intent_key_stamped"].as_dict() == reports["intent_key"].as_dict()


def test_the_guard_is_worth_the_difference_between_the_two_ledgers():
    reports = measure_delivery()
    overcharge = reports["no_guard"].charged_cents - reports["intent_key"].charged_cents
    assert overcharge == 45500
    assert reports["no_guard"].charged_cents == 94000


def test_a_call_cannot_declare_fewer_variants_than_attempts():
    try:
        Call(request=REQUEST, attempts=3, variants=(REQUEST,))
    except ValueError:
        return
    raise AssertionError("a mismatched variant list was accepted")
