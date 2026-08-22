"""Run every L0 measurement and print the table. ``python -m arc_ops.levels.l0_idempotency.demo``

Nothing in here is narrated. Each block runs the real code and prints what came
back, so a number on the level page, a number in the README and a number in the
test suite are the same number or the build is wrong.
"""

from __future__ import annotations

from typing import Any

from .delivery import Call, DeliveryReport, lost_ack_plan, run_workload
from .effects import Ledger, StaleWrite
from .fixtures import KEY_PAIRS, score_all
from .handlers import GuardedHandler, charge_without_key, set_status_without_key
from .keys import fnv1a64, intent_key, payload_key
from .race import race_claims
from .store import (
    ManualClock,
    MemoryIdempotencyStore,
    SqliteIdempotencyStore,
    UnsafeIdempotencyStore,
)

WINDOW = 24 * 3600.0


#: A subscription run: eight invoices, and three of them are the same plan at
#: the same price, so three of the eight request BODIES are byte-identical.
#: That is not a contrivance; it is what a monthly billing job looks like.
AMOUNTS = (4200, 4900, 5600, 4200, 7100, 8800, 4200, 9500)


def build_workload(
    seed: int = 20260822,
    loss_rate: float = 0.35,
    *,
    stamp_request_id: bool = False,
) -> list[Call]:
    """Eight distinct intents, delivered at-least-once under a fixed loss plan.

    ``stamp_request_id`` models the very common SDK that puts a fresh uuid on
    every attempt. It changes no intent and every byte.
    """
    plan = lost_ack_plan(len(AMOUNTS), seed=seed, loss_rate=loss_rate)
    calls: list[Call] = []
    for i, (amount, attempts) in enumerate(zip(AMOUNTS, plan)):
        resource = "acct:alice/invoice:INV-%04d" % (1000 + i)
        base = {
            "operation": "charge",
            "resource": resource,
            "actor": "billing-agent",
            "payload": {"amount_cents": amount, "currency": "USD"},
        }
        variants: list[dict[str, Any]] = []
        if stamp_request_id:
            for attempt in range(attempts):
                payload = dict(base["payload"])
                payload["client_request_id"] = "req-%02d-%d" % (i, attempt)
                variants.append(dict(base, payload=payload))
        calls.append(Call(request=base, attempts=attempts, label=resource, variants=tuple(variants)))
    return calls


def _run(calls: list[Call], key_fn: Any) -> DeliveryReport:
    ledger = Ledger()
    if key_fn is None:
        return run_workload(lambda r: charge_without_key(ledger, r), ledger, calls)
    handler = GuardedHandler(
        ledger=ledger,
        store=MemoryIdempotencyStore(WINDOW),
        inner=charge_without_key,
        key_fn=key_fn,
    )
    return run_workload(handler, ledger, calls)


def measure_delivery(loss_rate: float = 0.35) -> dict[str, DeliveryReport]:
    """The same eight intents under two client behaviours and three guards.

    ``stable`` bodies expose the payload hash **collision**: three invoices
    share a body, so two charges never happen. ``stamped`` bodies expose the
    opposite failure: every attempt is a new key, so every retry charges again.
    One control, two directions, both counted.
    """
    stable = build_workload(loss_rate=loss_rate)
    stamped = build_workload(loss_rate=loss_rate, stamp_request_id=True)
    return {
        "no_guard": _run(stable, None),
        "intent_key": _run(stable, intent_key),
        "payload_key": _run(stable, payload_key),
        "payload_key_stamped": _run(stamped, payload_key),
        "intent_key_stamped": _run(stamped, intent_key),
    }


def measure_window(window: float) -> dict[str, Any]:
    """A replay after the window is a fresh call. That is what the window costs."""
    clock = ManualClock()
    ledger = Ledger()
    handler = GuardedHandler(
        ledger=ledger,
        store=MemoryIdempotencyStore(window, clock=clock),
        inner=charge_without_key,
    )
    request = {
        "operation": "charge",
        "resource": "acct:alice/invoice:INV-1001",
        "actor": "billing-agent",
        "payload": {"amount_cents": 4200},
    }
    handler(request)
    clock.advance(window / 2)
    inside = handler(request)
    clock.advance(window)
    outside = handler(request)
    return {
        "window": window,
        "inside_status": inside.status,
        "outside_status": outside.status,
        "effects": len(ledger.effects),
    }


def measure_natural_vs_enforced() -> dict[str, Any]:
    """An append and an assignment, replayed the same number of times."""
    ledger = Ledger()
    charge_req = {
        "operation": "charge",
        "resource": "acct:alice/invoice:INV-1001",
        "actor": "billing-agent",
        "payload": {"amount_cents": 4200},
    }
    status_req = {
        "operation": "set_status",
        "resource": "order:5501",
        "actor": "billing-agent",
        "payload": {"status": "paid"},
    }
    for _ in range(3):
        charge_without_key(ledger, charge_req)
        set_status_without_key(ledger, status_req)

    # ...and the failure natural idempotency does NOT cover: a stale replay.
    ordered = Ledger()
    ordered.set_state("order:5501", "paid", version=2)
    ordered.set_state("order:5501", "shipped", version=3)
    ordered.set_state("order:5501", "paid", version=2)  # a late duplicate of the first
    guarded = Ledger()
    guarded.set_state("order:5501", "paid", version=2, guard_version=True)
    guarded.set_state("order:5501", "shipped", version=3, guard_version=True)
    stale_rejected = False
    try:
        guarded.set_state("order:5501", "paid", version=2, guard_version=True)
    except StaleWrite:
        stale_rejected = True

    return {
        "charge_writes": ledger.count("charge"),
        "charge_balance": ledger.balance("acct:alice/invoice:INV-1001"),
        "status_writes": ledger.count("set_state"),
        "status_distinct_state": ledger.state("order:5501"),
        "last_write_wins_state": ordered.state("order:5501"),
        "compare_and_set_state": guarded.state("order:5501"),
        "stale_rejected": stale_rejected,
    }


def measure_race() -> dict[str, Any]:
    atomic = race_claims(MemoryIdempotencyStore(WINDOW), "k-race", workers=2)
    unsafe = race_claims(UnsafeIdempotencyStore(WINDOW), "k-race", workers=2)
    sqlite = race_claims(SqliteIdempotencyStore(WINDOW), "k-race", workers=2)
    return {
        "atomic": atomic.as_dict(),
        "check_then_act": unsafe.as_dict(),
        "sqlite": sqlite.as_dict(),
    }


def main() -> int:  # pragma: no cover - console output
    print("Arc Ops  -  L0 Idempotency  -  every number below is computed, not quoted\n")

    print("1. Key derivation over %d labelled pairs" % len(KEY_PAIRS))
    print("   %-16s %8s %14s %13s" % ("strategy", "correct", "missed dedup", "wrong dedup"))
    for score in score_all():
        print(
            "   %-16s %5d/%-3d %8d      %8d   %s"
            % (
                score.strategy,
                score.correct,
                score.total,
                score.missed_dedup,
                score.wrong_dedup,
                ",".join(score.wrong_ids) or "-",
            )
        )

    print("\n2. At-least-once delivery, one fixed loss plan")
    for name, report in measure_delivery().items():
        d = report.as_dict()
        print(
            "   %-20s intents %d  attempts %d  effects %d  dup %d  missing %d  charged %d"
            % (name, d["intents"], d["attempts"], d["effects"], d["duplicate_effects"],
               d["missing_effects"], d["charged_cents"])
        )

    print("\n3. The dedup window is a parameter, not a constant")
    print("   %s" % measure_window(600.0))

    print("\n4. Natural vs enforced idempotency")
    for k, v in measure_natural_vs_enforced().items():
        print("   %-24s %s" % (k, v))

    print("\n5. Two workers, one key")
    for name, res in measure_race().items():
        print("   %-16s %s" % (name, res))

    print("\n   fnv1a64('') = %s  (the page port is pinned to this)" % fnv1a64(""))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
