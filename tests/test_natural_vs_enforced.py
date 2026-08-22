"""Appends need a key. Assignments do not -- but they need something else."""

from __future__ import annotations

import pytest

from arc_ops.levels.l0_idempotency.effects import Ledger, StaleWrite
from arc_ops.levels.l0_idempotency.handlers import (
    charge_without_key,
    set_status_versioned,
    set_status_without_key,
)

CHARGE = {
    "operation": "charge",
    "resource": "acct:alice/invoice:INV-1001",
    "actor": "billing-agent",
    "payload": {"amount_cents": 4200},
}
STATUS = {
    "operation": "set_status",
    "resource": "order:5501",
    "actor": "billing-agent",
    "payload": {"status": "paid"},
}


def test_an_append_replayed_three_times_leaves_three_effects():
    ledger = Ledger()
    for _ in range(3):
        charge_without_key(ledger, CHARGE)
    assert ledger.count("charge") == 3
    assert ledger.balance(CHARGE["resource"]) == 12600


def test_an_assignment_replayed_three_times_leaves_one_state():
    ledger = Ledger()
    for _ in range(3):
        set_status_without_key(ledger, STATUS)
    # The WRITES still happened; only the observable state is idempotent.
    assert ledger.count("set_state") == 3
    assert ledger.state("order:5501") == "paid"
    assert len(set(ledger.states.values())) == 1


def test_natural_idempotency_bounds_the_count_not_the_order():
    ledger = Ledger()
    ledger.set_state("order:5501", "paid", version=2)
    ledger.set_state("order:5501", "shipped", version=3)
    ledger.set_state("order:5501", "paid", version=2)  # a late replay of the first
    assert ledger.count("set_state") == 3
    assert ledger.state("order:5501") == "paid", "the order did NOT go backwards"


def test_compare_and_set_is_what_actually_makes_a_replay_safe():
    ledger = Ledger()
    ledger.set_state("order:5501", "paid", version=2, guard_version=True)
    ledger.set_state("order:5501", "shipped", version=3, guard_version=True)
    with pytest.raises(StaleWrite):
        ledger.set_state("order:5501", "paid", version=2, guard_version=True)
    assert ledger.state("order:5501") == "shipped"
    assert ledger.rejected_stale == 1


def test_the_versioned_handler_reports_the_rejection_instead_of_raising():
    ledger = Ledger()
    req = dict(STATUS, payload={"status": "shipped", "version": 3})
    assert set_status_versioned(ledger, req).status == "ok"
    stale = dict(STATUS, payload={"status": "paid", "version": 2})
    outcome = set_status_versioned(ledger, stale)
    assert outcome.status == "rejected" and outcome.executed is False
    assert ledger.state("order:5501") == "shipped"


def test_a_key_does_not_fix_ordering_and_a_version_does_not_fix_duplication():
    """The two mechanisms solve different problems and neither substitutes."""
    # A key with no version: two DIFFERENT assignments both run, order decides.
    ordered = Ledger()
    ordered.set_state("order:5501", "shipped", version=3)
    ordered.set_state("order:5501", "paid", version=2)
    assert ordered.state("order:5501") == "paid"
    # A version with no key on an APPEND: nothing to compare, so it appends.
    appended = Ledger()
    appended.charge("acct:a", 100)
    appended.charge("acct:a", 100)
    assert appended.balance("acct:a") == 200


def test_the_ledger_summary_reports_every_kind():
    ledger = Ledger()
    charge_without_key(ledger, CHARGE)
    set_status_without_key(ledger, STATUS)
    summary = ledger.summary()
    assert summary["effects"] == 2
    assert summary["by_kind"] == {"charge": 1, "set_state": 1}
    assert summary["balances"] == {CHARGE["resource"]: 4200}
