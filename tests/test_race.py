"""Two workers, one key, a forced interleaving. Deterministic, not flaky."""

from __future__ import annotations

import pytest

from arc_ops.levels.l0_idempotency.demo import measure_race
from arc_ops.levels.l0_idempotency.race import compare_stores, race_claims
from arc_ops.levels.l0_idempotency.store import (
    MemoryIdempotencyStore,
    SqliteIdempotencyStore,
    UnsafeIdempotencyStore,
)

WINDOW = 3600.0


def test_check_then_act_lets_both_workers_through_every_time():
    for _ in range(5):  # deterministic, so five runs must agree
        result = race_claims(UnsafeIdempotencyStore(WINDOW), "k", workers=2)
        assert result.acquired == 2
        assert result.effects == 2
        assert result.safe is False


def test_the_atomic_claim_admits_exactly_one():
    result = race_claims(MemoryIdempotencyStore(WINDOW), "k", workers=2)
    assert result.acquired == 1 and result.replayed == 1
    assert result.effects == 1 and result.safe is True


def test_sqlite_gets_its_atomicity_from_the_unique_constraint():
    result = race_claims(SqliteIdempotencyStore(WINDOW), "k", workers=2)
    assert result.acquired == 1 and result.effects == 1


@pytest.mark.parametrize("workers", [2, 4, 8])
def test_the_atomic_claim_holds_as_the_worker_count_rises(workers):
    result = race_claims(MemoryIdempotencyStore(WINDOW), "k", workers=workers)
    assert result.acquired == 1
    assert result.replayed == workers - 1
    assert result.effects == 1


@pytest.mark.parametrize("workers", [2, 4])
def test_check_then_act_gets_worse_as_the_worker_count_rises(workers):
    result = race_claims(UnsafeIdempotencyStore(WINDOW), "k", workers=workers)
    assert result.acquired == workers, "the forced interleaving did not hold"
    assert result.effects == workers


def test_no_worker_errored_in_either_store():
    both = compare_stores(
        lambda: MemoryIdempotencyStore(WINDOW), lambda: UnsafeIdempotencyStore(WINDOW)
    )
    assert both["atomic"].errors == 0 and both["check_then_act"].errors == 0
    assert both["atomic"].safe is True and both["check_then_act"].safe is False


def test_the_demo_race_table_matches_the_direct_measurements():
    table = measure_race()
    assert table["atomic"]["effects"] == 1
    assert table["sqlite"]["effects"] == 1
    assert table["check_then_act"]["effects"] == 2
