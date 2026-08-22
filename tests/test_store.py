"""The store: claiming, completing, the window, and key reuse."""

from __future__ import annotations

import pytest

from arc_ops.levels.l0_idempotency.store import (
    COMPLETED,
    IN_FLIGHT,
    KeyReuseError,
    ManualClock,
    MemoryIdempotencyStore,
    SqliteIdempotencyStore,
    UnsafeIdempotencyStore,
)

STORES = ("memory", "sqlite", "unsafe")


def make(kind, window=100.0, clock=None):
    clock = clock or ManualClock()
    if kind == "memory":
        return MemoryIdempotencyStore(window, clock=clock), clock
    if kind == "sqlite":
        return SqliteIdempotencyStore(window, clock=clock), clock
    return UnsafeIdempotencyStore(window, clock=clock), clock


@pytest.mark.parametrize("kind", STORES)
def test_first_claim_wins_and_second_replays(kind):
    store, _ = make(kind)
    first = store.claim("k")
    second = store.claim("k")
    assert first.acquired is True and second.acquired is False
    assert second.replay is True
    assert second.record.state == IN_FLIGHT


@pytest.mark.parametrize("kind", STORES)
def test_completing_a_claim_makes_the_replay_serveable(kind):
    store, _ = make(kind)
    store.claim("k")
    store.complete("k", "receipt-1")
    replay = store.claim("k")
    assert replay.completed is True
    assert replay.record.state == COMPLETED


@pytest.mark.parametrize("kind", STORES)
def test_a_released_key_can_be_claimed_again(kind):
    store, _ = make(kind)
    store.claim("k")
    store.release("k")
    assert store.claim("k").acquired is True


@pytest.mark.parametrize("kind", STORES)
def test_the_window_is_a_parameter_and_it_expires(kind):
    clock = ManualClock()
    store, _ = make(kind, window=60.0, clock=clock)
    store.claim("k")
    store.complete("k", "r")
    clock.advance(30)
    assert store.claim("k").acquired is False, "expired inside its own window"
    clock.advance(31)
    assert store.claim("k").acquired is True, "the window never expired"


@pytest.mark.parametrize("kind", STORES)
def test_two_windows_disagree_about_the_same_replay(kind):
    """Same key, same delay, different policy -- one dedups and one does not."""
    clock_a, clock_b = ManualClock(), ManualClock()
    short, _ = make(kind, window=10.0, clock=clock_a)
    long_, _ = make(kind, window=1000.0, clock=clock_b)
    short.claim("k")
    long_.claim("k")
    clock_a.advance(100)
    clock_b.advance(100)
    assert short.claim("k").acquired is True
    assert long_.claim("k").acquired is False


@pytest.mark.parametrize("kind", STORES)
def test_a_non_positive_window_is_refused(kind):
    with pytest.raises(ValueError):
        make(kind, window=0.0)


@pytest.mark.parametrize("kind", STORES)
def test_reusing_a_key_for_a_different_intent_raises(kind):
    store, _ = make(kind)
    store.claim("k", fingerprint="intent-a")
    with pytest.raises(KeyReuseError):
        store.claim("k", fingerprint="intent-b")


@pytest.mark.parametrize("kind", STORES)
def test_purge_removes_only_what_the_window_says(kind):
    clock = ManualClock()
    store, _ = make(kind, window=50.0, clock=clock)
    store.claim("old")
    clock.advance(60)
    store.claim("new")
    assert store.purge() == 1
    assert store.get("new") is not None
    assert store.get("old") is None


@pytest.mark.parametrize("kind", STORES)
def test_statistics_add_up(kind):
    store, _ = make(kind)
    store.claim("a")
    store.claim("a")
    store.claim("b")
    assert store.stats["claims"] == 3
    assert store.stats["acquired"] == 2
    assert store.stats["replays"] == 1


def test_sqlite_store_survives_a_reconnect_to_the_same_file(tmp_path):
    path = str(tmp_path / "idem.sqlite3")
    clock = ManualClock()
    first = SqliteIdempotencyStore(3600.0, path=path, clock=clock)
    first.claim("k")
    first.complete("k", "receipt")
    reopened = SqliteIdempotencyStore(3600.0, path=path, clock=clock)
    claim = reopened.claim("k")
    assert claim.acquired is False and claim.record.state == COMPLETED


def test_the_unsafe_store_is_interface_identical_on_one_thread():
    """It only fails concurrently -- which is precisely why it ships."""
    safe, _ = make("memory")
    unsafe, _ = make("unsafe")
    for store in (safe, unsafe):
        assert store.claim("k").acquired is True
        assert store.claim("k").acquired is False
