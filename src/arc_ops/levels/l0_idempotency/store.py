"""Idempotency stores: the record of what has already been done.

Three implementations behind one interface, and the differences between them
are the point of the level:

* :class:`MemoryIdempotencyStore` -- an **atomic claim**. One critical section
  decides the winner, the way ``INSERT ... ON CONFLICT DO NOTHING`` does.
* :class:`UnsafeIdempotencyStore` -- **check-then-act**, the shape almost every
  first draft has. Read, decide, write. Two workers replaying the same key at
  the same time both read "not seen" and both proceed. ``race.py`` measures it.
* :class:`SqliteIdempotencyStore` -- the same atomic claim, but the atomicity
  comes from a ``UNIQUE`` constraint rather than a mutex, so it survives a
  restart and works across processes. stdlib ``sqlite3``, no dependency.

The **dedup window** is a constructor argument on every one of them, never a
module constant. It is a real trade-off with money on both sides: too short and
a slow retry re-executes; too long and the store grows without bound and a
genuinely-new-but-identical call (this month invoice, again next month) is
silently swallowed. Making it a parameter is what lets ``demo.py`` sweep it.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

IN_FLIGHT = "in_flight"
COMPLETED = "completed"

Clock = Callable[[], float]


@dataclass
class Record:
    """One key remembered. ``fingerprint`` is what makes a key reuse detectable."""

    key: str
    state: str
    created_at: float
    fingerprint: str = ""
    completed_at: Optional[float] = None
    result: Any = None

    def age(self, now: float) -> float:
        return now - self.created_at


@dataclass
class Claim:
    """The answer to "am I the one who runs this?"."""

    key: str
    acquired: bool
    record: Record
    replay: bool = False
    conflict: bool = False

    #: True when the previous holder finished and the caller can return its result.
    @property
    def completed(self) -> bool:
        return self.record.state == COMPLETED


class KeyReuseError(RuntimeError):
    """The same key arrived carrying a different intent.

    A real store must refuse this rather than return the earlier result: the
    caller has a bug, and answering it with somebody else receipt turns their
    bug into your silent data loss.
    """


class _BaseStore:
    """Shared policy: window arithmetic, fingerprint checking, statistics."""

    def __init__(self, window_seconds: float, *, clock: Clock = time.monotonic) -> None:
        if window_seconds <= 0:
            raise ValueError("the dedup window must be positive; it is a policy, not a flag")
        self.window_seconds = float(window_seconds)
        self._clock = clock
        self.stats = {"claims": 0, "acquired": 0, "replays": 0, "expired": 0, "conflicts": 0}

    def now(self) -> float:
        return self._clock()

    def _expired(self, record: Record, now: float) -> bool:
        return record.age(now) > self.window_seconds

    def _check_fingerprint(self, record: Record, fingerprint: str) -> None:
        if fingerprint and record.fingerprint and record.fingerprint != fingerprint:
            self.stats["conflicts"] += 1
            raise KeyReuseError(
                "key %s was first used for a different intent" % record.key
            )


class MemoryIdempotencyStore(_BaseStore):
    """Atomic-claim store held in a dict behind one lock."""

    def __init__(self, window_seconds: float, *, clock: Clock = time.monotonic) -> None:
        super().__init__(window_seconds, clock=clock)
        self._lock = threading.Lock()
        self._records: dict[str, Record] = {}
        #: A hook the race harness uses to force an interleaving. Never used in
        #: production; it exists so the concurrency demo is deterministic
        #: instead of "run it a few thousand times and hope".
        self.interleave_hook: Optional[Callable[[str], None]] = None

    # -- the one operation that matters -----------------------------------
    def claim(self, key: str, *, fingerprint: str = "", now: Optional[float] = None) -> Claim:
        now = self.now() if now is None else now
        with self._lock:
            self.stats["claims"] += 1
            record = self._records.get(key)
            if record is not None and self._expired(record, now):
                del self._records[key]
                self.stats["expired"] += 1
                record = None
            if record is not None:
                self._check_fingerprint(record, fingerprint)
                self.stats["replays"] += 1
                return Claim(key, acquired=False, record=record, replay=True)
            # The read and the write are inside the SAME critical section.
            # Split them and this class becomes UnsafeIdempotencyStore.
            record = Record(key=key, state=IN_FLIGHT, created_at=now, fingerprint=fingerprint)
            self._records[key] = record
            self.stats["acquired"] += 1
            return Claim(key, acquired=True, record=record)

    def complete(self, key: str, result: Any = None, *, now: Optional[float] = None) -> Record:
        now = self.now() if now is None else now
        with self._lock:
            record = self._records[key]
            record.state = COMPLETED
            record.completed_at = now
            record.result = result
            return record

    def release(self, key: str) -> None:
        """Give the key back after a failure that did NOT touch the world.

        Keeping an in-flight record after a connect-timeout would block every
        honest retry for the whole window. Releasing it is only safe when you
        know no effect landed -- which is exactly why "did it land?" is the
        hardest question at this level.
        """
        with self._lock:
            self._records.pop(key, None)

    def get(self, key: str, *, now: Optional[float] = None) -> Optional[Record]:
        now = self.now() if now is None else now
        with self._lock:
            record = self._records.get(key)
            if record is not None and self._expired(record, now):
                del self._records[key]
                self.stats["expired"] += 1
                return None
            return record

    def purge(self, *, now: Optional[float] = None) -> int:
        now = self.now() if now is None else now
        with self._lock:
            dead = [k for k, r in self._records.items() if self._expired(r, now)]
            for k in dead:
                del self._records[k]
            self.stats["expired"] += len(dead)
            return len(dead)

    def __len__(self) -> int:
        return len(self._records)


class UnsafeIdempotencyStore(MemoryIdempotencyStore):
    """THE CONCURRENCY CONTROL. Check, then act, with a gap in between.

    Identical interface, identical behaviour on a single thread, and a
    guaranteed double effect the moment two workers replay the same key at
    once. Nothing about the calling code changes, which is why this bug ships.
    """

    def claim(self, key: str, *, fingerprint: str = "", now: Optional[float] = None) -> Claim:
        now = self.now() if now is None else now
        # --- READ (lock held) ---
        with self._lock:
            self.stats["claims"] += 1
            record = self._records.get(key)
            if record is not None and self._expired(record, now):
                del self._records[key]
                self.stats["expired"] += 1
                record = None
        # --- the gap: any scheduler is free to run the other worker here ---
        if self.interleave_hook is not None:
            self.interleave_hook(key)
        # --- ACT (lock re-taken; the decision is already stale) ---
        with self._lock:
            if record is not None:
                self._check_fingerprint(record, fingerprint)
                self.stats["replays"] += 1
                return Claim(key, acquired=False, record=record, replay=True)
            record = Record(key=key, state=IN_FLIGHT, created_at=now, fingerprint=fingerprint)
            self._records[key] = record
            self.stats["acquired"] += 1
            return Claim(key, acquired=True, record=record)


class SqliteIdempotencyStore(_BaseStore):
    """The same atomic claim, enforced by a UNIQUE constraint.

    ``INSERT OR IGNORE`` plus ``cursor.rowcount`` is the whole mechanism: the
    database decides the winner, so it holds across processes and across a
    restart. Defaults to ``:memory:``; pass a path for the durable version.
    """

    DDL = """
    CREATE TABLE IF NOT EXISTS idempotency (
        key          TEXT PRIMARY KEY,
        state        TEXT NOT NULL,
        created_at   REAL NOT NULL,
        fingerprint  TEXT NOT NULL DEFAULT '',
        completed_at REAL,
        result       TEXT
    )
    """

    def __init__(
        self,
        window_seconds: float,
        *,
        path: str = ":memory:",
        clock: Clock = time.monotonic,
    ) -> None:
        super().__init__(window_seconds, clock=clock)
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.execute(self.DDL)
        self._lock = threading.Lock()

    def claim(self, key: str, *, fingerprint: str = "", now: Optional[float] = None) -> Claim:
        now = self.now() if now is None else now
        with self._lock:
            self.stats["claims"] += 1
            # Lazy expiry of THIS key only. A blanket sweep on every claim
            # would make the hot path scan the table, which is how an
            # idempotency store becomes the outage it was meant to prevent.
            self._conn.execute(
                "DELETE FROM idempotency WHERE key = ? AND ? - created_at > ?",
                (key, now, self.window_seconds),
            )
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO idempotency (key, state, created_at, fingerprint)"
                " VALUES (?, ?, ?, ?)",
                (key, IN_FLIGHT, now, fingerprint),
            )
            if cur.rowcount == 1:
                self.stats["acquired"] += 1
                return Claim(
                    key,
                    acquired=True,
                    record=Record(key, IN_FLIGHT, now, fingerprint),
                )
            row = self._conn.execute(
                "SELECT key, state, created_at, fingerprint, completed_at, result"
                " FROM idempotency WHERE key = ?",
                (key,),
            ).fetchone()
            record = Record(row[0], row[1], row[2], row[3], row[4], row[5])
            self._check_fingerprint(record, fingerprint)
            self.stats["replays"] += 1
            return Claim(key, acquired=False, record=record, replay=True)

    def complete(self, key: str, result: Any = None, *, now: Optional[float] = None) -> Record:
        now = self.now() if now is None else now
        with self._lock:
            self._conn.execute(
                "UPDATE idempotency SET state = ?, completed_at = ?, result = ? WHERE key = ?",
                (COMPLETED, now, None if result is None else repr(result), key),
            )
            row = self._conn.execute(
                "SELECT key, state, created_at, fingerprint, completed_at, result"
                " FROM idempotency WHERE key = ?",
                (key,),
            ).fetchone()
            return Record(row[0], row[1], row[2], row[3], row[4], row[5])

    def release(self, key: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM idempotency WHERE key = ?", (key,))

    def get(self, key: str, *, now: Optional[float] = None) -> Optional[Record]:
        now = self.now() if now is None else now
        with self._lock:
            row = self._conn.execute(
                "SELECT key, state, created_at, fingerprint, completed_at, result"
                " FROM idempotency WHERE key = ? AND ? - created_at <= ?",
                (key, now, self.window_seconds),
            ).fetchone()
            return None if row is None else Record(row[0], row[1], row[2], row[3], row[4], row[5])

    def purge(self, *, now: Optional[float] = None) -> int:
        now = self.now() if now is None else now
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM idempotency WHERE ? - created_at > ?", (now, self.window_seconds)
            )
            self.stats["expired"] += cur.rowcount
            return cur.rowcount

    def __len__(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM idempotency").fetchone()[0]


@dataclass
class ManualClock:
    """A clock you advance by hand, so window tests are exact, not flaky."""

    t: float = 0.0
    ticks: list[float] = field(default_factory=list)

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> float:
        self.t += seconds
        self.ticks.append(self.t)
        return self.t


STORES: dict[str, Callable[..., _BaseStore]] = {
    "memory": MemoryIdempotencyStore,
    "sqlite": SqliteIdempotencyStore,
    "unsafe": UnsafeIdempotencyStore,
}
