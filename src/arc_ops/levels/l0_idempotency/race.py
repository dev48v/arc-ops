"""Two workers, one key, at the same instant.

A single-threaded replay is the easy case and every store passes it. The case
that decides whether your guard is real is the one where the queue hands the
same message to two consumers -- which at-least-once delivery does routinely,
because a lease expiring is indistinguishable from a worker that died.

The harness does not "run it a lot and hope a race shows up". It forces the
interleaving with a :class:`threading.Barrier`: every worker reads before any
worker writes. That makes the failure **deterministic**, so the test suite can
assert on it instead of skipping it as flaky.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .effects import Ledger
from .store import MemoryIdempotencyStore


@dataclass
class RaceResult:
    workers: int
    acquired: int = 0
    replayed: int = 0
    errors: int = 0
    effects: int = 0
    order: list[str] = field(default_factory=list)

    @property
    def safe(self) -> bool:
        """Exactly one worker may run the effect. Anything else is a duplicate."""
        return self.acquired == 1 and self.effects == 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "workers": self.workers,
            "acquired": self.acquired,
            "replayed": self.replayed,
            "errors": self.errors,
            "effects": self.effects,
            "safe": self.safe,
        }


def race_claims(
    store: MemoryIdempotencyStore,
    key: str,
    *,
    workers: int = 2,
    ledger: Optional[Ledger] = None,
    amount_cents: int = 4200,
    account: str = "acct:alice/invoice:INV-1001",
    timeout: float = 5.0,
    force_interleave: bool = True,
) -> RaceResult:
    """Have ``workers`` threads claim the same key simultaneously.

    With ``force_interleave`` the store gap (if it has one) is held open until
    every worker has read, which is the worst-case scheduling a real broker
    will eventually hand you. An atomic store is unaffected -- its read and its
    write are one operation, so there is no gap to hold open.
    """
    ledger = ledger if ledger is not None else Ledger()
    result = RaceResult(workers=workers)
    lock = threading.Lock()
    start = threading.Barrier(workers, timeout=timeout)
    gap = threading.Barrier(workers, timeout=timeout)

    if force_interleave and hasattr(store, "interleave_hook"):
        def hook(_key: str) -> None:
            try:
                gap.wait()
            except threading.BrokenBarrierError:  # pragma: no cover - defensive
                pass

        store.interleave_hook = hook

    def worker(index: int) -> None:
        try:
            start.wait()
            claim = store.claim(key, fingerprint=key)
            if claim.acquired:
                with lock:
                    result.acquired += 1
                    result.order.append("run-%d" % index)
                ledger.charge(account, amount_cents, worker=index)
                store.complete(key, {"worker": index})
            else:
                with lock:
                    result.replayed += 1
                    result.order.append("replay-%d" % index)
        except Exception:  # pragma: no cover - surfaced through result.errors
            with lock:
                result.errors += 1

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=timeout + 1.0)

    if force_interleave and hasattr(store, "interleave_hook"):
        store.interleave_hook = None
    result.effects = ledger.count("charge", account)
    return result


def compare_stores(
    factory: Callable[[], MemoryIdempotencyStore],
    unsafe_factory: Callable[[], MemoryIdempotencyStore],
    *,
    key: str = "k-race",
    workers: int = 2,
) -> dict[str, RaceResult]:
    """Run the identical race against the atomic store and the check-then-act one."""
    return {
        "atomic": race_claims(factory(), key, workers=workers),
        "check_then_act": race_claims(unsafe_factory(), key, workers=workers),
    }
