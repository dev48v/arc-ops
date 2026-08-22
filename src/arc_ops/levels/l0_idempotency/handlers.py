"""Handlers: one with no guard at all, one wrapped in an idempotency claim.

``charge_without_key`` is the **control**, in the same spirit as the
``peeking()`` and ``oracle()`` functions the Agent Lab repos ship. It is not a
straw man and it is not dead code: it is imported by the tests, run over the
same delivery plan as the guarded handler, and it double-charges by a measured
amount. Without it, "the guard works" is an assumption. With it, the guard is
worth exactly the difference between the two effect counts.

``guarded`` is deliberately thin. Idempotency is not a property of the business
logic; it is a decorator around it. The handler underneath does not know it is
being replayed, which is the whole reason this can be retrofitted onto code you
did not write.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

from .effects import Ledger, StaleWrite
from .keys import intent_key
from .store import COMPLETED, MemoryIdempotencyStore

Request = Mapping[str, Any]
Inner = Callable[[Ledger, Request], dict[str, Any]]


@dataclass
class Outcome:
    """What the caller sees. ``executed`` is the bit that costs money."""

    status: str  # ok | replayed | in_flight | rejected
    key: str = ""
    executed: bool = False
    effect_seq: Optional[int] = None
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "key": self.key[:12],
            "executed": self.executed,
            "effect_seq": self.effect_seq,
            "detail": self.detail,
        }


# ---------------------------------------------------------------------------
# THE CONTROL -- no key, no store, no memory of anything
# ---------------------------------------------------------------------------
def charge_without_key(ledger: Ledger, request: Request) -> Outcome:
    """Charge the card. Every time it is called. That is the entire bug."""
    payload = dict(request.get("payload", {}))
    amount = int(payload.get("amount_cents", 0))
    effect = ledger.charge(request["resource"], amount, source="no-guard")
    return Outcome(status="ok", executed=True, effect_seq=effect.seq, detail="charged")


def set_status_without_key(ledger: Ledger, request: Request) -> Outcome:
    """Assign a status. NATURALLY idempotent: the state is the last write.

    No key, no store, and replaying it is still harmless -- as long as the
    replay is the most recent write. ``effects.set_state`` records every write,
    so the tests can show the write COUNT rising while the state does not move.
    """
    payload = dict(request.get("payload", {}))
    effect = ledger.set_state(
        request["resource"],
        payload.get("status"),
        version=payload.get("version"),
        guard_version=bool(payload.get("guard_version")),
    )
    return Outcome(status="ok", executed=True, effect_seq=effect.seq, detail="assigned")


def set_status_versioned(ledger: Ledger, request: Request) -> Outcome:
    """The same assignment with compare-and-set turned on."""
    payload = dict(request.get("payload", {}))
    try:
        effect = ledger.set_state(
            request["resource"],
            payload.get("status"),
            version=payload.get("version"),
            guard_version=True,
        )
    except StaleWrite as exc:
        return Outcome(status="rejected", executed=False, detail=str(exc))
    return Outcome(status="ok", executed=True, effect_seq=effect.seq, detail="assigned")


# ---------------------------------------------------------------------------
# THE GUARD
# ---------------------------------------------------------------------------
@dataclass
class GuardedHandler:
    """Claim a key, run the inner handler once, remember the result."""

    ledger: Ledger
    store: MemoryIdempotencyStore
    inner: Inner = charge_without_key
    key_fn: Callable[..., str] = intent_key
    #: When a duplicate arrives while the first attempt is still running there
    #: is no result to return yet. Answering 409 is the honest move; answering
    #: 200 with an empty body is how a caller ends up retrying forever, and
    #: running it anyway is the duplicate you just paid to prevent.
    in_flight_status: str = "in_flight"

    def __call__(self, request: Request, *, now: Optional[float] = None) -> Outcome:
        key = self.key_fn(request)
        claim = self.store.claim(key, fingerprint=key, now=now)
        if not claim.acquired:
            if claim.record.state == COMPLETED:
                prior = claim.record.result
                return Outcome(
                    status="replayed",
                    key=key,
                    executed=False,
                    effect_seq=getattr(prior, "effect_seq", None),
                    detail="served from the store",
                )
            return Outcome(
                status=self.in_flight_status,
                key=key,
                executed=False,
                detail="first attempt is still running",
            )
        try:
            outcome = self.inner(self.ledger, request)
        except Exception:
            # The effect may or may not have landed. Releasing the key assumes
            # it did not, which is the assumption that costs you a duplicate.
            self.store.release(key)
            raise
        outcome.key = key
        self.store.complete(key, outcome, now=now)
        return outcome
