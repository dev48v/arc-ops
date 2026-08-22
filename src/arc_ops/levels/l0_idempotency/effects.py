"""The world the agent touches, and a ledger that counts what happened to it.

Everything on this level is measured by counting effects, so the world has to
be something you can count. Two kinds live here, and the difference between
them is the second half of the level:

* **appends** -- ``charge``. Running it twice leaves two charges. Nothing about
  the operation can be made safe on its own; safety has to come from outside,
  from a key. This is *enforced* idempotency.
* **assignments** -- ``set_state``. Running it twice leaves one state, because
  the state is a function of the last write and not of the number of writes.
  This is *natural* idempotency, and it is genuinely free.

The trap is thinking natural idempotency means replay-safe. It bounds the
*count*, not the *order*: replay a stale assignment after a newer one and the
resource goes backwards, with no duplicate anywhere to show for it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass(frozen=True)
class Effect:
    seq: int
    kind: str
    target: str
    detail: dict[str, Any] = field(default_factory=dict)


class StaleWrite(RuntimeError):
    """A versioned assignment arrived carrying a version already superseded."""


@dataclass
class Ledger:
    """Append-only record of every effect, plus the resulting world state."""

    effects: list[Effect] = field(default_factory=list)
    balances: dict[str, int] = field(default_factory=dict)
    states: dict[str, Any] = field(default_factory=dict)
    versions: dict[str, int] = field(default_factory=dict)
    rejected_stale: int = 0

    # -- generic -----------------------------------------------------------
    def append(self, kind: str, target: str, **detail: Any) -> Effect:
        effect = Effect(seq=len(self.effects) + 1, kind=kind, target=target, detail=dict(detail))
        self.effects.append(effect)
        return effect

    def count(self, kind: Optional[str] = None, target: Optional[str] = None) -> int:
        return sum(
            1
            for e in self.effects
            if (kind is None or e.kind == kind) and (target is None or e.target == target)
        )

    # -- an APPEND: not idempotent by any construction of its own ----------
    def charge(self, account: str, amount_cents: int, **detail: Any) -> Effect:
        self.balances[account] = self.balances.get(account, 0) + int(amount_cents)
        return self.append("charge", account, amount_cents=int(amount_cents), **detail)

    def balance(self, account: str) -> int:
        return self.balances.get(account, 0)

    # -- an ASSIGNMENT: naturally idempotent in count, not in order --------
    def set_state(
        self,
        resource: str,
        value: Any,
        *,
        version: Optional[int] = None,
        guard_version: bool = False,
    ) -> Effect:
        """Write a value. Replaying leaves one state; replaying LATE reverts it.

        ``guard_version=True`` turns the assignment into a compare-and-set: a
        write carrying a version at or below the one already stored is refused.
        That is what makes an assignment safe to replay out of order, and it is
        a different mechanism from an idempotency key -- it protects ordering,
        not duplication.
        """
        if guard_version and version is not None:
            current = self.versions.get(resource)
            if current is not None and version <= current:
                self.rejected_stale += 1
                raise StaleWrite(
                    "version %s for %s is not newer than %s" % (version, resource, current)
                )
        self.states[resource] = value
        if version is not None:
            self.versions[resource] = version
        return self.append("set_state", resource, value=value, version=version)

    def state(self, resource: str) -> Any:
        return self.states.get(resource)

    # -- reporting ---------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        kinds: dict[str, int] = {}
        for e in self.effects:
            kinds[e.kind] = kinds.get(e.kind, 0) + 1
        return {
            "effects": len(self.effects),
            "by_kind": kinds,
            "balances": dict(self.balances),
            "states": dict(self.states),
            "rejected_stale": self.rejected_stale,
        }
