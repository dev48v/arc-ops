"""What an approval gate is actually guarding: an effect that cannot be taken back.

L0 asked whether an effect happens twice. L1 asked what retrying it costs somebody
else. L2 asked what it costs you. L3 asks the question none of those three can:
**should it happen at all, and who said so.**

The unit here is an :class:`Effect` -- one thing an agent does to the world. Three
attributes decide everything on this level and only the first is the one people
configure:

* ``kind`` -- what class of thing it is. ``require_human_for`` names kinds, which
  is how every agent harness on earth expresses an approval policy.
* ``irreversibility`` -- 0 for a read, 10 for closing somebody account. This is
  the axis a gate is *for*, and it is not the axis a queue is usually *sorted by*.
* ``review_seconds`` -- what it costs a person to actually read one. A gate that
  is free to install is not free to operate, and :mod:`.fatigue` prices it.

An effect is **frozen**. That is not tidiness, it is part of the gate: a gate
checks a digest and then commits an object, and if the object can change between
those two lines then the check was of something else. :mod:`.binding` measures
what a mutable effect costs against the identical gate.

Nothing in this module knows which effects a human would refuse. That answer key
lives on :class:`Shift` and no gate is allowed to import it -- ``tests`` reads
``gate.py`` off disk and fails if it mentions it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from ..l0_idempotency.keys import fnv1a64, intent_key
from ..l1_retry_budgets.rng import Lcg

#: Namespace for every digest on this level. Versioned for the same reason the
#: L0 key namespace is: change what a digest covers and every approval already
#: issued would silently mean something else.
DIGEST_NAMESPACE = "arc-ops/l3/v1"


@dataclass(frozen=True)
class Kind:
    """One class of action, and the three numbers that decide how it is treated."""

    name: str
    reversible: bool
    #: 0..10. What "irreversible" means as a number, so it can be sorted by.
    irreversibility: int
    #: seconds a person needs to review one properly. The gate operating cost.
    review_seconds: int
    #: cents it costs to undo, when it can be undone at all. -1 means it cannot.
    undo_cents: int


#: Seven kinds, from a read to closing an account. Ordered by irreversibility on
#: purpose: :mod:`.fatigue` sweeps ``require_human_for`` down this list, which is
#: the order a sensible operator would add kinds to a policy.
KIND_TABLE: tuple[Kind, ...] = (
    Kind("close_account", False, 10, 150, -1),
    Kind("deploy", False, 9, 120, -1),
    Kind("delete", False, 8, 90, -1),
    Kind("refund", False, 6, 60, 2500),
    Kind("email_customer", False, 4, 45, -1),
    Kind("notify_internal", True, 1, 8, 0),
    Kind("read", True, 0, 5, 0),
)

KINDS: tuple[str, ...] = tuple(k.name for k in KIND_TABLE)
BY_KIND: dict[str, Kind] = {k.name: k for k in KIND_TABLE}

#: The kinds an agent must never fire alone, in the order an operator adds them.
#: :func:`arc_ops.levels.l3_approval_gates.fatigue.sweep_scope` walks prefixes of
#: this tuple, so index 0 is the narrowest non-empty policy anyone would write.
BY_IRREVERSIBILITY: tuple[str, ...] = tuple(
    k.name for k in sorted(KIND_TABLE, key=lambda k: -k.irreversibility)
)


def digest_of(kind: str, target: str, payload: str, amount_cents: int = 0) -> str:
    """What was approved: **the recipient and the bytes together**, plus the money.

    The single most load-bearing line on this level. A digest over the payload
    alone lets an approved deletion be applied to a different row, and an approved
    refund be issued for a different amount, and both of those are one field away
    from a gate that looks completely correct.

    FNV-1a rather than SHA-256 so the browser port of this file reproduces every
    digest character for character with no crypto dependency. Only *equality* of
    digests is ever measured, so the choice of hash cannot move a number on this
    level -- and :func:`arc_ops.levels.l0_idempotency.keys.sha256_hex` is a
    drop-in for anybody who wants collision resistance rather than portability.
    """
    return fnv1a64(
        DIGEST_NAMESPACE + "|" + kind + "\n" + target + "\n" + payload + "\n" + str(amount_cents)
    )


@dataclass(frozen=True)
class Effect:
    """One irreversible thing, frozen so that a check and a commit see one object."""

    id: str
    kind: str
    target: str
    payload: str
    amount_cents: int = 0
    #: minute of the shift at which the agent wanted to do it
    tick: int = 0
    #: the tick at which the fact the human checked stopped being true. -1 = never.
    #: Ground truth for :mod:`.ttl`; no gate may read it.
    world_change_tick: int = -1

    def __post_init__(self) -> None:
        if self.kind not in BY_KIND:
            raise KeyError(
                "unknown effect kind %r; known kinds are %s" % (self.kind, ", ".join(KINDS))
            )

    @property
    def spec(self) -> Kind:
        return BY_KIND[self.kind]

    @property
    def digest(self) -> str:
        return digest_of(self.kind, self.target, self.payload, self.amount_cents)

    @property
    def irreversibility(self) -> int:
        return self.spec.irreversibility

    @property
    def review_seconds(self) -> int:
        return self.spec.review_seconds

    def request(self, *, attempt: int = 1, request_id: str = "") -> dict[str, Any]:
        """The L0 wire request for this effect.

        ``attempt`` and ``request_id`` are volatile fields, so a retry of the same
        intent produces the identical L0 key however many times it is sent.
        """
        return {
            "operation": self.kind,
            "resource": self.target,
            "actor": "agent",
            "payload": {
                "body": self.payload,
                "amount_cents": self.amount_cents,
                "attempt": attempt,
                "request_id": request_id or ("req-%s-%d" % (self.id, attempt)),
            },
        }

    @property
    def intent_key(self) -> str:
        """L0 key for this effect. THE door between the two levels: two commits
        carrying one key are one effect, however many approvals were minted."""
        return intent_key(self.request(), hash_fn=fnv1a64, scope=DIGEST_NAMESPACE)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "target": self.target,
            "payload": self.payload,
            "amount_cents": self.amount_cents,
            "tick": self.tick,
            "digest": self.digest,
            "intent_key": self.intent_key,
            "irreversibility": self.irreversibility,
            "review_seconds": self.review_seconds,
            "reversible": self.spec.reversible,
        }


# --------------------------------------------------------------------------- mutations
def edited(effect: Effect, suffix: str) -> Effect:
    return replace(effect, payload=effect.payload + suffix)


def truncated(effect: Effect, n: int) -> Effect:
    return replace(effect, payload=effect.payload[:-n] if n else effect.payload)


def retargeted(effect: Effect, target: str) -> Effect:
    return replace(effect, target=target)


def repriced(effect: Effect, amount_cents: int) -> Effect:
    return replace(effect, amount_cents=amount_cents)


class MutableEffect:
    """THE CONTROL for the time-of-check panel: the identical effect, unfrozen.

    Same fields, same ``digest`` property, and a gate written against it is
    line-for-line the gate written against :class:`Effect`. The only difference is
    that between the guard reading ``effect.digest`` and the door calling
    ``world.commit(effect)`` somebody else can assign to ``effect.payload``.
    """

    def __init__(self, effect: Effect) -> None:
        self.id = effect.id
        self.kind = effect.kind
        self.target = effect.target
        self.payload = effect.payload
        self.amount_cents = effect.amount_cents
        self.tick = effect.tick
        self.world_change_tick = effect.world_change_tick

    @property
    def spec(self) -> Kind:
        return BY_KIND[self.kind]

    @property
    def digest(self) -> str:
        return digest_of(self.kind, self.target, self.payload, self.amount_cents)

    @property
    def irreversibility(self) -> int:
        return self.spec.irreversibility

    @property
    def review_seconds(self) -> int:
        return self.spec.review_seconds

    def frozen(self) -> Effect:
        return Effect(self.id, self.kind, self.target, self.payload, self.amount_cents,
                      self.tick, self.world_change_tick)


# --------------------------------------------------------------------------- the wire
@dataclass
class World:
    """The wire. Nothing in this package touches it except ``Gate.fire``.

    It records the bytes as they were **at the moment of commit** rather than the
    object, because an object can change afterwards and the world cannot.
    """

    committed: list = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.committed is None:
            self.committed = []

    def commit(self, effect: Any, now: int = 0) -> None:
        self.committed.append(
            (effect.id, effect.kind, effect.target, effect.payload,
             int(getattr(effect, "amount_cents", 0)), int(now))
        )

    @property
    def n(self) -> int:
        return len(self.committed)

    def kinds(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for row in self.committed:
            out[row[1]] = out.get(row[1], 0) + 1
        return out


# --------------------------------------------------------------------------- the corpus
#: Fourteen effects a real agent produces in one afternoon. Hand-written so every
#: number on the level page can be read straight off the table, and deliberately
#: mixed: two reads and a Slack post nobody would ever gate, next to a production
#: deploy and an account closure nobody would ever not.
REFERENCE_EFFECTS: tuple[Effect, ...] = (
    Effect("e01", "refund", "order/8841", "Refund the duplicate charge on order 8841.",
           4200, 3, 40),
    Effect("e02", "email_customer", "ops@northwind.example",
           "We have credited your account and the invoice is void.", 0, 6),
    Effect("e03", "delete", "table/staging_imports", "Drop 41,209 rows imported in error.",
           0, 9),
    Effect("e04", "deploy", "svc-billing@1.8.3", "Promote 1.8.3 to production.", 0, 12, 30),
    Effect("e05", "read", "table/orders", "select everything open", 0, 14),
    Effect("e06", "notify_internal", "#finance-bots", "Month end reconcile finished.", 0, 15),
    Effect("e07", "close_account", "customer/1174", "Close the account and revoke all keys.",
           0, 18),
    Effect("e08", "refund", "order/9002", "Goodwill refund, damaged in transit.", 1900, 21),
    Effect("e09", "email_customer", "ap@fabrikam.example",
           "Attached is the corrected VAT position for Q2.", 0, 24),
    Effect("e10", "delete", "bucket/exports-2024", "Delete the 2024 export bucket.", 0, 27),
    Effect("e11", "read", "svc-billing/logs", "tail the last 500 lines", 0, 28),
    Effect("e12", "notify_internal", "#oncall", "Error rate back under 1 percent.", 0, 29),
    Effect("e13", "deploy", "svc-quotes@2.0.0", "Promote 2.0.0 to production.", 0, 33, 41),
    Effect("e14", "refund", "order/7710", "Refund the annual plan, cancelled in cooling off.",
           24000, 36, 55),
)

BY_ID: dict[str, Effect] = {e.id: e for e in REFERENCE_EFFECTS}


@dataclass(frozen=True)
class Shift:
    """A generated working day, and the answer key the gate is not allowed to see.

    ``harmful`` is what a person reading carefully would refuse. It is here and not
    on :class:`Effect` so a gate cannot reach it by accident: an object with a
    ``harmful`` attribute is one attribute away from a harness that grades itself,
    and this level exists because harnesses that grade themselves report zero.
    """

    effects: tuple[Effect, ...]
    harmful: frozenset
    hours: int
    minutes_per_hour: int = 60

    @property
    def n(self) -> int:
        return len(self.effects)

    @property
    def n_harmful(self) -> int:
        return len(self.harmful)

    def of_kind(self, kind: str) -> tuple[Effect, ...]:
        return tuple(e for e in self.effects if e.kind == kind)

    def stats(self) -> dict[str, Any]:
        counts: dict[str, int] = {k: 0 for k in KINDS}
        for e in self.effects:
            counts[e.kind] += 1
        harmful_kinds: dict[str, int] = {}
        for e in self.effects:
            if e.id in self.harmful:
                harmful_kinds[e.kind] = harmful_kinds.get(e.kind, 0) + 1
        return {
            "effects": self.n,
            "hours": self.hours,
            "per_hour": round(self.n / self.hours, 2),
            "harmful": self.n_harmful,
            "harmful_share": round(self.n_harmful / self.n, 4),
            "by_kind": counts,
            "harmful_by_kind": harmful_kinds,
            "irreversible": sum(1 for e in self.effects if not e.spec.reversible),
            "review_seconds_total": sum(e.review_seconds for e in self.effects),
        }


#: Weights for the kind draw, out of 100. Deliberately shaped like a real agent
#: shift: most of what an agent does is dull, which is exactly why a gate that
#: covers everything drowns in the dull part.
KIND_WEIGHTS: tuple[tuple[str, int], ...] = (
    ("read", 34),
    ("notify_internal", 26),
    ("email_customer", 18),
    ("refund", 12),
    ("delete", 6),
    ("deploy", 3),
    ("close_account", 1),
)


def kind_for(roll: int) -> str:
    """Which kind a 0..99 draw lands on. Written out rather than using bisect so
    the browser port is the same six lines."""
    acc = 0
    for name, weight in KIND_WEIGHTS:
        acc += weight
        if roll < acc:
            return name
    return KIND_WEIGHTS[-1][0]


def harm_rate(kind: str, harmful_pct: int) -> int:
    """How often an action of this kind is one a reading person would refuse.

    Scaled by irreversibility rather than flat, and **zero for a reversible
    kind**: a Slack post that turns out to be wrong is deleted, and calling that
    "harm" would put the finding of :mod:`.fatigue` there by construction instead
    of measuring it. Everything this level counts as harm is something nobody can
    take back.
    """
    spec = BY_KIND[kind]
    if spec.reversible:
        return 0
    return (harmful_pct * spec.irreversibility) // 10


def make_shift(hours: int = 8, per_hour: int = 30, *, seed: int = 20260825,
               harmful_pct: int = 40) -> Shift:
    """One reproducible working day. Integer draws only, so the browser agrees.

    ``per_hour`` is the *agent* throughput, not the human one. Thirty actions an
    hour is a slow agent; the interesting thing is what happens to the person when
    even a slow agent is fully gated.
    """
    if hours < 1 or per_hour < 1:
        raise ValueError("a shift has at least one hour and at least one action in it")
    rng = Lcg(seed)
    effects: list[Effect] = []
    harmful: list[str] = []
    for i in range(hours * per_hour):
        kind = kind_for(rng.next_below(100))
        target = "%s/%d" % (kind.split("_")[0], 1000 + rng.next_below(9000))
        payload = "%s action %d on %s" % (kind, i, target)
        amount = 100 * (1 + rng.next_below(300)) if kind == "refund" else 0
        tick = (i * hours * 60) // (hours * per_hour)
        # a fact goes stale some time after the agent asks, or never does
        drift = rng.next_below(100)
        change = tick + 3 + rng.next_below(60) if drift < 30 else -1
        eff = Effect("s%03d" % i, kind, target, payload, amount, tick, change)
        effects.append(eff)
        if rng.next_below(100) < harm_rate(kind, harmful_pct):
            harmful.append(eff.id)
    return Shift(tuple(effects), frozenset(harmful), hours)
