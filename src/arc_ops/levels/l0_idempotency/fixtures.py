"""A labelled fixture set for the key-derivation question, plus its scorer.

Fourteen pairs of wire requests. Each pair carries a human label -- ``same``
means the two calls mean the same thing and MUST collapse to one key, ``differ``
means they mean different things and MUST NOT. Nothing here is asserted in
prose; ``score_strategy`` runs a key function over the whole set and counts the
two error kinds separately, because they cost completely different things:

* **missed dedup** on a ``same`` pair -> the effect happens twice.
* **wrong dedup** on a ``differ`` pair -> the second effect never happens at
  all, and the caller gets a 200 carrying somebody else result.

The second one is the reason "just hash the body" is not a small shortcut.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from .keys import KEY_STRATEGIES

Request = dict[str, Any]


def req(operation: str, resource: str, payload: Mapping[str, Any], actor: str = "billing-agent") -> Request:
    return {"operation": operation, "resource": resource, "actor": actor, "payload": dict(payload)}


@dataclass(frozen=True)
class KeyPair:
    id: str
    same: bool
    why: str
    a: Request
    b: Request

    @property
    def label(self) -> str:
        return "same" if self.same else "differ"


#: NFC vs NFD -- these two strings render identically and compare unequal.
CAFE_NFC = "Café March"    # e-acute as ONE code point
CAFE_NFD = "Café March"   # plain e + COMBINING ACUTE

INV1 = "acct:alice/invoice:INV-1001"
INV2 = "acct:alice/invoice:INV-2002"
INV3 = "acct:bob/invoice:INV-2002"

KEY_PAIRS: tuple[KeyPair, ...] = (
    # ---------------------------------------------------------------- same
    KeyPair(
        "key-order",
        True,
        "One call, serialised twice by libraries that disagree about map order.",
        req("charge", INV1, {"amount_cents": 4200, "currency": "USD", "memo": "March"}),
        req("charge", INV1, {"memo": "March", "currency": "USD", "amount_cents": 4200}),
    ),
    KeyPair(
        "nested-order",
        True,
        "Same again, one level down, where sorting the top level is not enough.",
        req("charge", INV1, {"amount_cents": 4200, "meta": {"plan": "pro", "seat": 3}}),
        req("charge", INV1, {"amount_cents": 4200, "meta": {"seat": 3, "plan": "pro"}}),
    ),
    KeyPair(
        "client-request-id",
        True,
        "The client stamps a fresh uuid on every attempt of the SAME call.",
        req("charge", INV1, {"amount_cents": 4200, "client_request_id": "4f0d-1"}),
        req("charge", INV1, {"amount_cents": 4200, "client_request_id": "9ab7-2"}),
    ),
    KeyPair(
        "sent-at",
        True,
        "A timestamp the SDK adds automatically. It describes the attempt, not the intent.",
        req("charge", INV1, {"amount_cents": 4200, "sent_at": "2026-08-22T09:00:01Z"}),
        req("charge", INV1, {"amount_cents": 4200, "sent_at": "2026-08-22T09:00:04Z"}),
    ),
    KeyPair(
        "attempt-counter",
        True,
        "The retry wrapper helpfully records which attempt this is.",
        req("charge", INV1, {"amount_cents": 4200, "attempt": 1}),
        req("charge", INV1, {"amount_cents": 4200, "attempt": 3}),
    ),
    KeyPair(
        "money-spelling",
        True,
        "Cents from the API client, a decimal string from the web form. One amount.",
        req("charge", INV1, {"amount_cents": 4200, "currency": "USD"}),
        req("charge", INV1, {"amount": "42.00", "currency": "USD"}),
    ),
    KeyPair(
        "unicode-form",
        True,
        "The same memo typed on a Mac (NFD) and on Windows (NFC). Identical on screen.",
        req("charge", INV1, {"amount_cents": 4200, "memo": CAFE_NFC}),
        req("charge", INV1, {"amount_cents": 4200, "memo": CAFE_NFD}),
    ),
    # -------------------------------------------------------------- differ
    KeyPair(
        "same-body-other-invoice",
        False,
        "Byte-identical bodies. The invoice is in the URL path, where a body hash cannot see it.",
        req("charge", INV1, {"amount_cents": 4200, "currency": "USD"}),
        req("charge", INV2, {"amount_cents": 4200, "currency": "USD"}),
    ),
    KeyPair(
        "same-body-other-account",
        False,
        "Two customers, the same monthly amount, the same body. Alice pays, Bob never does.",
        req("charge", INV2, {"amount_cents": 4200, "currency": "USD"}),
        req("charge", INV3, {"amount_cents": 4200, "currency": "USD"}),
    ),
    KeyPair(
        "same-body-other-actor",
        False,
        "A refund the customer asked for and a refund an agent issued. Same body, different act.",
        req("refund", INV1, {"amount_cents": 4200}, actor="customer"),
        req("refund", INV1, {"amount_cents": 4200}, actor="support:priya"),
    ),
    KeyPair(
        "delimiter-collision",
        False,
        "Two different field layouts that a separator-joined canonical form flattens into one string.",
        req("annotate", INV1, {"note": "x", "tag": "y"}),
        req("annotate", INV1, {"note=x,tag": "y"}),
    ),
    KeyPair(
        "list-vs-string",
        False,
        "Two tags, or one tag that happens to contain a comma. Types are meaning.",
        req("charge", INV1, {"amount_cents": 4200, "tags": ["vip", "eu"]}),
        req("charge", INV1, {"amount_cents": 4200, "tags": "vip,eu"}),
    ),
    KeyPair(
        "amount-differs",
        False,
        "The obvious case. Any strategy that fails this one is not a strategy.",
        req("charge", INV1, {"amount_cents": 4200, "currency": "USD"}),
        req("charge", INV1, {"amount_cents": 4300, "currency": "USD"}),
    ),
    KeyPair(
        "currency-differs",
        False,
        "Same number, different money.",
        req("charge", INV1, {"amount_cents": 4200, "currency": "USD"}),
        req("charge", INV1, {"amount_cents": 4200, "currency": "EUR"}),
    ),
)


@dataclass(frozen=True)
class StrategyScore:
    strategy: str
    correct: int
    missed_dedup: int
    wrong_dedup: int
    total: int
    missed_ids: tuple[str, ...]
    wrong_ids: tuple[str, ...]

    @property
    def errors(self) -> int:
        return self.missed_dedup + self.wrong_dedup

    def as_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "correct": self.correct,
            "missed_dedup": self.missed_dedup,
            "wrong_dedup": self.wrong_dedup,
            "errors": self.errors,
            "total": self.total,
            "missed_ids": list(self.missed_ids),
            "wrong_ids": list(self.wrong_ids),
        }


def score_strategy(
    key_fn: Callable[..., str],
    pairs: Sequence[KeyPair] = KEY_PAIRS,
    *,
    name: str = "",
) -> StrategyScore:
    """Run a key function over the labelled set and count both error kinds."""
    correct = missed = wrong = 0
    missed_ids: list[str] = []
    wrong_ids: list[str] = []
    for pair in pairs:
        collapsed = key_fn(pair.a) == key_fn(pair.b)
        if pair.same and collapsed:
            correct += 1
        elif pair.same:
            missed += 1
            missed_ids.append(pair.id)
        elif not collapsed:
            correct += 1
        else:
            wrong += 1
            wrong_ids.append(pair.id)
    return StrategyScore(
        strategy=name or getattr(key_fn, "__name__", "?"),
        correct=correct,
        missed_dedup=missed,
        wrong_dedup=wrong,
        total=len(pairs),
        missed_ids=tuple(missed_ids),
        wrong_ids=tuple(wrong_ids),
    )


def score_all(pairs: Sequence[KeyPair] = KEY_PAIRS) -> list[StrategyScore]:
    """Every registered strategy against the whole labelled set, worst first."""
    return [score_strategy(fn, pairs, name=name) for name, fn in KEY_STRATEGIES.items()]
