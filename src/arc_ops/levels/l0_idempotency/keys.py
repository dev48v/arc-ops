"""Idempotency keys derived from INTENT, not from payload bytes.

The whole level turns on one sentence: **the key must identify what the caller
meant, not the bytes it happened to send.** Two calls that mean the same thing
must produce the same key even when their JSON differs; two calls that mean
different things must produce different keys even when their JSON is identical.

Hashing the request body fails in *both* directions, and the two failures are
not symmetric. A missed dedup costs a duplicate effect, which is loud. A wrong
dedup costs a *missing* effect -- an invoice nobody ever charged -- and nothing
in the logs looks like an error, because the second call returned 200 carrying
the first call result. ``fixtures.KEY_PAIRS`` measures both directions.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

# The prefix is versioned on purpose: change the canonical form and every key
# already sitting in a live store would silently mean something else.
KEY_NAMESPACE = "arc-ops/l0/v1"

HashFn = Callable[[str], str]

# Field names a client regenerates on every attempt. They describe the
# *delivery*, not the intent, so they are stripped before hashing.
DEFAULT_VOLATILE_FIELDS: tuple[str, ...] = (
    "client_request_id",
    "request_id",
    "attempt",
    "retry_count",
    "sent_at",
    "timestamp",
    "trace_id",
    "nonce",
)


def sha256_hex(text: str) -> str:
    """The real key hash. 64 hex chars, collision-free for this purpose."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fnv1a64(text: str) -> str:
    """A 64-bit FNV-1a over UTF-8 bytes, as 16 hex chars.

    Not a security hash. It exists so the browser page can reproduce these keys
    character-for-character with no crypto dependency: the JS engine on that
    page is a port of this file, and the test suite pins values so it cannot
    drift.
    """
    h = 0xCBF29CE484222325
    for b in text.encode("utf-8"):
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return format(h, "016x")


def canonical(value: Any) -> str:
    """A type-tagged, length-prefixed, order-independent encoding of a value.

    Three properties matter, and each one is a bug somebody has shipped:

    * **type tags** -- ``1``, ``1.0``, ``"1"`` and ``True`` are four different
      intents. A canonicaliser that stringifies loses that distinction.
    * **sorted mapping keys** -- so ``{"a":1,"b":2}`` and ``{"b":2,"a":1}``
      encode identically. This is the direction everybody remembers.
    * **length-prefixed strings** -- so a value containing the separator cannot
      impersonate a different field layout. ``canonical_naive`` below omits the
      prefixes, and ``fixtures`` contains a pair that collides because of it.
    """
    if value is None:
        return "n"
    if isinstance(value, bool):  # before int: in Python a bool IS an int
        return "b:1" if value else "b:0"
    if isinstance(value, int):
        return "i:%d" % value
    if isinstance(value, float):
        # repr() round-trips exactly in Python 3; the tag keeps 1.0 != 1.
        return "f:" + repr(value)
    if isinstance(value, str):
        return "s:%d:%s" % (len(value), value)
    if isinstance(value, bytes):
        return "x:%d:%s" % (len(value), value.hex())
    if isinstance(value, Mapping):
        parts = ["%s=%s" % (canonical(k), canonical(value[k])) for k in sorted(value, key=repr)]
        return "d{" + ",".join(parts) + "}"
    if isinstance(value, (list, tuple)):
        # Order IS meaning in a list. Do not sort.
        return "l[" + ",".join(canonical(v) for v in value) + "]"
    if isinstance(value, (set, frozenset)):
        return "t{" + ",".join(sorted(canonical(v) for v in value)) + "}"
    raise TypeError(type(value).__name__ + " has no canonical form; convert it first")


def canonical_naive(value: Any) -> str:
    """The canonicaliser most people write: sorted keys, no types, no lengths.

    Kept as a *control*. It fixes key ordering and nothing else, and
    ``fixtures.KEY_PAIRS`` contains two genuinely different intents that it
    encodes identically.
    """
    if isinstance(value, Mapping):
        return ",".join("%s=%s" % (k, canonical_naive(value[k])) for k in sorted(value, key=repr))
    if isinstance(value, (list, tuple)):
        return ",".join(canonical_naive(v) for v in value)
    return str(value)


def nfc(value: Any) -> Any:
    """Unicode-normalise every string in a structure to NFC, recursively.

    ``"caf\\u00e9"`` and ``"cafe\\u0301"`` print identically, compare unequal,
    and hash to two different keys. Normalisation belongs in *deriving* the
    intent, not in encoding it -- which is why it lives here and not in
    ``canonical``.
    """
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, Mapping):
        return {nfc(k): nfc(v) for k, v in value.items()}
    if isinstance(value, list):
        return [nfc(v) for v in value]
    if isinstance(value, tuple):
        return tuple(nfc(v) for v in value)
    return value


def normalise_money(params: Mapping[str, Any]) -> dict[str, Any]:
    """Collapse the three ways a client spells an amount into integer cents.

    ``{"amount_cents": 4200}``, ``{"amount": 42.0}`` and ``{"amount": "42.00"}``
    are one intent. Left alone they are three keys and three charges.
    """
    out = dict(params)
    if "amount_cents" in out:
        cents = int(out.pop("amount_cents"))
    elif "amount" in out:
        raw = out.pop("amount")
        # Text-first on purpose: never float-multiply money.
        text = ("%.10f" % raw).rstrip("0") if isinstance(raw, float) else str(raw)
        whole, _, frac = text.partition(".")
        frac = (frac + "00")[:2]
        sign = -1 if whole.startswith("-") else 1
        cents = sign * (abs(int(whole or "0")) * 100 + int(frac or "0"))
    else:
        return out
    out["amount_cents"] = cents
    return out


@dataclass(frozen=True)
class Intent:
    """What the caller meant. Four fields, and none of them is a timestamp."""

    operation: str
    resource: str
    params: Mapping[str, Any] = field(default_factory=dict)
    actor: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "resource": self.resource,
            "actor": self.actor,
            "params": dict(self.params),
        }

    def canonical(self) -> str:
        return KEY_NAMESPACE + "|" + canonical(self.as_dict())


def intent_from_request(
    request: Mapping[str, Any],
    *,
    volatile_fields: Iterable[str] = DEFAULT_VOLATILE_FIELDS,
    normalise: Callable[[Mapping[str, Any]], Mapping[str, Any]] = normalise_money,
) -> Intent:
    """Build an Intent from a wire request.

    A wire request is ``{"operation", "resource", "actor", "payload"}``. The
    *resource* is the part a body hash never sees, because it lives in the URL
    path -- which is exactly why hashing the body folds two different customers
    into one charge.
    """
    drop = set(volatile_fields)
    payload = {k: v for k, v in dict(request.get("payload", {})).items() if k not in drop}
    return Intent(
        operation=nfc(str(request["operation"])),
        resource=nfc(str(request["resource"])),
        params=nfc(dict(normalise(payload))),
        actor=nfc(str(request.get("actor", ""))),
    )


def intent_key(
    request: Mapping[str, Any],
    *,
    hash_fn: HashFn = sha256_hex,
    scope: str = "",
    **kwargs: Any,
) -> str:
    """The key that works. Derived from the intent, scoped, then hashed."""
    intent = intent_from_request(request, **kwargs)
    return hash_fn(scope + "|" + intent.canonical())


def payload_key(request: Mapping[str, Any], *, hash_fn: HashFn = sha256_hex) -> str:
    """THE CONTROL. Hash the request body exactly as it arrived.

    Wrong in both directions: key order and volatile fields split one intent
    into many keys, and the absent resource path merges many intents into one.
    """
    return hash_fn(json.dumps(request.get("payload", {}), ensure_ascii=False))


def payload_key_sorted(request: Mapping[str, Any], *, hash_fn: HashFn = sha256_hex) -> str:
    """The half-fix. Sorting keys removes the ordering problem and nothing else."""
    return hash_fn(json.dumps(request.get("payload", {}), sort_keys=True, ensure_ascii=False))


def naive_canonical_key(request: Mapping[str, Any], *, hash_fn: HashFn = sha256_hex) -> str:
    """Intent-shaped, but encoded with no type tags and no length prefixes."""
    intent = intent_from_request(request)
    return hash_fn(KEY_NAMESPACE + "|" + canonical_naive(intent.as_dict()))


#: Every strategy the fixtures are scored against, worst to best.
KEY_STRATEGIES: dict[str, Callable[..., str]] = {
    "payload": payload_key,
    "payload_sorted": payload_key_sorted,
    "naive_canonical": naive_canonical_key,
    "intent": intent_key,
}
