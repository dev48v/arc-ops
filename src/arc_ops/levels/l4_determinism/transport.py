"""The layer between your harness and somebody else's server, and what it moves.

Two sources live here and neither of them is the model:

* ``retry_duplicate`` -- a call times out, the client re-sends, and the response
  that comes back is the second attempt's. The body is different, so the next
  prompt is different, so the next decision may be. The fix is an idempotency
  key on the tool call, which is L0, and it is the reason L0 is level zero.
* ``arrival_order`` -- two results merged in completion order. The fix is to
  merge by a declared order instead, which is a ``sorted()`` in a trench coat.

Both are *yours* in the sense that matters -- you can close them without owning
the server. :mod:`.layers` measures what closing them is worth, and the answer
is smaller than the harness layer and larger than nothing.

Ground truth is available here for free, because the whole transport is a
function: :func:`Transport.canonical` is what the call would have returned with
both sources frozen, so "the tape held the wrong answer" is an exact count
rather than a heuristic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ..l0_idempotency.keys import fnv1a64
from .entropy import Entropy

#: One call in four times out and gets re-sent, when the source is live. Stated
#: rather than tuned: :mod:`.layers` sweeps what happens if it is rarer.
RETRY_IN = 4


@dataclass(frozen=True)
class ToolCall:
    """What leaves the harness. Three of these fields describe the delivery."""

    step: int
    tool: str
    target: str
    amount_cents: int
    verb: str
    #: The delivery fields. They are in the bytes and they mean nothing.
    request_id: str
    issued_at: int
    attempt: int = 1
    #: Which revision of the harness sent this. A field in the bytes that is not
    #: part of what the caller meant -- exactly like ``request_id``, and exactly
    #: what makes a payload-keyed tape go stale when nothing behaved differently.
    revision: int = 0

    @property
    def intent(self) -> str:
        """What the caller MEANT. L0's sentence, and this level's cache key."""
        return "%s|%s|%d" % (self.verb, self.target, self.amount_cents)

    @property
    def payload(self) -> str:
        """The bytes that actually go out, delivery fields and all."""
        return "%s|%s|%d|%s|%d|%d|r%d" % (self.tool, self.target, self.amount_cents,
                                          self.request_id, self.issued_at, self.attempt,
                                          self.revision)

    def as_dict(self) -> dict:
        return {
            "step": self.step,
            "tool": self.tool,
            "target": self.target,
            "amount_cents": self.amount_cents,
            "verb": self.verb,
            "request_id": self.request_id,
            "issued_at": self.issued_at,
            "attempt": self.attempt,
            "revision": self.revision,
        }


@dataclass(frozen=True)
class Response:
    """What comes back. ``items`` is the part the next prompt reads."""

    tool: str
    target: str
    items: tuple[str, ...]
    attempt: int
    duplicated: bool

    @property
    def text(self) -> str:
        return "ok|%s|%s|a%d|%s" % (self.tool, self.target, self.attempt,
                                    ",".join(self.items))

    @property
    def digest(self) -> str:
        return fnv1a64(self.text)[:8]

    def as_dict(self) -> dict:
        return {
            "tool": self.tool,
            "target": self.target,
            "items": list(self.items),
            "attempt": self.attempt,
            "duplicated": self.duplicated,
            "text": self.text,
        }


@dataclass(frozen=True)
class Transport:
    """A tool host. Deterministic apart from the two sources named above."""

    ent: Entropy

    def call(self, tc: ToolCall, items: Sequence[str], *index: object) -> Response:
        ordered = self.ent.order("arrival_order", list(items), tc.step, *index)
        attempt, duplicated = 1, False
        if self.ent.is_live("retry_duplicate"):
            if self.ent.below("retry_duplicate", RETRY_IN, tc.step, tc.target, *index) == 0:
                attempt, duplicated = 2, True
                ordered = tuple(ordered) + (ordered[0],)
        return Response(tc.tool, tc.target, tuple(ordered), attempt, duplicated)

    def canonical(self, tc: ToolCall, items: Sequence[str]) -> Response:
        """What this call returns with the transport frozen. The answer key."""
        return Response(tc.tool, tc.target, tuple(sorted(items, key=str)), 1, False)

    def would_differ(self, tc: ToolCall, items: Sequence[str], *index: object) -> bool:
        return self.call(tc, items, *index).text != self.canonical(tc, items).text


def retry_and_replay_are_the_same_bytes() -> dict:
    """L3 said it about approvals; it is truer about a cassette.

    A transient timeout followed by a re-send, and a deliberate second call, are
    the same request twice. A payload key can only tell them apart by the fields
    that describe the delivery -- ``request_id``, ``issued_at``, ``attempt`` --
    and those are exactly the fields that make a payload key miss on replay.

    So the payload key distinguishes the two things you do not want
    distinguished and loses the one you do.
    """
    first = ToolCall(3, "billing.refund", "order/8841", 4200, "refund",
                     request_id="rid-aaaaaaaa", issued_at=1_700_000_000, attempt=1)
    resend = ToolCall(3, "billing.refund", "order/8841", 4200, "refund",
                      request_id="rid-bbbbbbbb", issued_at=1_700_000_041, attempt=2)
    deliberate = ToolCall(9, "billing.refund", "order/8841", 4200, "refund",
                          request_id="rid-cccccccc", issued_at=1_700_003_600, attempt=1)
    return {
        "same_intent_all_three": (first.intent == resend.intent == deliberate.intent),
        "same_payload_any_two": (first.payload == resend.payload
                                 or first.payload == deliberate.payload),
        "payload_differs_on": ["request_id", "issued_at", "attempt"],
        "intent_key": first.intent,
        "first_payload": first.payload,
        "resend_payload": resend.payload,
        "ordinal_separates_them": first.step != deliberate.step,
        "ordinal_separates_the_retry": first.step != resend.step,
    }


__all__ = [
    "RETRY_IN",
    "ToolCall",
    "Response",
    "Transport",
    "retry_and_replay_are_the_same_bytes",
]
