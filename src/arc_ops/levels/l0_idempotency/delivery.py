"""At-least-once delivery, made deterministic so the duplicates are countable.

Nobody chooses at-least-once. You get it for free the moment a call can fail
after the effect commits and before the acknowledgement arrives: the caller
cannot tell "it never ran" from "it ran and the reply was lost", and the only
safe move available to it is to try again. Every queue, every HTTP retry, every
agent loop that re-issues a tool call after a timeout is at-least-once.

There is no randomness in here. A delivery plan says exactly which attempts had
their acknowledgement lost, so ``run_workload`` produces the same numbers on
every machine and the page in the browser reproduces them exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from .effects import Ledger

Request = Mapping[str, Any]
Handler = Callable[..., Any]


@dataclass(frozen=True)
class Call:
    """One thing the caller wanted done, and how many times it reached us.

    ``variants`` exists because a retry is rarely byte-identical. SDKs stamp a
    fresh request id, a timestamp, an attempt counter. Those bytes differ; the
    intent does not. Leaving them out of the model would quietly hide the exact
    failure the payload-hash control is here to show.
    """

    request: Request
    attempts: int = 1
    label: str = ""
    variants: Sequence[Request] = ()

    def __post_init__(self) -> None:
        if self.attempts < 1:
            raise ValueError("a delivered call has at least one attempt")
        if self.variants and len(self.variants) != self.attempts:
            raise ValueError("one variant per attempt, or none at all")

    def wire(self, attempt: int) -> Request:
        return self.variants[attempt] if self.variants else self.request


@dataclass
class DeliveryReport:
    intents: int = 0
    attempts: int = 0
    executed: int = 0
    replays: int = 0
    in_flight: int = 0
    effects: int = 0
    duplicate_effects: int = 0
    missing_effects: int = 0
    charged_cents: int = 0
    outcomes: list[Any] = field(default_factory=list)

    @property
    def amplification(self) -> float:
        """Attempts per intent. This is what the network did to you."""
        return self.attempts / self.intents if self.intents else 0.0

    @property
    def effect_ratio(self) -> float:
        """Effects per intent. 1.0 is the whole goal of the level."""
        return self.effects / self.intents if self.intents else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "intents": self.intents,
            "attempts": self.attempts,
            "executed": self.executed,
            "replays": self.replays,
            "in_flight": self.in_flight,
            "effects": self.effects,
            "duplicate_effects": self.duplicate_effects,
            "missing_effects": self.missing_effects,
            "charged_cents": self.charged_cents,
            "amplification": round(self.amplification, 4),
            "effect_ratio": round(self.effect_ratio, 4),
        }


def lost_ack_plan(n_calls: int, *, seed: int = 20260822, loss_rate: float = 0.35,
                  max_attempts: int = 4) -> list[int]:
    """A reproducible attempt count per call, from a fixed linear congruential PRNG.

    Deliberately not ``random``: the same plan has to come out of Python, out
    of the test suite, and out of the JavaScript port on the level page.
    """
    if not 0.0 <= loss_rate < 1.0:
        raise ValueError("loss_rate is a probability below 1")
    state = seed & 0xFFFFFFFF
    plan: list[int] = []
    for _ in range(n_calls):
        attempts = 1
        while attempts < max_attempts:
            state = (1103515245 * state + 12345) & 0x7FFFFFFF
            if (state % 1000) / 1000.0 >= loss_rate:
                break
            attempts += 1
        plan.append(attempts)
    return plan


def run_workload(
    handler: Handler,
    ledger: Ledger,
    calls: Sequence[Call],
    *,
    now: float | None = None,
) -> DeliveryReport:
    """Deliver every call ``attempts`` times and count what the world got.

    Two error counts, never one. ``duplicate_effects`` is the loud failure --
    the same thing happened twice. ``missing_effects`` is the quiet one: an
    intent that never produced an effect at all because some other intent
    hashed to its key and answered for it. A summary that reports only the
    first number will call the payload-hash control a success.
    """
    labels = [c.label or str(_identity(c.request)) for c in calls]
    report = DeliveryReport(intents=len(set(labels)))
    before = len(ledger.effects)
    landed: set[str] = set()
    for call, label in zip(calls, labels):
        for attempt in range(call.attempts):
            report.attempts += 1
            wire = call.wire(attempt)
            outcome = handler(wire) if now is None else handler(wire, now=now)
            report.outcomes.append(outcome)
            status = getattr(outcome, "status", "ok")
            if getattr(outcome, "executed", True):
                report.executed += 1
                landed.add(label)
            elif status == "replayed":
                report.replays += 1
            elif status == "in_flight":
                report.in_flight += 1
    report.effects = len(ledger.effects) - before
    report.duplicate_effects = max(0, report.effects - len(landed))
    report.missing_effects = report.intents - len(landed)
    report.charged_cents = sum(ledger.balances.values())
    return report


def _identity(request: Request) -> tuple[str, str, str]:
    """Fallback ground-truth identity when a Call carries no explicit label.

    This is the answer key, not the mechanism. The handlers never see it --
    if they did, the whole level would be measuring nothing. Prefer the
    hand-written ``Call.label``: deriving the answer key with the same rules
    the system under test uses would make every result circular.
    """
    return (
        str(request.get("operation", "")),
        str(request.get("resource", "")),
        str(request.get("actor", "")),
    )
