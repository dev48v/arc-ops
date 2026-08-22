"""Backoff schedules, and the measurement that shows backoff alone is not enough.

The received wisdom is "use exponential backoff". Exponential backoff answers
one question -- *how long should ONE client wait before trying again* -- and the
question that actually causes the outage is a different one: *when do ALL the
clients arrive*. Those are not the same question, and exponential backoff does
not touch the second.

The reason is easy to state and easy to measure. A retry storm starts because
something went wrong for everybody at the same instant, so the clients are
already synchronised when they compute their first delay. A deterministic delay
applied to a synchronised population produces a synchronised population: every
client waits ``base``, every client waits ``2*base``, every client waits
``4*base``, and at each round all N of them arrive in the same slot. The peak is
N whatever the base is. Exponential backoff spreads the retries across *rounds*
and not across *clients*, and the second axis is the one the dependency feels.

Jitter is the part that spreads clients, which makes it load-bearing rather than
a polish step. :func:`arrival_histogram` counts the collisions, so the
difference is a number instead of an opinion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .rng import Lcg

#: Jitter modes. ``none`` is a control and is selectable on purpose.
JITTER_MODES = ("none", "equal", "full", "decorrelated")


@dataclass(frozen=True)
class Backoff:
    """A delay schedule. ``base`` and ``cap`` are in ticks."""

    name: str
    base: float = 1.0
    cap: float = 64.0
    exponential: bool = True
    jitter: str = "none"

    def __post_init__(self) -> None:
        if self.jitter not in JITTER_MODES:
            raise ValueError("jitter must be one of %s" % (", ".join(JITTER_MODES),))
        if self.base <= 0:
            raise ValueError("the base delay must be positive")
        if self.cap < self.base:
            raise ValueError("the cap cannot be below the base delay")

    # -- the deterministic part -------------------------------------------
    def window(self, attempt: int) -> float:
        """The ceiling for retry number ``attempt`` (1-based), before jitter."""
        if attempt < 1:
            raise ValueError("attempt numbering starts at 1")
        if not self.exponential:
            return self.base
        return min(self.cap, self.base * (2 ** (attempt - 1)))

    # -- the part that spreads clients ------------------------------------
    def delay(self, attempt: int, rng: Optional[Lcg] = None, previous: float = 0.0) -> float:
        """How long THIS client waits before retry number ``attempt``.

        ``previous`` is read only by the decorrelated mode, which walks from the
        last delay rather than from the attempt number. That is what makes it
        decorrelated: two clients that diverge once never re-converge, because
        each one next window is a function of its own last draw.
        """
        w = self.window(attempt)
        if self.jitter == "none":
            return w
        if rng is None:
            raise ValueError("jitter needs a generator; pass one so the run is reproducible")
        if self.jitter == "equal":
            return w / 2.0 + rng.next_float() * (w / 2.0)
        if self.jitter == "full":
            return rng.next_float() * w
        # decorrelated: uniform in [base, min(cap, previous * 3)]
        high = min(self.cap, max(self.base, previous if previous else self.base) * 3.0)
        return min(self.cap, self.base + rng.next_float() * max(0.0, high - self.base))

    def schedule(self, attempts: int, rng: Optional[Lcg] = None) -> list[float]:
        """The cumulative arrival times of one client ``attempts`` retries."""
        out: list[float] = []
        clock = 0.0
        previous = 0.0
        for attempt in range(1, attempts + 1):
            previous = self.delay(attempt, rng, previous)
            clock += previous
            out.append(clock)
        return out


#: Every schedule the histogram is scored against, worst to best.
BACKOFFS: dict[str, Backoff] = {
    "fixed": Backoff("fixed", base=4.0, exponential=False, jitter="none"),
    "exponential": Backoff("exponential", base=4.0, jitter="none"),
    "exponential_equal_jitter": Backoff("exponential_equal_jitter", base=4.0, jitter="equal"),
    "exponential_full_jitter": Backoff("exponential_full_jitter", base=4.0, jitter="full"),
    "decorrelated_jitter": Backoff("decorrelated_jitter", base=4.0, jitter="decorrelated"),
}


@dataclass
class Histogram:
    """Where a synchronised population of clients actually lands."""

    name: str
    clients: int
    rounds: int
    slots: dict[int, int]
    per_round_peak: list[int]
    synchronised_rounds: int

    @property
    def arrivals(self) -> int:
        return sum(self.slots.values())

    @property
    def occupied(self) -> int:
        return sum(1 for n in self.slots.values() if n)

    @property
    def peak(self) -> int:
        """The worst slot. This is the number the dependency feels."""
        return max(self.slots.values()) if self.slots else 0

    @property
    def collisions(self) -> int:
        """Arrivals that shared a slot with an earlier arrival.

        ``arrivals - occupied``: one arrival per occupied slot is free, every
        further arrival in that slot is a collision. Zero means perfectly
        spread; ``arrivals - rounds`` means perfectly synchronised.
        """
        return self.arrivals - self.occupied

    @property
    def spread(self) -> int:
        return (max(self.slots) - min(self.slots) + 1) if self.slots else 0

    def absorbed_by(self, capacity: int) -> bool:
        """Would a dependency with this spare capacity survive the retry wave?"""
        return self.peak <= capacity

    def overflow(self, capacity: int) -> int:
        """Retries that arrive above the spare capacity, and therefore re-fail.

        This is the collision count that costs something. Two retries sharing a
        slot are harmless if the slot has room; the number that matters is how
        many arrive with no room left, because each of those becomes a fresh
        failure and, one backoff later, a fresh retry.
        """
        if capacity < 0:
            raise ValueError("capacity cannot be negative")
        return sum(max(0, n - capacity) for n in self.slots.values())

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "clients": self.clients,
            "rounds": self.rounds,
            "arrivals": self.arrivals,
            "occupied": self.occupied,
            "peak": self.peak,
            "collisions": self.collisions,
            "spread": self.spread,
            "synchronised_rounds": self.synchronised_rounds,
            "per_round_peak": list(self.per_round_peak),
            "overflow_at_60": self.overflow(60),
        }


def arrival_histogram(
    backoff: Backoff,
    *,
    clients: int = 200,
    rounds: int = 3,
    seed: int = 20260823,
) -> Histogram:
    """Every client fails at t=0 together. Count where their retries land.

    Simultaneous failure is the realistic starting condition, not a worst case
    invented to make a point: the thing that made them all fail is the thing
    that synchronised them. Each client gets its own generator, seeded from one
    root seed, so the whole figure is reproducible and so no two clients are
    accidentally handed the same stream.
    """
    slots: dict[int, int] = {}
    per_round: list[dict[int, int]] = [dict() for _ in range(rounds)]
    for c in range(clients):
        rng = Lcg(seed + c * 7919)  # 7919 is prime: no two clients share a stream
        for r, when in enumerate(backoff.schedule(rounds, rng)):
            slot = int(when)  # a tick is the resolution the dependency sees
            slots[slot] = slots.get(slot, 0) + 1
            per_round[r][slot] = per_round[r].get(slot, 0) + 1
    per_round_peak = [max(d.values()) if d else 0 for d in per_round]
    synchronised = sum(1 for d in per_round if len(d) == 1 and clients > 1)
    return Histogram(
        name=backoff.name,
        clients=clients,
        rounds=rounds,
        slots=slots,
        per_round_peak=per_round_peak,
        synchronised_rounds=synchronised,
    )


def compare_backoffs(
    *, clients: int = 200, rounds: int = 3, seed: int = 20260823
) -> dict[str, Histogram]:
    return {
        name: arrival_histogram(b, clients=clients, rounds=rounds, seed=seed)
        for name, b in BACKOFFS.items()
    }
