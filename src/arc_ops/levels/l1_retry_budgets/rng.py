"""One deterministic pseudo-random generator, shared by Python and the browser.

Jitter is the only place on this level that needs randomness, and randomness is
the enemy of a measured claim: "add jitter, it helps" is exactly the kind of
sentence this series exists to replace with a number. So the generator is a
31-bit linear congruential sequence with the same constants ``delivery.py`` uses
at L0, seeded explicitly everywhere, and the level page runs a character-for-
character port of it. A histogram printed by ``demo.py`` and the same histogram
drawn in the browser are the same numbers or the build is wrong.

``random.Random`` would have been shorter and would have made every measurement
on this page unreproducible in any other language.
"""

from __future__ import annotations

from dataclasses import dataclass

MULT = 1103515245
INC = 12345
MASK = 0x7FFFFFFF
SCALE = float(MASK + 1)  # 2**31, exactly representable as a double in both languages


@dataclass
class Lcg:
    """A seeded integer sequence. Two instances with one seed agree forever."""

    seed: int
    state: int = 0
    draws: int = 0

    def __post_init__(self) -> None:
        self.state = self.seed & 0xFFFFFFFF

    def next_int(self) -> int:
        self.state = (MULT * self.state + INC) & MASK
        self.draws += 1
        return self.state

    def next_float(self) -> float:
        """Uniform in [0, 1).

        Division by 2**31 rather than a modulo, so the value is exact in IEEE
        754 and the JavaScript port cannot drift by a last bit.
        """
        return self.next_int() / SCALE

    def next_below(self, n: int) -> int:
        """Uniform in ``[0, n)``, taken from the HIGH bits.

        Not ``% n``. This is a 31-bit LCG whose multiplier and increment are
        both odd, so the low bit flips on every step: for any EVEN ``n``,
        ``next_int() % n`` alternates parity 0,1,0,1 forever. A uniformity
        test cannot see it -- at ``n = 2`` the modulo is *perfectly* uniform
        (chi-square 0.00, exactly half and half) and perfectly predictable.
        The defect is serial, so only a serial test finds it.

        Multiplying by ``n`` and shifting reads the top of the word instead.
        It is exact integer arithmetic, so the browser port cannot drift.
        """
        if n <= 0:
            raise ValueError("next_below needs a positive bound")
        return (self.next_int() * n) >> 31

    def clone(self) -> "Lcg":
        out = Lcg(self.seed)
        out.state = self.state
        out.draws = self.draws
        return out


def stream(seed: int, count: int) -> list[float]:
    """``count`` floats from ``seed``. Used by the tests to pin the sequence."""
    rng = Lcg(seed)
    return [rng.next_float() for _ in range(count)]
