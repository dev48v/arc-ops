"""The generator every number on this level comes out of, and its three controls.

Carried forward from L5, L6 and L7 unchanged in shape. On the last level of the
series it is worth restating why it is here rather than in a fixture file: an
incident is a thing that happens at a *time*, and the only way to measure a
response time without a clock is to decide every tick of every incident in
advance. There is no clock in this package. Every onset, every noisy minute and
every half-finished effect is an integer this module chose.

The draw is the shared L1 generator taken from the **HIGH bits** and keyed
through a folded, finalised FNV-1a. The reason is written out at length in L5's
``tasks``, L6's ``decide`` and L7's ``draw``: this LCG has an odd multiplier
*and* an odd increment, so its low bit flips on every step and ``% n``
alternates parity forever on any even bound. At ``n = 2`` that is perfectly
uniform -- chi-square 0.00 -- and perfectly predictable.

L8 is the level where that matters most cheaply. :mod:`.restart` asks, for each
effect that was in flight when the kill switch fired, *had it already landed?*
That is a draw at ``n = 2``. Written ``% 2`` it would alternate, every other
orphan would be a duplicate, and the histogram would report a perfect split.
:func:`coin` shows exactly that on one stepped generator -- chi-square **0.00**
on the broken column against 1.01 on the shipped one -- and :func:`draws` keeps
the broken columns beside the shipped one over a wider bound, so the difference
is a number rather than a warning.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

from ..l0_idempotency.keys import fnv1a64
from ..l1_retry_budgets.rng import Lcg

#: The seed every measurement on this level starts from.
SEED = 20260831

#: The MurmurHash3 32-bit finalizer constants. Portable to ``Math.imul``.
FMIX_A = 0x85EBCA6B
FMIX_B = 0xC2B2AE35
WORD = 0xFFFFFFFF


@lru_cache(maxsize=None)
def _limbs(text: str) -> tuple[int, int]:
    """The L0 FNV-1a as two 32-bit halves. Cached; these keys recur a lot."""
    digest = fnv1a64(text)
    return int(digest[:8], 16), int(digest[8:], 16)


def fmix32(value: int) -> int:
    """Three shifts and two multiplies. Two lines of avalanche, 32 bits wide."""
    value &= WORD
    value ^= value >> 16
    value = (value * FMIX_A) & WORD
    value ^= value >> 13
    value = (value * FMIX_B) & WORD
    value ^= value >> 16
    return value


def mix(*parts: object) -> int:
    """A stable 32-bit seed from anything printable. Folded, then finalised."""
    high, low = _limbs("|".join(str(p) for p in parts))
    return fmix32(high ^ low)


def mix_high_only(*parts: object) -> int:
    """THE CONTROL. The top half of the hash and nothing else -- uniform, and
    serially correlated, because FNV-1a's avalanche lives in its low bits."""
    return _limbs("|".join(str(p) for p in parts))[0]


def below(bound: int, *parts: object) -> int:
    """Uniform in ``[0, bound)``, from the HIGH bits of one LCG step.

    Not ``% bound``. Exact integer arithmetic, so the browser port of this
    function cannot drift by a last bit.
    """
    if bound <= 0:
        raise ValueError("below() needs a positive bound")
    return (Lcg(mix(*parts)).next_int() * bound) >> 31


def below_unfolded(bound: int, *parts: object) -> int:
    """The same draw off the unfolded seed. The control for the control."""
    if bound <= 0:
        raise ValueError("below() needs a positive bound")
    return (Lcg(mix_high_only(*parts)).next_int() * bound) >> 31


def _column(values: Sequence[int], bound: int, buckets: int) -> dict:
    """One draw column, on the histogram everybody runs and the serial test."""
    hist = [0] * buckets
    for v in values:
        hist[min(buckets - 1, v * buckets // bound)] += 1
    expected = len(values) / float(buckets)
    chi = sum((h - expected) ** 2 / expected for h in hist)
    flips = sum(1 for a, b in zip(values, values[1:]) if (a % 2) != (b % 2))
    rising = sum(1 for a, b in zip(values, values[1:]) if b > a)
    return {
        "chi_square": chi,
        "min_bucket": min(hist),
        "max_bucket": max(hist),
        "parity_flips": flips,
        "parity_flip_share": flips / float(len(values) - 1),
        "rising_share": rising / float(len(values) - 1),
        "distinct": len(set(values)),
        "histogram": hist,
    }


def coin(count: int = 20000) -> dict:
    """The ``n = 2`` trap, shown on one generator rather than described.

    :mod:`.restart` asks a yes/no question of every in-flight effect: *had it
    already landed when the kill switch fired?* The obvious way to write that is
    to step a generator and take ``% 2``, and the obvious way is wrong in a way
    no uniformity test can see.

    One :class:`~..l1_retry_budgets.rng.Lcg`, stepped ``count`` times. Both
    columns are read off the **same** values: the low bit, and the high bit. The
    multiplier and the increment are both odd, so ``state`` changes parity on
    every single step and the low bit reads 0, 1, 0, 1 forever. The histogram is
    **perfect** -- as close to half and half as an even count allows, chi-square
    0.00 -- and the sequence is completely predictable. The shipped draw reads
    the top of the word instead.
    """
    lcg = Lcg(mix(SEED, "coin"))
    values = [lcg.next_int() for _ in range(count)]
    low = [v % 2 for v in values]
    high = [(v * 2) >> 31 for v in values]

    def flips(vals: Sequence[int]) -> int:
        return sum(1 for a, b in zip(vals, vals[1:]) if a != b)

    def chi(vals: Sequence[int]) -> float:
        ones = sum(vals)
        zeros = len(vals) - ones
        expected = len(vals) / 2.0
        return ((ones - expected) ** 2 + (zeros - expected) ** 2) / expected

    return {
        "draws": count,
        "high_ones": sum(high),
        "low_ones": sum(low),
        "high_chi_square": chi(high),
        "low_chi_square": chi(low),
        "the_broken_column_has_the_better_histogram": chi(low) <= chi(high),
        "high_flip_share": flips(high) / float(count - 1),
        "low_flip_share": flips(low) / float(count - 1),
        "low_bit_alternates": flips(low) == count - 1,
        "high_bit_alternates": flips(high) == count - 1,
    }


def draws(bound: int = 100, count: int = 20000, buckets: int = 10) -> dict:
    """Four ways to draw the same key, each scored twice.

    The point is not the generator. The point is that on a level whose subject
    is *how fast something is noticed*, a defect that is perfectly uniform and
    perfectly predictable is exactly the class of thing the instrument everybody
    reaches for cannot see -- which is the level's own finding, one layer down.
    """
    folded = [below(bound, SEED, "uniformity", i) for i in range(count)]
    unfolded = [below_unfolded(bound, SEED, "uniformity", i) for i in range(count)]
    raw_mod = [Lcg(mix_high_only(SEED, "uniformity", i)).next_int() % bound
               for i in range(count)]
    fixed_mod = [Lcg(mix(SEED, "uniformity", i)).next_int() % bound
                 for i in range(count)]
    named = (
        ("folded seed, high bits", folded),
        ("unfolded seed, high bits", unfolded),
        ("unfolded seed, modulo", raw_mod),
        ("folded seed, modulo", fixed_mod),
    )
    #: The 5% critical value for nine degrees of freedom.
    critical = 16.919
    rows = []
    for name, values in named:
        col = _column(values, bound, buckets)
        row = {k: v for k, v in sorted(col.items()) if k != "histogram"}
        row["name"] = name
        row["passes_histogram"] = col["chi_square"] < critical
        row["passes_serial"] = abs(col["parity_flip_share"] - 0.5) < 0.05
        rows.append(row)
    shipped, control = rows[0], rows[1]
    return {
        "draws": count,
        "bound": bound,
        "buckets": buckets,
        "critical_chi_square": critical,
        "rows": rows,
        "columns_that_pass_the_histogram": sum(1 for r in rows if r["passes_histogram"]),
        "columns_that_pass_the_serial_test": sum(1 for r in rows if r["passes_serial"]),
        "lowest_chi_square_column": min(rows, key=lambda r: r["chi_square"])["name"],
        "lowest_chi_square_parity_flip_share":
            min(rows, key=lambda r: r["chi_square"])["parity_flip_share"],
        "the_histogram_cannot_tell_them_apart":
            sum(1 for r in rows if r["passes_histogram"]) > 1,
        "the_shipped_column_passes_both":
            shipped["passes_histogram"] and shipped["passes_serial"],
        "the_control_passes_only_one":
            control["passes_histogram"] and not control["passes_serial"],
    }


__all__ = [
    "SEED",
    "FMIX_A",
    "FMIX_B",
    "WORD",
    "fmix32",
    "mix",
    "mix_high_only",
    "below",
    "below_unfolded",
    "coin",
    "draws",
]
