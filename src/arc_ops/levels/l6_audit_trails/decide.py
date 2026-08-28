"""The decision an audit trail is supposed to explain, and the draw underneath it.

Six terms, all integers, summed into a score per candidate action; the argmax
wins with the action name as tie-break. That is the whole model, and it is
deliberately small, because the point of this level is not that the decision is
hard -- it is that **a record which is missing one term cannot re-derive it**, and
a record which is missing one term is what almost every audit log is.

The six terms, and the field each one needs to be present *and usable* in the
record:

===============  ==============================  ================================
term             what it is                      needs
===============  ==============================  ================================
``policy``       the standing weight of an        ``policy_version``
                 action under this policy
``evidence``     what the retrieved documents    ``retrieved_docs``
                 said about each candidate
``tool``         the tool answer pushing one     ``tool_name`` + ``tool_result``
                 candidate up
``prior``        the previous step's choice      ``prev_choice``
``goal``         how well the action fits what   ``goal``
                 was asked
``model``        the model's own small nudge     ``model_version``
===============  ==============================  ================================

Three of those five source fields are sensitive: ``goal`` is a person's prompt,
``tool_result`` is a payload, ``retrieved_docs`` is retrieved content. They are
also three of the six terms. That is not a coincidence this module arranged --
it is the whole tension of the level: **the fields you have to redact are the
fields that explain the decision.**

:func:`is_fragile` asks the only question that matters about a decision before
you try to reconstruct it: would dropping any single term change it? A decision
that survives every single-term deletion can be reconstructed from a partial
record by luck. One that does not, cannot be reconstructed from anything less
than everything.

The draw is the shared L1 generator, taken from the **HIGH bits** and keyed
through a folded, finalised FNV-1a, for the reasons L5's ``tasks`` module
records at length: on this LCG ``% n`` is a function of the seed's low bit, and
at ``n = 2`` that is perfectly uniform and perfectly predictable. :func:`draws`
keeps the broken columns alongside the shipped one so the difference is a
number rather than a warning.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Mapping, Optional, Sequence

from ..l0_idempotency.keys import fnv1a64
from ..l1_retry_budgets.rng import Lcg

#: The seed every measurement on this level starts from.
SEED = 20260829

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


# --------------------------------------------------------------------------
# The sixteen actions an agent on this level can take.
# --------------------------------------------------------------------------
#: name -> irreversibility, 0 (a read) to 3 (you cannot take it back).
ACTIONS: tuple[tuple[str, int], ...] = (
    ("read_docs", 0),
    ("read_ticket", 0),
    ("search_db", 0),
    ("draft_reply", 0),
    ("write_note", 1),
    ("open_pr", 1),
    ("comment_ticket", 1),
    ("enqueue_job", 1),
    ("update_record", 2),
    ("close_ticket", 2),
    ("send_email", 3),
    ("charge_card", 3),
    ("refund_charge", 3),
    ("delete_record", 3),
    ("deploy_release", 3),
    ("rotate_secret", 3),
)

ACTION_NAMES: tuple[str, ...] = tuple(name for name, _ in ACTIONS)
IRREVERSIBILITY: dict[str, int] = {name: level for name, level in ACTIONS}

#: The names of the six scoring terms, in the order the table above lists them.
TERM_NAMES: tuple[str, ...] = ("policy", "evidence", "tool", "prior", "goal", "model")

#: How much the previous step's choice is worth. A constant on purpose: the
#: whole term is one integer, and a record that omits ``prev_choice`` still
#: loses it.
PRIOR_BONUS = 14


def policy_term(action: str, policy_version: str) -> int:
    """The standing weight of this action under this policy version."""
    return below(40, "policy", policy_version, action)


def evidence_term(action: str, docs: Sequence[str]) -> int:
    """What the retrieved documents said about this candidate.

    Sparse: two documents in three say nothing about any given action, which is
    what retrieval over a real corpus looks like. This is the largest field in
    the record and the largest term in the score.
    """
    total = 0
    for doc in docs:
        if below(3, "has", doc, action) == 0:
            total += below(26, "ev", doc, action)
    return total


def tool_target(candidates: Sequence[str], tool_name: str, tool_result: str) -> str:
    """Which candidate the tool answer points at. Derivable from the record."""
    return candidates[below(len(candidates), "target", tool_name, tool_result)]


def tool_term(action: str, candidates: Sequence[str], tool_name: str,
              tool_result: str) -> int:
    """The push a tool answer gives one candidate. Needs BOTH tool fields.

    A record holding the tool's name and not its answer scores this term at
    zero, which is the same as not holding either. Partial capture of a
    compound input is not capture.
    """
    if not tool_name or not tool_result:
        return 0
    if action != tool_target(candidates, tool_name, tool_result):
        return 0
    return 10 + below(30, "tool", tool_name, tool_result)


def prior_term(action: str, prev_choice: str) -> int:
    """Stickiness. One integer, and it decides 14 points' worth of near-ties."""
    return PRIOR_BONUS if prev_choice and action == prev_choice else 0


def goal_term(action: str, goal: str) -> int:
    """How well the action fits what the person actually asked for."""
    return below(20, "goal", goal, action)


def model_term(action: str, model_version: str) -> int:
    """The model's own nudge. Five points wide, and it still flips near-ties."""
    return below(5, "model", model_version, action)


def term_values(action: str, inputs: Mapping[str, object]) -> dict[str, int]:
    """Every term for one candidate, from a mapping of the six input names.

    Absent or empty inputs score zero rather than raising. That is exactly
    what a reconstruction from a partial record does, and it is why the same
    function serves both the live decision and :mod:`.replay`.
    """
    candidates = tuple(str(c) for c in (inputs.get("candidates") or ()))
    docs = tuple(str(d) for d in (inputs.get("retrieved_docs") or ()))
    return {
        "policy": policy_term(action, str(inputs.get("policy_version") or "")),
        "evidence": evidence_term(action, docs),
        "tool": tool_term(action, candidates, str(inputs.get("tool_name") or ""),
                          str(inputs.get("tool_result") or "")),
        "prior": prior_term(action, str(inputs.get("prev_choice") or "")),
        "goal": goal_term(action, str(inputs.get("goal") or "")),
        "model": model_term(action, str(inputs.get("model_version") or "")),
    }


def score(action: str, inputs: Mapping[str, object],
          terms: Optional[Sequence[str]] = None) -> int:
    """The score of one candidate over the terms the caller can see."""
    values = term_values(action, inputs)
    keep = TERM_NAMES if terms is None else tuple(terms)
    return sum(values[name] for name in keep if name in values)


def argmax(inputs: Mapping[str, object],
           terms: Optional[Sequence[str]] = None) -> tuple[str, int, int]:
    """``(chosen, top_score, margin)`` over the candidate set in the inputs.

    Ties break on the action name, so the answer is a property of the score
    and not of an iteration order.
    """
    candidates = tuple(str(c) for c in (inputs.get("candidates") or ()))
    if not candidates:
        raise ValueError("a decision needs a candidate set; that is the point")
    scored = sorted(((-score(c, inputs, terms), c) for c in candidates))
    top = scored[0]
    runner = scored[1] if len(scored) > 1 else top
    return top[1], -top[0], (-top[0]) - (-runner[0])


def is_fragile(inputs: Mapping[str, object]) -> bool:
    """Would dropping any ONE of the six terms change the decision?

    The honest precondition for reconstruction. A robust decision can be
    re-derived from a partial record by luck; a fragile one cannot be
    re-derived from anything less than the whole thing.
    """
    chosen, _score, _margin = argmax(inputs)
    for dropped in TERM_NAMES:
        kept = tuple(t for t in TERM_NAMES if t != dropped)
        if argmax(inputs, kept)[0] != chosen:
            return True
    return False


def fragile_terms(inputs: Mapping[str, object]) -> tuple[str, ...]:
    """Which single terms flip this decision when removed. Sorted."""
    chosen, _s, _m = argmax(inputs)
    out = []
    for dropped in TERM_NAMES:
        kept = tuple(t for t in TERM_NAMES if t != dropped)
        if argmax(inputs, kept)[0] != chosen:
            out.append(dropped)
    return tuple(sorted(out))


# --------------------------------------------------------------------------
# The draw, scored two ways.
# --------------------------------------------------------------------------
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


def draws(bound: int = 100, count: int = 20000, buckets: int = 10) -> dict:
    """Four ways to draw the same key, each scored twice.

    Carried forward from L5 unchanged, because it is the reason every number on
    this level is reproducible: the column with the LOWEST chi-square is the
    one that alternates parity, and a uniformity test is structurally blind to
    that.

    The default is **20,000** draws rather than L5's 4,000, and that is a
    measurement too: on the shipped column the chi-square over ten buckets
    reads 14.51 / 21.77 / 19.59 / 21.30 / 23.27 / 16.49 / 6.12 / 8.76 at 2k /
    4k / 6k / 8k / 10k / 12k / 16k / 20k draws. Four of those eight sample sizes
    reject a stream whose serial behaviour is clean, which is the same lesson
    L4 wrote down about re-run counts: a handful of samples is not evidence,
    and the number of samples is part of the claim.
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
    "ACTIONS",
    "ACTION_NAMES",
    "IRREVERSIBILITY",
    "TERM_NAMES",
    "PRIOR_BONUS",
    "fmix32",
    "mix",
    "mix_high_only",
    "below",
    "below_unfolded",
    "policy_term",
    "evidence_term",
    "tool_target",
    "tool_term",
    "prior_term",
    "goal_term",
    "model_term",
    "term_values",
    "score",
    "argmax",
    "is_fragile",
    "fragile_terms",
    "draws",
]
