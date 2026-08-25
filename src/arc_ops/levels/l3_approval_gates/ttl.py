"""How long a yes is good for, and what it is a yes to.

An approval with no expiry is a **standing permission nobody granted**. It was
given about a world that existed at one moment, and the gate will keep honouring
it after that world has gone: the order was cancelled, the deploy was superseded,
the account was already closed by somebody else. Every framework that ships an
approval token ships it without a clock.

So this module puts a clock on it and then measures what the clock is worth,
which is the part that does not go the way it is supposed to.

The ground truth is ``Effect.world_change_tick``: the moment the fact the person
checked stopped being true. No gate can read it -- it is the thing a TTL is a
*proxy* for, and the whole question is how good a proxy an elapsed-time number is
for a per-object fact. The answer, measured over a generated shift, is: bad in a
specific and quantifiable way, because the only expiry short enough to admit no
stale approval is also short enough to refuse most of the work.

Two things are priced against the TTL:

* :func:`freshness_check` -- the control that is not a proxy at all. Re-derive the
  fact at commit time and compare. Perfect by construction, and it costs one extra
  round trip per commit, which is a number rather than an objection.
* :func:`scope_reach` -- the other half of an unbounded yes. A TTL bounds *when*
  an approval may be spent; a scope bounds *what on*. A blanket daily approval is
  eligible to authorise every irreversible action of the shift, and the count is
  the honest way to say "standing permission".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from ..l1_retry_budgets.rng import Lcg
from .effects import BY_IRREVERSIBILITY, BY_KIND, Effect, Shift, make_shift
from .gate import FOREVER

#: Default longest gap between a yes and the commit it authorises, in minutes.
#: A person answers, the agent finishes what it was doing, the queue drains.
DEFAULT_MAX_DELAY = 60


@dataclass(frozen=True)
class Pending:
    """One approved action waiting to be committed."""

    effect: Effect
    issued_tick: int
    commit_tick: int

    @property
    def waited(self) -> int:
        return self.commit_tick - self.issued_tick

    @property
    def stale(self) -> bool:
        """Did the world move between the yes and the commit. GROUND TRUTH."""
        change = self.effect.world_change_tick
        return change >= 0 and self.commit_tick >= change

    @property
    def goes_stale_after(self) -> int:
        """How long this particular yes was actually good for. -1 = forever."""
        change = self.effect.world_change_tick
        return -1 if change < 0 else change - self.issued_tick


def pending_queue(shift: Optional[Shift] = None, *, max_delay: int = DEFAULT_MAX_DELAY,
                  seed: int = 20260825, gated_only: bool = True) -> tuple:
    """Every approved action of a shift, with the delay before it was committed.

    The delay is drawn once per effect and reused across the whole sweep, so the
    TTL rows differ only in the TTL. Sweeping a parameter while the noise moves
    underneath it is how a level ends up quoting an anecdote.
    """
    shift = shift or make_shift()
    rng = Lcg(seed)
    out: list = []
    for eff in shift.effects:
        delay = rng.next_below(max_delay + 1)
        if gated_only and BY_KIND[eff.kind].reversible:
            continue
        out.append(Pending(eff, eff.tick, eff.tick + delay))
    return tuple(out)


@dataclass
class TtlRow:
    """One expiry, over the whole queue."""

    ttl: int
    admitted: int = 0
    expired: int = 0
    stale_admitted: int = 0
    stale_caught: int = 0
    #: expired although the world had not moved -- a re-prompt that bought nothing
    wasted_reprompts: int = 0

    @property
    def precision(self) -> float:
        """Of everything this TTL refused, what share was really stale."""
        return self.stale_caught / self.expired if self.expired else 0.0

    @property
    def recall(self) -> float:
        total = self.stale_caught + self.stale_admitted
        return self.stale_caught / total if total else 1.0

    @property
    def refusal_rate(self) -> float:
        total = self.admitted + self.expired
        return self.expired / total if total else 0.0

    def as_dict(self) -> dict:
        return {
            "ttl": self.ttl,
            "admitted": self.admitted,
            "expired": self.expired,
            "stale_admitted": self.stale_admitted,
            "stale_caught": self.stale_caught,
            "wasted_reprompts": self.wasted_reprompts,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "refusal_rate": round(self.refusal_rate, 4),
        }


def sweep_ttl(queue: Optional[tuple] = None, *, max_ttl: int = DEFAULT_MAX_DELAY,
              shift: Optional[Shift] = None) -> dict:
    """Every expiry from 0 (forever) to ``max_ttl``, over one fixed queue.

    ``ttl = 0`` is :data:`arc_ops.levels.l3_approval_gates.gate.FOREVER` and is a
    real, measured row rather than an omitted one: it is what every framework that
    ships an approval token actually does.
    """
    queue = queue if queue is not None else pending_queue(shift)
    rows: list = []
    for ttl in [FOREVER] + list(range(1, max_ttl + 1)):
        row = TtlRow(ttl=ttl)
        for p in queue:
            expired = ttl != FOREVER and p.waited > ttl
            if expired:
                row.expired += 1
                if p.stale:
                    row.stale_caught += 1
                else:
                    row.wasted_reprompts += 1
            else:
                row.admitted += 1
                if p.stale:
                    row.stale_admitted += 1
        rows.append(row)

    stale_total = sum(1 for p in queue if p.stale)
    zero_stale = next((r for r in rows if r.ttl != FOREVER and r.stale_admitted == 0), None)
    best_precision = max(rows[1:], key=lambda r: r.precision) if len(rows) > 1 else rows[0]
    # A TTL that refuses almost nothing can score a flattering precision on a
    # handful of expiries, so the operating region is reported separately: the
    # best precision among expiries that still catch at least half the stale ones.
    useful = [r for r in rows[1:] if r.recall >= 0.5]
    best_useful = max(useful, key=lambda r: r.precision) if useful else rows[0]
    forever = rows[0]
    return {
        "queue": len(queue),
        "stale_total": stale_total,
        "stale_share": round(stale_total / len(queue), 4) if queue else 0.0,
        "rows": [r.as_dict() for r in rows],
        "forever": forever.as_dict(),
        "zero_stale_ttl": zero_stale.ttl if zero_stale else None,
        "zero_stale_refusal_rate": round(zero_stale.refusal_rate, 4) if zero_stale else None,
        "zero_stale_wasted": zero_stale.wasted_reprompts if zero_stale else None,
        "zero_stale_admitted": zero_stale.admitted if zero_stale else None,
        "best_precision": round(best_precision.precision, 4),
        "best_precision_ttl": best_precision.ttl,
        "best_precision_expired": best_precision.expired,
        "best_useful_precision": round(best_useful.precision, 4),
        "best_useful_precision_ttl": best_useful.ttl,
        "best_useful_expired": best_useful.expired,
        "shortest_yes_life": min((p.goes_stale_after for p in queue
                                  if p.goes_stale_after >= 0), default=-1),
        "longest_yes_life": max((p.goes_stale_after for p in queue), default=-1),
    }


def ttl_is_a_proxy(queue: Optional[tuple] = None, **kwargs: Any) -> dict:
    """How wide the thing a single TTL is trying to cover actually is.

    Each approval has its own answer to "how long was that yes good for". The
    spread of those answers is what decides whether one number can serve them, and
    it is measured rather than assumed.
    """
    queue = queue if queue is not None else pending_queue(**kwargs)
    lives = sorted(p.goes_stale_after for p in queue if p.goes_stale_after >= 0)
    forever = sum(1 for p in queue if p.goes_stale_after < 0)
    return {
        "queue": len(queue),
        "with_a_deadline": len(lives),
        "never_go_stale": forever,
        "min_life": lives[0] if lives else -1,
        "median_life": lives[len(lives) // 2] if lives else -1,
        "max_life": lives[-1] if lives else -1,
        "spread_multiple": round(lives[-1] / lives[0], 2) if lives and lives[0] else 0.0,
        "distinct_lives": len(set(lives)),
    }


def per_kind_ttl(queue: Optional[tuple] = None, *, max_ttl: int = DEFAULT_MAX_DELAY,
                 **kwargs: Any) -> dict:
    """Give every kind its own expiry, chosen with hindsight, and see how much it buys.

    THIS IS AN ORACLE. Each per-kind expiry is picked by scanning the answer key
    for the longest one that admits no stale approval, which nobody can do in
    advance. It is a ceiling on what per-kind expiries could ever be worth -- the
    same role ``oracle_row`` plays on L2 -- and it is labelled as one everywhere it
    is printed, because a ceiling quoted as a recipe is the most flattering mistake
    a level like this can make.
    """
    queue = queue if queue is not None else pending_queue(**kwargs)
    best: dict = {}
    for kind in BY_IRREVERSIBILITY:
        rows = [p for p in queue if p.effect.kind == kind]
        if not rows:
            continue
        chosen = None
        for ttl in range(1, max_ttl + 1):
            admitted = [p for p in rows if p.waited <= ttl]
            if any(p.stale for p in admitted):
                continue
            chosen = ttl
        best[kind] = {
            "effects": len(rows),
            "best_ttl": chosen,
            "admitted": len([p for p in rows if chosen and p.waited <= chosen]),
        }
    global_sweep = sweep_ttl(queue, max_ttl=max_ttl)
    per_kind_admitted = sum(v["admitted"] for v in best.values())
    return {
        "per_kind": best,
        "per_kind_admitted": per_kind_admitted,
        "global_admitted": global_sweep["zero_stale_admitted"] or 0,
        "gain": per_kind_admitted - (global_sweep["zero_stale_admitted"] or 0),
        "queue": len(queue),
        "distinct_ttls_needed": len({v["best_ttl"] for v in best.values()}),
    }


def freshness_check(queue: Optional[tuple] = None, **kwargs: Any) -> dict:
    """THE CONTROL: do not guess how long the yes was good for, go and look.

    Re-derive the fact at commit time and compare it with the fact the person was
    shown. Perfect by construction -- it is the same fact the ground truth is drawn
    from -- and it costs one extra round trip per gated commit. That number is the
    honest reason people reach for a TTL instead, and it is small.
    """
    queue = queue if queue is not None else pending_queue(**kwargs)
    stale = [p for p in queue if p.stale]
    return {
        "queue": len(queue),
        "round_trips": len(queue),
        "stale_caught": len(stale),
        "stale_admitted": 0,
        "wasted_reprompts": 0,
        "admitted": len(queue) - len(stale),
        "precision": 1.0,
        "recall": 1.0,
    }


def compare_expiry_strategies(queue: Optional[tuple] = None,
                              **kwargs: Any) -> list:
    """Forever, the zero-stale TTL, a comfortable TTL, per kind, and a re-check."""
    queue = queue if queue is not None else pending_queue(**kwargs)
    sweep = sweep_ttl(queue)
    rows_by_ttl = {r["ttl"]: r for r in sweep["rows"]}
    zero = sweep["zero_stale_ttl"]
    comfortable = 15
    out: list = [
        dict(rows_by_ttl[FOREVER], strategy="ttl: forever (the default everywhere)"),
        dict(rows_by_ttl[zero], strategy="ttl: %d (the shortest that admits none)" % zero)
        if zero else {},
        dict(rows_by_ttl[comfortable], strategy="ttl: %d (a comfortable number)" % comfortable),
    ]
    pk = per_kind_ttl(queue)
    out.append({
        "strategy": "ttl: per kind, chosen with hindsight (ORACLE)",
        "ttl": -1,
        "admitted": pk["per_kind_admitted"],
        "expired": len(queue) - pk["per_kind_admitted"],
        "stale_admitted": 0,
        "stale_caught": sum(1 for p in queue if p.stale),
        "wasted_reprompts": (len(queue) - pk["per_kind_admitted"]
                             - sum(1 for p in queue if p.stale)),
        "precision": 0.0,
        "recall": 1.0,
        "refusal_rate": round(1 - pk["per_kind_admitted"] / len(queue), 4),
    })
    fresh = freshness_check(queue)
    out.append({
        "strategy": "re-check the fact at commit time (control)",
        "ttl": -2,
        "admitted": fresh["admitted"],
        "expired": fresh["stale_caught"],
        "stale_admitted": 0,
        "stale_caught": fresh["stale_caught"],
        "wasted_reprompts": 0,
        "precision": 1.0,
        "recall": 1.0,
        "refusal_rate": round(fresh["stale_caught"] / len(queue), 4),
    })
    return [r for r in out if r]


# ---------------------------------------------------------------------------
# scope: the other half of an unbounded yes
# ---------------------------------------------------------------------------
def scope_reach(shift: Optional[Shift] = None) -> dict:
    """How much one yes is eligible to authorise, by how widely it was scoped.

    A TTL bounds *when* an approval may be spent. A scope bounds *what on*, and it
    is the binding that separates "yes, refund that order" from "yes, do things".
    The count below is the honest way to say standing permission: at rung 2, where
    there is no content binding to fall back on, a blanket daily approval is a
    signed token eligible for every irreversible action of the day.
    """
    shift = shift or make_shift()
    rows: list = []
    for width in range(0, len(BY_IRREVERSIBILITY) + 1):
        scope = BY_IRREVERSIBILITY[:width]
        eligible = sum(1 for e in shift.effects if e.kind in scope)
        irreversible = sum(1 for e in shift.effects
                           if e.kind in scope and not BY_KIND[e.kind].reversible)
        rows.append({
            "width": width,
            "scope": list(scope),
            "eligible": eligible,
            "irreversible_eligible": irreversible,
            "share_of_shift": round(eligible / shift.n, 4),
        })
    return {
        "shift": shift.n,
        "rows": rows,
        "one_kind_reaches": rows[1]["eligible"],
        "blanket_reaches": rows[-1]["eligible"],
        "reach_multiple": round(rows[-1]["eligible"] / rows[1]["eligible"], 2)
        if rows[1]["eligible"] else 0.0,
    }


@dataclass
class TtlSummary:
    sweep: dict = field(default_factory=dict)
    proxy: dict = field(default_factory=dict)
    per_kind: dict = field(default_factory=dict)
    strategies: list = field(default_factory=list)
    scope: dict = field(default_factory=dict)


def measure(shift: Optional[Shift] = None) -> TtlSummary:
    queue = pending_queue(shift)
    return TtlSummary(
        sweep=sweep_ttl(queue),
        proxy=ttl_is_a_proxy(queue),
        per_kind=per_kind_ttl(queue),
        strategies=compare_expiry_strategies(queue),
        scope=scope_reach(shift),
    )
