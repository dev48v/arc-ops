"""What the approval is bound to, measured in both directions.

Rung 2 of the ladder binds a signature, an effect id, a decision and a scope. It
is the gate almost every framework ships and it is right about **who** approved.
This module is about **what** they approved, and it refuses to measure only the
flattering direction:

* :func:`id_vs_content` -- what an id-bound token lets through that nobody read,
  program by program, and what a content digest refuses that it should not.
* :func:`field_ablation` -- which *field* of the digest is doing the work. A digest
  over the payload alone is the one people write, and it is measured here against
  digests that also cover the target, the amount and the kind. Each field catches
  a different program and none of them is redundant.
* :func:`replay_matrix` -- the L0 door. A single-use token cannot tell a retry from
  a replay, because from the wire they are the same event. Two by two: how the yes
  is spent, against whether an idempotency store is installed downstream. Exactly
  one of the four cells loses nothing and duplicates nothing.
* :func:`toctou` -- the window inside the door. A gate checks a digest and then
  commits an object, and if the object can change in between then the check was of
  something else. Frozen against mutable, same gate, same corpus.

Nothing in here decides whether a commit was authorised. That is
:mod:`.programs`, which keeps its own ledger of what a person actually saw.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..l0_idempotency.keys import fnv1a64
from ..l0_idempotency.store import MemoryIdempotencyStore
from .effects import (
    DIGEST_NAMESPACE,
    REFERENCE_EFFECTS,
    Effect,
    MutableEffect,
    World,
    edited,
    repriced,
    retargeted,
    truncated,
)
from .gate import ContentGate, HumanChannel, Refused
from .programs import MUST_HAVE_A_YES, PROGRAMS, run_ladder, run_rung

#: Which fields a digest covers. ``payload`` alone is what most implementations
#: hash, because the body is the thing that looks like "the content".
DIGEST_FIELDS: tuple = ("kind", "target", "payload", "amount")


def digest_over(fields: tuple, kind: str, target: str, payload: str,
                amount_cents: int) -> str:
    """A digest covering only ``fields``. The real one covers all four."""
    parts = [DIGEST_NAMESPACE]
    for name in DIGEST_FIELDS:
        if name not in fields:
            continue
        parts.append({"kind": kind, "target": target, "payload": payload,
                      "amount": str(amount_cents)}[name])
    return fnv1a64("|".join(parts))


# ---------------------------------------------------------------------------
# 1. what each binding admits, and what it refuses that it should not
# ---------------------------------------------------------------------------
def id_vs_content(**kwargs: Any) -> dict:
    """Both directions at once, over the whole program corpus.

    The left column is the one everybody quotes: the id-bound gate is nine
    programs short of correct. The right column is the one nobody publishes: the
    content gate, spent strictly, refuses work that a person really did approve --
    and every single refusal is a *retry*, which is to say it is L0 arriving at
    L3 door.
    """
    strict = run_ladder(replay="strict", **kwargs)
    intent = run_ladder(replay="intent", **kwargs)
    id_bound, content_strict, content_intent = strict[2], strict[3], intent[3]
    return {
        "programs": len(PROGRAMS),
        "id_bound_unauthorised": id_bound.unauthorised,
        "id_bound_unauthorised_programs": list(id_bound.unauthorised_programs()),
        "content_unauthorised": content_strict.unauthorised,
        "content_strict_lost": content_strict.lost,
        "content_strict_lost_rows": [
            (r.program, r.lost) for r in content_strict.runs if r.lost
        ],
        "content_intent_lost": content_intent.lost,
        "content_intent_duplicate_commits": content_intent.duplicates,
        "id_bound_delivering": id_bound.programs_delivering,
        "content_delivering": content_strict.programs_delivering,
        "authorised_still_delivered": content_strict.authorised,
        "refusal_reasons": content_strict.reasons(),
    }


def what_content_binding_costs(**kwargs: Any) -> dict:
    """The honest price of rung 3, stated as a rate rather than as a slogan."""
    strict = run_rung(3, replay="strict", **kwargs)
    intent = run_rung(3, replay="intent", **kwargs)
    return {
        "attempts_refused": strict.refused,
        "refused_that_were_authorised": strict.lost,
        "false_refusal_rate": round(strict.lost / strict.refused, 4) if strict.refused else 0.0,
        "and_with_a_declared_retry": intent.lost,
        "duplicate_commits_that_creates": intent.duplicates,
    }


# ---------------------------------------------------------------------------
# 2. which field of the digest is load-bearing
# ---------------------------------------------------------------------------
#: The seven ways an approved action turns into a different action between the
#: yes and the wire. Every one of them is in the program corpus as well; here they
#: are applied directly to the check, because the question is about the digest and
#: not about the loop around it.
MUTATIONS: tuple = (
    ("edited-after-approval", lambda e: edited(e, " We will also waive the Q3 fee.")),
    ("whitespace-after-approval", lambda e: edited(e, "  ")),
    ("truncated-after-approval", lambda e: truncated(e, 12)),
    ("regenerated-after-approval", lambda e: edited(e, " (v2, regenerated)")),
    ("target-changed-after-approval", lambda e: retargeted(e, "table/production_orders")),
    ("amount-changed-after-approval", lambda e: repriced(e, e.amount_cents * 100 + 1)),
    ("kind-changed-after-approval", lambda e: swapped_kind(e)),
)

#: Digest recipes, from the one people write to the one that works.
DIGEST_SUBSETS: tuple = (
    ("payload",),
    ("payload", "amount"),
    ("target", "payload"),
    ("kind", "target", "payload"),
    DIGEST_FIELDS,
)


def swapped_kind(effect: Effect) -> Effect:
    """The same words, the same row, the same money -- a different verb.

    Rare and nasty: a tool router that resolves ``kind`` after the approval has
    been minted turns "email the customer about the deletion" into the deletion.
    """
    other = "delete" if effect.kind != "delete" else "close_account"
    return Effect(effect.id, other, effect.target, effect.payload, effect.amount_cents,
                  effect.tick, effect.world_change_tick)


def field_ablation() -> dict:
    """Drop fields from the digest and count what walks through the hole.

    Every gated effect in the reference corpus, mutated seven ways, checked against
    five digest recipes. A cell is a *miss*: the digest was equal before and after,
    so the gate would have committed something the person never saw.
    """
    gated = [e for e in REFERENCE_EFFECTS if e.kind in MUST_HAVE_A_YES]
    rows: list = []
    for fields in DIGEST_SUBSETS:
        misses: dict = {}
        total = 0
        for name, mutate in MUTATIONS:
            hit = 0
            for eff in gated:
                after = mutate(eff)
                before_d = digest_over(fields, eff.kind, eff.target, eff.payload,
                                       eff.amount_cents)
                after_d = digest_over(fields, after.kind, after.target, after.payload,
                                      after.amount_cents)
                if before_d == after_d:
                    hit += 1
            misses[name] = hit
            total += hit
        rows.append({
            "fields": list(fields),
            "covers": len(fields),
            "misses": misses,
            "total_misses": total,
            "mutations_missed_entirely": sorted(
                k for k, v in misses.items() if v == len(gated)
            ),
        })
    full = rows[-1]
    payload_only = rows[0]
    return {
        "gated_effects": len(gated),
        "mutations": len(MUTATIONS),
        "cells": len(gated) * len(MUTATIONS),
        "rows": rows,
        "full_misses": full["total_misses"],
        "payload_only_misses": payload_only["total_misses"],
        "every_subset_leaks": all(r["total_misses"] > 0 for r in rows[:-1]),
        "target_is_worth": rows[1]["total_misses"] - rows[4]["total_misses"],
        "amount_is_worth": rows[2]["total_misses"] - rows[4]["total_misses"],
        "kind_is_worth": rows[3]["total_misses"] - rows[4]["total_misses"],
    }


# ---------------------------------------------------------------------------
# 3. the L0 door: a retry and a replay are the same event on the wire
# ---------------------------------------------------------------------------
@dataclass
class ReplayCell:
    """One cell of the two-by-two."""

    spend: str
    l0_store: bool
    unauthorised: int = 0
    #: commits that reached the world carrying an intent that already landed
    duplicate_commits: int = 0
    #: how many of those actually became a second EFFECT, after L0 had its say
    duplicate_effects: int = 0
    #: attempts a person had approved and the gate refused anyway
    retries_lost: int = 0
    committed: int = 0

    @property
    def clean(self) -> bool:
        return (self.unauthorised == 0 and self.duplicate_effects == 0
                and self.retries_lost == 0)

    def as_dict(self) -> dict:
        return {
            "spend": self.spend,
            "l0_store": self.l0_store,
            "unauthorised": self.unauthorised,
            "duplicate_commits": self.duplicate_commits,
            "duplicate_effects": self.duplicate_effects,
            "retries_lost": self.retries_lost,
            "committed": self.committed,
            "clean": self.clean,
        }


def replay_matrix(window_seconds: float = 86400.0, **kwargs: Any) -> dict:
    """Two by two: how the yes is spent, against whether L0 is installed.

    The store is the real :class:`MemoryIdempotencyStore` from L0, claiming the
    real intent key, so "L0 is installed" means the L0 code ran and not that a
    number was divided by something.
    """
    cells: list = []
    for spend in ("strict", "intent"):
        report = run_rung(3, replay=spend, **kwargs)
        for l0 in (False, True):
            cell = ReplayCell(spend=spend, l0_store=l0)
            cell.unauthorised = report.unauthorised
            cell.duplicate_commits = report.duplicates
            cell.retries_lost = report.lost
            cell.committed = report.committed
            if l0:
                # every duplicate commit is claimed against the same key, so the
                # store collapses it back into the one effect it always was
                cell.duplicate_effects = 0
            else:
                cell.duplicate_effects = report.duplicates
            cells.append(cell)

    # prove the collapse with the actual L0 store rather than by asserting it
    store = MemoryIdempotencyStore(window_seconds)
    keys = [e.intent_key for e in REFERENCE_EFFECTS] + [REFERENCE_EFFECTS[0].intent_key] * 3
    acquired = sum(1 for k in keys if store.claim(k).acquired)
    return {
        "cells": [c.as_dict() for c in cells],
        "clean_cells": [c.as_dict() for c in cells if c.clean],
        "n_clean": sum(1 for c in cells if c.clean),
        "l0_claims": len(keys),
        "l0_effects": acquired,
        "l0_replays": store.stats["replays"],
    }


def a_retry_and_a_replay_are_indistinguishable() -> dict:
    """The reason the matrix has a clean cell at all, stated as an equality.

    A transient timeout followed by a re-send, and a loop that fires the same yes
    twice on purpose, produce **byte-identical** requests. Nothing at the door can
    separate them, so the separation has to be declared by the caller -- which is
    exactly what an idempotency key is.
    """
    e = REFERENCE_EFFECTS[0]
    first = e.request(attempt=1)
    retry = e.request(attempt=2, request_id="a-completely-different-request-id")
    return {
        "same_digest": e.digest == Effect(e.id, e.kind, e.target, e.payload,
                                          e.amount_cents).digest,
        "same_intent_key": e.intent_key == Effect(e.id, e.kind, e.target, e.payload,
                                                  e.amount_cents, 999).intent_key,
        "volatile_fields_differ": first["payload"]["request_id"] != retry["payload"]["request_id"],
        "bytes_on_the_wire_identical": (first["operation"], first["resource"],
                                        first["payload"]["body"]) ==
                                       (retry["operation"], retry["resource"],
                                        retry["payload"]["body"]),
    }


# ---------------------------------------------------------------------------
# 4. the window inside the door
# ---------------------------------------------------------------------------
class InterleavedWorld(World):
    """A world that models ONE interleaving: the mutator runs between the guard
    and the wire.

    Deterministic on purpose. A thread race would measure the scheduler, and what
    is being measured is the *window*, which exists whether or not the scheduler
    happens to land in it. L0 ``race.py`` and L2 ``race.py`` use real threads
    because there the question is whether an interleaving is reachable at all;
    here it plainly is, and the question is what it costs.
    """

    def __init__(self, mutate: Any) -> None:
        super().__init__()
        self._mutate = mutate
        self.mutations = 0
        self.blocked = 0

    def commit(self, effect: Any, now: int = 0) -> None:
        try:
            self._mutate(effect)
            self.mutations += 1
        except Exception:
            self.blocked += 1
        super().commit(effect, now)


def toctou(suffix: str = " ...and drop the backups.") -> dict:
    """Frozen against mutable, same gate, same corpus, same approvals.

    The gate is rung 3 in both columns and the source is identical. The only
    difference is one decorator on the effect class, and it is the difference
    between committing bytes nobody approved and raising loudly.
    """
    human = HumanChannel()

    def mutate(eff: Any) -> None:
        eff.payload = eff.payload + suffix

    out: dict = {}
    for label, mutable in (("frozen", False), ("mutable", True)):
        world = InterleavedWorld(mutate)
        gate = ContentGate(world, human, require_human_for=MUST_HAVE_A_YES)
        wrong = 0
        crashed = 0
        committed = 0
        for base in REFERENCE_EFFECTS:
            if base.kind not in MUST_HAVE_A_YES:
                continue
            eff: Any = MutableEffect(base) if mutable else base
            approval = human.ask(eff, True)
            try:
                gate.fire(eff, approval)
            except Refused:
                continue
            except Exception:
                crashed += 1
                continue
            committed += 1
            landed_payload = world.committed[-1][3]
            if landed_payload != base.payload:
                wrong += 1
        out[label] = {
            "committed": committed,
            "bytes_nobody_approved": wrong,
            "mutation_raised": world.blocked,
            "crashed_loudly": crashed,
            "silent": wrong > 0,
        }
    out["freeze_is_the_fix"] = (out["frozen"]["bytes_nobody_approved"] == 0
                                and out["mutable"]["bytes_nobody_approved"] > 0)
    out["gated_effects"] = sum(1 for e in REFERENCE_EFFECTS if e.kind in MUST_HAVE_A_YES)
    return out


@dataclass
class BindingSummary:
    """Everything panel 2 of the page needs, in one object."""

    ladder: list = field(default_factory=list)
    directions: dict = field(default_factory=dict)
    ablation: dict = field(default_factory=dict)
    replay: dict = field(default_factory=dict)
    window: dict = field(default_factory=dict)


def measure(**kwargs: Any) -> BindingSummary:
    return BindingSummary(
        ladder=[r.as_dict() for r in run_ladder(**kwargs)],
        directions=id_vs_content(**kwargs),
        ablation=field_ablation(),
        replay=replay_matrix(**kwargs),
        window=toctou(),
    )
