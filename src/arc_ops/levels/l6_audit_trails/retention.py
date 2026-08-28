"""The L0 door: a retry writes a second record, and nobody keys the log.

L0 is about the effect. A retried tool call that lands twice charges twice, and
the fix is a key derived from the intent. This level asks the question one door
along: **a retried tool call also writes a second audit record, and the key that
was put on the effect is almost never put on the log.**

Four cells, and they are wrong in opposite directions:

===================  ==============  =========  =========  ==================
journal keyed?       effects keyed?  effects    records    what an auditor reads
===================  ==============  =========  =========  ==================
no                   no              2          2          the truth: it really
                                                           did happen twice
no                   yes             1          2          the log says twice.
                                                           It happened once.
yes                  no              2          1          the log says once.
                                                           It happened twice.
yes                  yes             1          1          clean
===================  ==============  =========  =========  ==================

Row three is the dangerous one, and it is the row a careful team produces: they
read L0, they key the effect *and* they key the log, and if the two keys are not
the same key the audit trail actively conceals a duplicate. Row two is the one
that wastes an incident review: the discrepancy is in the log, not in the world.

The measurement uses L0's **real** code -- :class:`~..l0_idempotency.store.
MemoryIdempotencyStore`, :func:`~..l0_idempotency.keys.intent_key` and
:class:`~..l0_idempotency.effects.Ledger` -- rather than a re-implementation of
it, so "the key that fixes the effect does not fix the log" is a property of the
shipped L0 and not of a convenient copy.

One more thing falls out of it, and it is the reason this panel is on this level
at all: ``record_coverage``, the completeness number an audit trail reports about
itself, is **highest in the cells with duplicate records**. The metric rewards
writing the same decision down twice.
"""

from __future__ import annotations

from typing import Optional, Sequence

from ..l0_idempotency.effects import Ledger
from ..l0_idempotency.keys import intent_key
from ..l0_idempotency.store import MemoryIdempotencyStore
from .journal import Journal
from .recorder import Recorder, emit, reference_recorder
from .runs import Step, all_steps

#: How many times a failed call is retried, for the sweep.
RETRIES: tuple[int, ...] = (0, 1, 2, 3, 4)

#: The dedup window. Long enough that nothing on this level expires, so the
#: only thing being measured is the key.
WINDOW_SECONDS = 86400.0


def _frozen_clock() -> float:
    """A clock that does not move. Nothing here is about expiry."""
    return 0.0


def effectful_steps(seed: Optional[int] = None) -> tuple[Step, ...]:
    """The steps that actually change something. Reads cannot double-charge."""
    steps = all_steps() if seed is None else all_steps(seed)
    return tuple(s for s in steps if s.irreversibility > 0)


def _request(step: Step) -> dict:
    """The wire request L0 keys. Four fields, and none of them is a timestamp."""
    return {
        "operation": step.chosen,
        "resource": step.target,
        "actor": step.actor,
        "payload": {"run": step.run_id, "step": step.index},
    }


def one_cell(keyed_journal: bool, keyed_effects: bool, retries: int = 1,
             recorder: Optional[Recorder] = None) -> dict:
    """One cell of the two-by-two, with L0's real store on both sides.

    The same key is available to both sides. Whether it is used on the log is a
    separate decision from whether it is used on the effect, and that is the
    whole finding.
    """
    rec = recorder or reference_recorder()
    steps = effectful_steps()
    ledger = Ledger()
    store = MemoryIdempotencyStore(WINDOW_SECONDS, clock=_frozen_clock)
    journal = Journal()
    logged_keys: list[str] = []
    stamp = 0
    attempts = 0
    suppressed_effects = 0
    suppressed_records = 0
    records = 0
    for step in steps:
        key = intent_key(_request(step))
        tries = 1 + (retries if step.failed else 0)
        for _attempt in range(tries):
            attempts += 1
            if keyed_effects:
                claim = store.claim(key, fingerprint=key)
                if claim.acquired:
                    ledger.append(step.chosen, step.target, run=step.run_id,
                                  step=step.index)
                    store.complete(key)
                else:
                    suppressed_effects += 1
            else:
                ledger.append(step.chosen, step.target, run=step.run_id,
                              step=step.index)
            if keyed_journal and key in set(logged_keys):
                suppressed_records += 1
                journal.considered = max(journal.considered, stamp + 1)
            else:
                if emit(journal, rec, step, stamp) is not None:
                    records += 1
                logged_keys.append(key)
            stamp += 1
    effects = len(ledger.effects)
    distinct = len(steps)
    return {
        "journal_keyed": keyed_journal,
        "effects_keyed": keyed_effects,
        "retries": retries,
        "steps": distinct,
        "attempts": attempts,
        "effects": effects,
        "duplicate_effects": effects - distinct,
        "records": records,
        "duplicate_records": records - distinct,
        "suppressed_effects": suppressed_effects,
        "suppressed_records": suppressed_records,
        "discrepancy": records - effects,
        "log_overstates": records > effects,
        "log_understates": records < effects,
        "record_coverage": records / float(attempts) if attempts else 0.0,
        "chain_verifies": journal.verify_chain()["ok"],
        "clean": effects == distinct and records == distinct,
    }


def the_log_is_not_the_ledger(retries: int = 1) -> dict:
    """The two-by-two, all four cells, every position tried rather than sampled."""
    cells = [one_cell(kj, ke, retries)
             for kj in (False, True) for ke in (False, True)]
    clean = [c for c in cells if c["clean"]]
    overstating = [c for c in cells if c["log_overstates"]]
    understating = [c for c in cells if c["log_understates"]]
    coverage_best = max(cells, key=lambda c: (c["record_coverage"], c["records"]))
    return {
        "retries": retries,
        "cells": cells,
        "n_clean": len(clean),
        "clean_cell": ({"journal_keyed": clean[0]["journal_keyed"],
                        "effects_keyed": clean[0]["effects_keyed"]} if clean else {}),
        "cells_that_overstate": len(overstating),
        "cells_that_understate": len(understating),
        "the_log_can_be_wrong_in_both_directions":
            bool(overstating) and bool(understating),
        "worst_concealment": max(c["discrepancy"] for c in cells)
        if cells else 0,
        "worst_invention": min(c["discrepancy"] for c in cells) if cells else 0,
        "best_record_coverage": coverage_best["record_coverage"],
        "best_record_coverage_is_a_duplicating_cell":
            coverage_best["duplicate_records"] > 0,
        "duplicates_the_key_removes":
            max(c["duplicate_records"] for c in cells) if cells else 0,
        "chain_verifies_in_every_cell": all(c["chain_verifies"] for c in cells),
    }


def sweep_retries(retries: Sequence[int] = RETRIES) -> dict:
    """Records and effects against the retry count, keyed and not."""
    rows = []
    for count in retries:
        unkeyed = one_cell(False, False, count)
        keyed = one_cell(True, True, count)
        mixed = one_cell(True, False, count)
        rows.append({
            "retries": count,
            "attempts": unkeyed["attempts"],
            "records_unkeyed": unkeyed["records"],
            "records_keyed": keyed["records"],
            "effects_unkeyed": unkeyed["effects"],
            "effects_keyed": keyed["effects"],
            "concealed_by_the_keyed_log": mixed["effects"] - mixed["records"],
        })
    first, last = rows[0], rows[-1]
    span = float(last["retries"] - first["retries"]) or 1.0
    return {
        "rows": rows,
        "keyed_records_are_flat":
            len({r["records_keyed"] for r in rows}) == 1,
        "keyed_effects_are_flat":
            len({r["effects_keyed"] for r in rows}) == 1,
        "records_per_extra_retry":
            (last["records_unkeyed"] - first["records_unkeyed"]) / span,
        "concealment_per_extra_retry":
            (last["concealed_by_the_keyed_log"]
             - first["concealed_by_the_keyed_log"]) / span,
        "worst_concealment": max(r["concealed_by_the_keyed_log"] for r in rows),
    }


def where_the_duplicate_lands() -> dict:
    """Which actions get written down twice, by irreversibility."""
    steps = effectful_steps()
    failed = [s for s in steps if s.failed]
    by_level: dict[int, int] = {1: 0, 2: 0, 3: 0}
    for step in failed:
        by_level[step.irreversibility] += 1
    return {
        "effectful_steps": len(steps),
        "failed_steps": len(failed),
        "failed_share": len(failed) / float(len(steps)) if steps else 0.0,
        "by_irreversibility": {k: by_level[k] for k in sorted(by_level)},
        "irreversible_duplicates": by_level[3],
        "distinct_actions_duplicated":
            len({s.chosen for s in failed}),
    }


__all__ = [
    "RETRIES",
    "WINDOW_SECONDS",
    "effectful_steps",
    "one_cell",
    "the_log_is_not_the_ledger",
    "sweep_retries",
    "where_the_duplicate_lands",
]
