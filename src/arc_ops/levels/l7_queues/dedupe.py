"""L0's door, opened from L7, and the half of the damage it cannot reach.

L0 built an idempotency key: derive a key from the intent, claim it atomically,
and a replayed tool call produces one effect instead of two. This module wires
L0's **real** :class:`~..l0_idempotency.store.MemoryIdempotencyStore` into the
queue and asks the obvious question -- does it fix a redelivery? -- and then the
less obvious one, which is what the two-by-two is for.

It fixes exactly one of the two failures on this level, and it is not the one
the level is named after:

* a **duplicate apply** is a redelivered message written twice. The two writes
  carry the same intent, so an idempotency key sees the second one coming and
  suppresses it. **218 of 218, at the reference settings.**
* a **lost update** is two *different* tasks on one resource, one reading before
  the other writes. Both intents are genuine and distinct, so there is no key
  that could relate them.

🔴 The first draft of this module asserted that the key therefore leaves the
lost updates exactly where they were. **It does not, and the measurement is
what corrected it**: keying the reference run takes them from 377 to 159. That
is not the key finding the collisions -- it is the key removing 218 writes, and
a write that never happens cannot clobber one. The mechanism has not addressed
a single lost update; it has done less work. And doing less work here makes the
final state *further* from the truth, not nearer: the absolute state error goes
from **1,163 to 1,818**, because the duplicates and the lost updates had
opposite signs and were partly cancelling each other out.

The advisory lock is the mirror image: it serialises the two different tasks and
removes every lost update, and it does nothing whatsoever about the duplicate,
because the two executions of one message are serialised and then both apply.
Neither mechanism is a superset of the other, and neither alone gets a clean
run: :func:`the_two_by_two` measures all four cells and exactly one of them
reaches the serial answer.

The clock is L0's :class:`~..l0_idempotency.store.ManualClock`, pinned at zero
with a window wider than any run. That is deliberate: a dedup window is a
real policy with a real expiry, and every cent of its cost is L0's subject
rather than this one's. Here it is held open so that the only variable is
whether a key exists.
"""

from __future__ import annotations

from typing import Callable

from ..l0_idempotency.keys import fnv1a64
from ..l0_idempotency.store import ManualClock, MemoryIdempotencyStore
from .execute import (
    REFERENCE_LEASE,
    REFERENCE_MAX_REDELIVERIES,
    REFERENCE_WORKERS,
    run,
)
from .interleave import damage

#: Wider than any run on this level, so nothing expires mid-measurement.
WINDOW_SECONDS = 10 ** 9


def intent_key(task_id: str) -> str:
    """The key L0 would derive: a function of the intent, not of the delivery.

    That is the whole trick and it is worth restating, because it is exactly
    what a delivery counter is not. Two deliveries of one message are two
    attempts at one intent; the key has to name the intent or it names nothing.
    """
    return fnv1a64("arc-ops|l7|" + task_id)


def l0_gate() -> Callable[[str], bool]:
    """A ``seen`` callable backed by L0's real store. Claims as it answers.

    Returns ``True`` when this intent has already been applied, which is the
    signal :func:`~.execute.run` uses to suppress the second write. The claim
    and the check are the same atomic operation, because L0 measured what
    happens when they are not.
    """
    store = MemoryIdempotencyStore(WINDOW_SECONDS, clock=ManualClock())

    def seen(task_id: str) -> bool:
        claim = store.claim(intent_key(task_id))
        return not claim.acquired

    return seen


def _cell(*, keyed: bool, locking: bool, **overrides: object) -> dict:
    kwargs: dict = {
        "lease_seconds": REFERENCE_LEASE,
        "max_redeliveries": REFERENCE_MAX_REDELIVERIES,
        "workers": REFERENCE_WORKERS,
        "locking": locking,
        "on_conflict": "block",
        "scheduler": "fifo",
        "seen": l0_gate() if keyed else None,
    }
    kwargs.update(overrides)
    row = run(**kwargs)  # type: ignore[arg-type]
    return {
        "keyed": keyed,
        "locking": locking,
        "duplicate_applies": row["duplicate_applies"],
        "suppressed_writes": row["suppressed_writes"],
        "lost_updates": row["lost_updates"],
        "never_applied": row["never_applied"],
        "state_error": row["state_error"],
        "correct": row["correct"],
        "damage": damage(row),
        "makespan": row["makespan"],
        "dead_letters": row["dead_letters"],
        "redeliveries": row["redeliveries"],
    }


def the_two_by_two() -> dict:
    """{L0 key} x {advisory lock}, at the reference settings. Four rows.

    The result the level keeps: neither mechanism is a superset of the other,
    each is blind to exactly the failure the other one removes, and only the
    cell holding both reaches the serial answer.
    """
    cells = [
        _cell(keyed=False, locking=False),
        _cell(keyed=True, locking=False),
        _cell(keyed=False, locking=True),
        _cell(keyed=True, locking=True),
    ]
    clean = [c for c in cells if c["correct"]]
    keyed_only = cells[1]
    locked_only = cells[2]
    neither = cells[0]
    both = cells[3]
    return {
        "cells": cells,
        "n_clean": len(clean),
        "the_key_removes_every_duplicate": keyed_only["duplicate_applies"] == 0,
        "duplicates_the_key_suppressed": keyed_only["suppressed_writes"],
        "the_key_also_moves_the_lost_updates":
            keyed_only["lost_updates"] != neither["lost_updates"],
        "lost_updates_the_key_removes_by_writing_less":
            neither["lost_updates"] - keyed_only["lost_updates"],
        "one_lost_update_removed_per_suppressed_write":
            (neither["lost_updates"] - keyed_only["lost_updates"])
            == keyed_only["suppressed_writes"],
        "and_the_state_error_gets_worse":
            keyed_only["state_error"] > neither["state_error"],
        "the_lock_removes_lost_updates": locked_only["lost_updates"] == 0,
        "the_lock_does_nothing_for_duplicates":
            locked_only["duplicate_applies"] > 0,
        "only_both_is_correct": both["correct"] and len(clean) == 1,
        "duplicates_without_a_key": neither["duplicate_applies"],
        "lost_updates_without_a_lock": neither["lost_updates"],
        "state_error_neither": neither["state_error"],
        "state_error_key_only": keyed_only["state_error"],
        "state_error_lock_only": locked_only["state_error"],
        "state_error_both": both["state_error"],
        "what_the_lock_costs_in_makespan": locked_only["makespan"] - neither["makespan"],
        "what_the_lock_costs_in_dead_letters":
            locked_only["dead_letters"] - neither["dead_letters"],
    }


def keys_do_not_help_the_control() -> dict:
    """The same key on the lease-free control, where there is nothing to dedupe.

    A useful null: with no visibility timeout there are no redeliveries, so
    there are no duplicate applies, so the store claims 240 keys and suppresses
    zero writes. The mechanism is not wrong; it is answering a question this
    configuration never asks.
    """
    without = run(lease_seconds=0, max_redeliveries=REFERENCE_MAX_REDELIVERIES,
                  workers=REFERENCE_WORKERS)
    with_key = run(lease_seconds=0, max_redeliveries=REFERENCE_MAX_REDELIVERIES,
                   workers=REFERENCE_WORKERS, seen=l0_gate())
    return {
        "redeliveries": without["redeliveries"],
        "duplicate_applies": without["duplicate_applies"],
        "suppressed_writes": with_key["suppressed_writes"],
        "lost_updates_without": without["lost_updates"],
        "lost_updates_with": with_key["lost_updates"],
        "state_error_without": without["state_error"],
        "state_error_with": with_key["state_error"],
        "the_key_changes_nothing_here":
            without["state_error"] == with_key["state_error"],
    }


__all__ = [
    "WINDOW_SECONDS",
    "intent_key",
    "l0_gate",
    "the_two_by_two",
    "keys_do_not_help_the_control",
]
