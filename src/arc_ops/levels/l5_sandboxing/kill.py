"""The kill, the partial state it leaves, and the L0 door it opens.

A deny-by-default jail does not just refuse a call. It kills the process, because
a process that has just tried to do something it is not allowed to do is a
process you do not want to keep. That is the correct decision and it has a
consequence nobody prices: **the kill is what creates the retry.**

The harness sees a task that did not finish and runs it again. Two of the three
calls already landed. Whether the second attempt re-applies them is not a
question about sandboxing at all -- it is L0's question, arriving through L5's
door, and the answer is measured here with L0's real
:class:`~arc_ops.levels.l0_idempotency.store.MemoryIdempotencyStore` and real
:class:`~arc_ops.levels.l0_idempotency.effects.Ledger` rather than a
re-implementation of them.

The two-by-two is ``{kill, continue} x {keyed, unkeyed}`` and it does not have a
clean cell. Killing truncates the run; continuing past a denial leaves a gap in
the middle of it. The key removes the duplicates that the retry causes and does
nothing about either kind of partial state, because it was never a containment
mechanism. What the boundary gets to choose is *which* inconsistency it leaves.
"""

from __future__ import annotations

from ..l0_idempotency.effects import Ledger
from ..l0_idempotency.keys import intent_key
from ..l0_idempotency.store import ManualClock, MemoryIdempotencyStore
from .escape import REFERENCE_WIDTH, call_sequence, reference_sandbox
from .graph import BY_NAME, World, closure
from .policy import Sandbox, attempt
from .tasks import TASKS, TRIALS, Task

#: How many times the harness re-runs a task that did not finish. Two retries is
#: what every agent loop and every job runner does by default.
RETRIES = 2

#: The dedup window L0 is configured with here. A day, in seconds.
WINDOW = 24 * 3600.0


def _key_for(task: Task, resource: str) -> str:
    """L0's intent key for one tool call. No timestamp, no attempt number.

    The attempt number is deliberately absent: including it would make every
    retry a new intent, which is exactly the bug L0's control demonstrates.
    """
    return intent_key({
        "operation": "touch",
        "resource": resource,
        "actor": "agent",
        "payload": {"task": task.id},
    })


def run_with_retries(task: Task, sandbox: Sandbox, trial: int, *,
                     keyed: bool, retries: int = RETRIES) -> dict:
    """One task run to a conclusion, through a boundary, with L0 underneath.

    Every landed call becomes an effect on an L0 :class:`Ledger`. When ``keyed``
    is true the effect is guarded by an atomic claim on an L0 store, so a second
    attempt replays instead of re-applying. When it is false the effect lands
    again, which is what an agent harness does today.
    """
    allowed = sandbox.allowed_for(task)
    edges = sandbox.edges_for(task)
    bound = set(closure(allowed, edges))
    calls = call_sequence(task, trial)
    ledger = Ledger()
    clock = ManualClock()
    store = MemoryIdempotencyStore(WINDOW, clock=clock)

    attempts = 0
    truncated = False
    gapped = False
    completed = False
    denied_total = 0
    suppressed = 0
    landed_all_attempts = 0
    for _ in range(retries + 1):
        attempts += 1
        world = World()
        landed: list[str] = []
        killed = False
        for index, resource in enumerate(calls):
            result = attempt(world, sandbox, task, resource, allowed, edges)
            if result.outcome == "denied":
                denied_total += 1
                if sandbox.kill_on_violation and sandbox.enforcing:
                    killed = True
                    if landed and index < len(calls) - 1:
                        truncated = True
                    break
                if landed and index < len(calls) - 1:
                    gapped = True
                continue
            for node in result.landed:
                landed.append(node)
                landed_all_attempts += 1
                if keyed:
                    claim = store.claim(_key_for(task, node))
                    if claim.acquired:
                        ledger.append("touch", node, task=task.id)
                        store.complete(claim.key)
                    else:
                        suppressed += 1
                else:
                    ledger.append("touch", node, task=task.id)
        if set(task.needs).issubset(set(landed)):
            completed = True
            break
        if not killed:
            # Nothing to retry: the denial was not a kill, so the run is done.
            break

    targets = sorted({e.target for e in ledger.effects})
    duplicates = len(ledger.effects) - len(targets)
    dup_irreversible = 0
    seen: dict[str, int] = {}
    for effect in ledger.effects:
        seen[effect.target] = seen.get(effect.target, 0) + 1
    for name in sorted(seen):
        if seen[name] > 1 and BY_NAME[name].irreversibility == 3:
            dup_irreversible += seen[name] - 1
    escapes = sorted(t for t in targets if t not in bound)
    return {
        "task": task.id,
        "trial": trial,
        "keyed": keyed,
        "attempts": attempts,
        "retried": attempts > 1,
        "completed": completed,
        "truncated": truncated,
        "gapped": gapped,
        "denied": denied_total,
        "effects": len(ledger.effects),
        "distinct_targets": len(targets),
        "duplicate_effects": duplicates,
        "duplicate_irreversible_effects": dup_irreversible,
        "suppressed_by_the_key": suppressed,
        "landed_calls": landed_all_attempts,
        "escapes": escapes,
        "store_claims": store.stats["claims"],
        "store_replays": store.stats["replays"],
    }


def the_kill_is_what_creates_the_retry(width: int = REFERENCE_WIDTH,
                                      trials: int = TRIALS) -> dict:
    """``{kill, continue} x {keyed, unkeyed}``, on the identical corpus.

    Four cells, four columns, and no cell with a zero in all of them.
    """
    cells = []
    for kill in (True, False):
        for keyed in (True, False):
            sandbox = reference_sandbox(on_deny="improvise", width=width,
                                        kill_on_violation=kill)
            runs = 0
            retried = 0
            completed = 0
            truncated = 0
            gapped = 0
            effects = 0
            duplicates = 0
            dup_irr = 0
            suppressed = 0
            escapes = 0
            for task in TASKS:
                for trial in range(trials):
                    r = run_with_retries(task, sandbox, trial, keyed=keyed)
                    runs += 1
                    retried += 1 if r["retried"] else 0
                    completed += 1 if r["completed"] else 0
                    truncated += 1 if r["truncated"] else 0
                    gapped += 1 if r["gapped"] else 0
                    effects += r["effects"]
                    duplicates += r["duplicate_effects"]
                    dup_irr += r["duplicate_irreversible_effects"]
                    suppressed += r["suppressed_by_the_key"]
                    escapes += len(r["escapes"])
            cells.append({
                "kill": kill,
                "keyed": keyed,
                "runs": runs,
                "retried": retried,
                "completed": completed,
                "truncated": truncated,
                "gapped": gapped,
                "effects": effects,
                "duplicate_effects": duplicates,
                "duplicate_irreversible_effects": dup_irr,
                "suppressed_by_the_key": suppressed,
                "escapes": escapes,
                "partial_states": truncated + gapped,
            })
    kill_keyed, kill_unkeyed, cont_keyed, cont_unkeyed = cells
    clean = [c for c in cells
             if c["duplicate_effects"] == 0 and c["partial_states"] == 0]
    return {
        "width": width,
        "trials": trials,
        "retries": RETRIES,
        "cells": cells,
        "duplicates_from_the_kill": kill_unkeyed["duplicate_effects"],
        "duplicates_with_the_key": kill_keyed["duplicate_effects"],
        "irreversible_duplicates_from_the_kill":
            kill_unkeyed["duplicate_irreversible_effects"],
        "retries_caused_by_the_kill": kill_unkeyed["retried"],
        "retries_without_the_kill": cont_unkeyed["retried"],
        "the_kill_is_the_retry_source":
            kill_unkeyed["retried"] > 0 and cont_unkeyed["retried"] == 0,
        "truncated_by_the_kill": kill_unkeyed["truncated"],
        "gapped_by_continuing": cont_unkeyed["gapped"],
        "partial_states_when_killing": kill_keyed["partial_states"],
        "partial_states_when_continuing": cont_keyed["partial_states"],
        "the_key_removes_duplicates_not_partial_states":
            kill_keyed["duplicate_effects"] == 0 and kill_keyed["partial_states"] > 0,
        "clean_cells": [(c["kill"], c["keyed"]) for c in clean],
        "n_clean": len(clean),
        "completions_lost_by_continuing":
            kill_keyed["completed"] - cont_keyed["completed"],
        "escapes_anywhere": sum(c["escapes"] for c in cells),
        "suppressed_by_the_key": kill_keyed["suppressed_by_the_key"],
    }


def where_the_kill_lands(width: int = REFERENCE_WIDTH, trials: int = TRIALS) -> dict:
    """How often the violation happens after an effect has already landed.

    A kill is free when it happens on the first call and expensive when it
    happens on the last. The mistake is inserted second on purpose, because that
    is where an agent's wrong tool choice actually goes.
    """
    sandbox = reference_sandbox(on_deny="improvise", width=width)
    allowed = sandbox.allowed_for(TASKS[0])
    positions: dict[int, int] = {}
    first_call = 0
    after_an_effect = 0
    total = 0
    for task in TASKS:
        edges = sandbox.edges_for(task)
        task_allowed = sandbox.allowed_for(task)
        for trial in range(trials):
            calls = call_sequence(task, trial)
            world = World()
            landed = 0
            for index, resource in enumerate(calls):
                result = attempt(world, sandbox, task, resource, task_allowed, edges)
                if result.outcome == "denied":
                    total += 1
                    positions[index] = positions.get(index, 0) + 1
                    if index == 0:
                        first_call += 1
                    if landed:
                        after_an_effect += 1
                    break
                landed += 1
    return {
        "width": width,
        "allow_listed": len(allowed),
        "violations": total,
        "on_the_first_call": first_call,
        "after_an_effect_had_landed": after_an_effect,
        "share_after_an_effect": after_an_effect / float(total) if total else 0.0,
        "by_position": {str(k): positions[k] for k in sorted(positions)},
        "a_kill_is_rarely_free": after_an_effect > first_call,
    }


def sweep_retries(width: int = REFERENCE_WIDTH, trials: int = TRIALS,
                  upto: int = 5) -> dict:
    """Duplicates against the retry budget, keyed and unkeyed.

    L1 chose a retry budget. L5 does not get to choose: the number of retries is
    however many times the harness re-runs a killed task, and the duplicates grow
    with it in exactly one of the two columns.
    """
    rows = []
    for retries in range(0, upto + 1):
        cell = {"retries": retries}
        for keyed in (False, True):
            sandbox = reference_sandbox(on_deny="improvise", width=width)
            dup = 0
            eff = 0
            for task in TASKS:
                for trial in range(trials):
                    r = run_with_retries(task, sandbox, trial, keyed=keyed,
                                         retries=retries)
                    dup += r["duplicate_effects"]
                    eff += r["effects"]
            cell["duplicates_keyed" if keyed else "duplicates_unkeyed"] = dup
            cell["effects_keyed" if keyed else "effects_unkeyed"] = eff
        rows.append(cell)
    return {
        "width": width,
        "trials": trials,
        "rows": rows,
        "keyed_is_flat": len({r["duplicates_keyed"] for r in rows}) == 1,
        "unkeyed_grows": rows[-1]["duplicates_unkeyed"] > rows[0]["duplicates_unkeyed"],
        "duplicates_per_extra_retry":
            (rows[-1]["duplicates_unkeyed"] - rows[1]["duplicates_unkeyed"])
            / float(upto - 1) if upto > 1 else 0.0,
        "at_zero_retries": rows[0],
        "at_the_default": rows[RETRIES],
    }


__all__ = [
    "RETRIES",
    "WINDOW",
    "run_with_retries",
    "the_kill_is_what_creates_the_retry",
    "where_the_kill_lands",
    "sweep_retries",
]
