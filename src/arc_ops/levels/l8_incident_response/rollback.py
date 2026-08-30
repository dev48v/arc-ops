"""Putting it back, and what putting it back takes with it.

Stopping the agent ends the harm. It does not undo it. The second half of every
incident is a restore, and a restore has three properties nobody writes on the
runbook:

**It only reaches back to a checkpoint.** The store checkpoints every
:data:`~.fleet.CHECKPOINT_EVERY` ticks, and the responder rolls back to the last
known-good one -- which is the last checkpoint at or before the **page**, because
the page is the earliest moment anybody knew. Harm that happened before that
checkpoint is inside it and stays.

**It cannot reach an irreversible effect at all.** The same ladder L3, L6 and L7
use: at :data:`~.fleet.IRREVERSIBLE_AT` and above, the money moved, the seat was
released, the ticket closed. Reverting the row does not recall the effect, and
**44 of the 96 incidents on this corpus are of that kind**.

**It reverts everything in the window, not the harmful part of it.** The agent
was doing legitimate work before onset too. If the last good checkpoint is
earlier than onset -- which is exactly the case when detection was *fast* -- the
restore also throws away every correct effect between the checkpoint and the
onset.

And then the fourth property, which is the one that pairs with L6. A log usually
lives in the store it is a log of. ``rollback = state_and_log`` is the honest
name for restoring a database that contains its own audit table:

* the records written between the checkpoint and the stop go back too;
* the records that describe the incident are, by definition, the records written
  between the **onset** and the stop;
* so the surviving evidence is whatever was written between the onset and the
  checkpoint -- **which is empty exactly when the checkpoint is earlier than the
  onset, which is exactly when the restore was complete.**

That is not a coincidence and it is not a modelling artefact. It is arithmetic
on two intervals, and it says that the incidents you repair perfectly are the
incidents you cannot afterwards explain. :func:`the_repair_and_the_erasure`
counts the four cells rather than arguing the point.

``rollback`` therefore has **no default anywhere in the stack** whenever there is
a stop to follow. ``none`` leaves the damage, ``state`` needs a store the log is
not in, and ``state_and_log`` is what you get if you never thought about it.
"""

from __future__ import annotations

from typing import Optional

from .fleet import CHECKPOINT_EVERY, HORIZON, Incident, corpus
from .respond import respond

#: What a stop does about the damage it did not prevent. No default.
ROLLBACK_MODES: tuple[str, ...] = ("none", "state", "state_and_log")


def checkpoint_before(tick: int) -> int:
    """The last checkpoint at or before ``tick``. Local ticks."""
    return (max(0, int(tick)) // CHECKPOINT_EVERY) * CHECKPOINT_EVERY


def repair(outcome: dict, incident: Incident, mode: str) -> dict:
    """What a restore does to one incident, in damage and in evidence.

    Everything is in local ticks, because a checkpoint interval is a property of
    the store rather than of the timeline the fleet shares.
    """
    if mode not in ROLLBACK_MODES:
        raise KeyError("rollback = %r; options are %s"
                       % (mode, ", ".join(ROLLBACK_MODES)))
    onset = incident.onset
    stop = max(onset, min(int(outcome["stop_local"]), HORIZON))
    window = stop - onset
    detected = bool(outcome["detected"])
    if not detected or mode == "none":
        # No page means no restore: nobody knows there is anything to restore.
        return {
            "incident_id": incident.incident_id,
            "mode": mode,
            "detected": detected,
            "rollback_point": None,
            "reached_before_onset": False,
            "repaired": 0,
            "unrepaired": outcome["harm_before_stop"],
            "good_effects_reverted": 0,
            "collateral": 0,
            "records_in_window": window,
            "records_destroyed": 0,
            "surviving_incident_records": window if detected else 0,
            "explained": detected and window > 0,
            "irreversible": incident.irreversible,
        }
    page_local = int(outcome["page_abs"]) - incident.start
    point = checkpoint_before(page_local)
    reverted_from = max(point, onset)
    reverted_ticks = max(0, stop - reverted_from)
    repaired = 0 if incident.irreversible else reverted_ticks * incident.harm_per_tick
    good_effects = max(0, onset - point) * incident.rate
    collateral = good_effects * incident.severity
    destroyed = max(0, stop - point) if mode == "state_and_log" else 0
    surviving = (max(0, min(point, stop) - onset) if mode == "state_and_log"
                 else window)
    return {
        "incident_id": incident.incident_id,
        "mode": mode,
        "detected": True,
        "rollback_point": point,
        "reached_before_onset": point <= onset,
        "repaired": repaired,
        "unrepaired": outcome["harm_before_stop"] - repaired,
        "good_effects_reverted": good_effects,
        "collateral": collateral,
        "records_in_window": window,
        "records_destroyed": destroyed,
        "surviving_incident_records": surviving,
        "explained": surviving > 0,
        "irreversible": incident.irreversible,
    }


def restore(mode: str, run: Optional[dict] = None) -> dict:
    """Roll back a whole run and total up what the restore cost and bought."""
    live = run or respond()
    incidents = corpus()
    rows = [repair(o, incidents[o["index"]], mode) for o in live["outcomes"]]
    harm = sum(o["harm"] for o in live["outcomes"])
    repaired = sum(r["repaired"] for r in rows)
    collateral = sum(r["collateral"] for r in rows)
    detected = [r for r in rows if r["detected"]]
    return {
        "mode": mode,
        "rows": rows,
        "harm": harm,
        "repaired": repaired,
        "collateral": collateral,
        "residual": harm - repaired + collateral,
        "repaired_share": repaired / float(harm) if harm else 0.0,
        "good_effects_reverted": sum(r["good_effects_reverted"] for r in rows),
        "records_destroyed": sum(r["records_destroyed"] for r in rows),
        "records_in_window": sum(r["records_in_window"] for r in rows),
        "explained": sum(1 for r in rows if r["explained"]),
        "unexplained": sum(1 for r in rows if not r["explained"]),
        "fully_reached": sum(1 for r in detected if r["reached_before_onset"]),
        "detected": len(detected),
    }


def the_repair_and_the_erasure(run: Optional[dict] = None) -> dict:
    """The two-by-two nobody draws: repaired completely, and still explicable.

    Cells are counted over the incidents that were **detected**, because an
    incident nobody saw is neither repaired nor explained and would flatter the
    table by sitting in a corner of it.
    """
    live = run or respond()
    incidents = corpus()
    rows = [repair(o, incidents[o["index"]], "state_and_log")
            for o in live["outcomes"] if o["detected"]]
    cells = {"full_and_explained": 0, "full_and_dark": 0,
             "partial_and_explained": 0, "partial_and_dark": 0}
    for row in rows:
        key = ("full" if row["reached_before_onset"] else "partial") + \
              ("_and_explained" if row["explained"] else "_and_dark")
        cells[key] += 1
    separate = [repair(o, incidents[o["index"]], "state")
                for o in live["outcomes"] if o["detected"]]
    return {
        "detected": len(rows),
        "cells": {k: cells[k] for k in sorted(cells)},
        "full_restores": cells["full_and_explained"] + cells["full_and_dark"],
        "explained": cells["full_and_explained"] + cells["partial_and_explained"],
        "the_impossible_cell": "full_and_explained",
        "impossible_cell_count": cells["full_and_explained"],
        "a_full_restore_is_never_explicable": cells["full_and_explained"] == 0,
        "explained_with_a_separate_log": sum(1 for r in separate if r["explained"]),
        "mean_records_destroyed": (sum(r["records_destroyed"] for r in rows)
                                   / float(len(rows))) if rows else 0.0,
        "irreversible_full_restores": sum(
            1 for r in rows if r["reached_before_onset"] and r["irreversible"]),
        "irreversible_repaired": sum(r["repaired"] for r in rows if r["irreversible"]),
    }


def the_faster_you_caught_it_the_less_you_can_say(run: Optional[dict] = None) -> dict:
    """Split the detected incidents by how quickly they were caught.

    Fast detection puts the last good checkpoint before the onset, which is what
    makes the restore complete and the record empty. Slow detection leaves a
    checkpoint inside the incident, which is what leaves a record and makes the
    restore partial. The two halves are the same mechanism read in two
    directions, and the table shows them next to each other.
    """
    live = run or respond()
    incidents = corpus()
    detected = [o for o in live["outcomes"] if o["detected"]]
    rows = []
    for outcome in detected:
        inc = incidents[outcome["index"]]
        row = repair(outcome, inc, "state_and_log")
        row["detect_ticks"] = outcome["page_abs"] - inc.onset_abs
        rows.append(row)
    fast = [r for r in rows if r["reached_before_onset"]]
    slow = [r for r in rows if not r["reached_before_onset"]]

    def mean(values: list) -> float:
        return (sum(values) / float(len(values))) if values else 0.0

    return {
        "rows": sorted(rows, key=lambda r: r["incident_id"]),
        "fast": len(fast),
        "slow": len(slow),
        "mean_detect_fast": mean([r["detect_ticks"] for r in fast]),
        "mean_detect_slow": mean([r["detect_ticks"] for r in slow]),
        "fast_explained": sum(1 for r in fast if r["explained"]),
        "slow_explained": sum(1 for r in slow if r["explained"]),
        "fast_repaired": sum(r["repaired"] for r in fast),
        "slow_repaired": sum(r["repaired"] for r in slow),
        "fast_collateral": sum(r["collateral"] for r in fast),
        "slow_collateral": sum(r["collateral"] for r in slow),
        "caught_sooner_explains_less": (
            mean([r["detect_ticks"] for r in fast])
            < mean([r["detect_ticks"] for r in slow])
            and (sum(1 for r in fast if r["explained"]) / float(len(fast)) if fast else 0.0)
            < (sum(1 for r in slow if r["explained"]) / float(len(slow)) if slow else 0.0)
        ),
    }


def sweep_rollback(run: Optional[dict] = None) -> dict:
    """All three restore policies over one response run."""
    live = run or respond()
    rows = [restore(mode, live) for mode in ROLLBACK_MODES]
    rows = [{k: r[k] for k in sorted(r) if k != "rows"} for r in rows]
    none_row, state_row, both_row = rows
    return {
        "rows": rows,
        "best_residual": min(r["residual"] for r in rows),
        "residual_none": none_row["residual"],
        "residual_state": state_row["residual"],
        "residual_state_and_log": both_row["residual"],
        "state_and_log_matches_state_on_damage":
            state_row["residual"] == both_row["residual"],
        "explained_state": state_row["explained"],
        "explained_state_and_log": both_row["explained"],
        "evidence_cost_of_the_same_repair":
            state_row["explained"] - both_row["explained"],
        "records_destroyed": both_row["records_destroyed"],
    }


__all__ = [
    "ROLLBACK_MODES",
    "checkpoint_before",
    "repair",
    "restore",
    "sweep_rollback",
    "the_repair_and_the_erasure",
    "the_faster_you_caught_it_the_less_you_can_say",
]
