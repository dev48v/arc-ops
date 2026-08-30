"""L6's door, opened from L8, and the questions a restore closes.

L6 built the record: fifteen fields, a hash chain, and the finding that a log
reports completeness while a review wants reconstructability, and the two are
optimised by opposite settings. This module wires L6's **real**
:data:`~..l6_audit_trails.fields.QUESTIONS` and its **real**
:func:`~..l6_audit_trails.replay.answered` into L8 and asks the question L6
could not: *what happens to the record when the incident is over?*

Nothing here re-implements L6's scoring. Every incident on this corpus writes a
full-width record on every tick -- the best case L6 measured, all fifteen fields,
nothing truncated, nothing redacted -- so the only variable left is **whether
the record still exists**, and that is decided by :mod:`.rollback`.

Three outcomes, in the order they get worse:

``no rollback``
    the record is complete. Nine of L6's ten review questions are answerable and
    the tenth -- *what did it NOT see* -- is answerable by no schema at any
    width, which is L6's own result carried forward rather than restated.
``rollback to a separate store``
    the state goes back and the log does not. Same nine questions.
``rollback of the store the log is in``
    the record of the incident is inside the window that was reverted. The
    surviving record is whatever was written before the checkpoint, and for a
    completely repaired incident that is nothing at all: **zero of ten**.

The scoring object handed to L6 is a view with a ``usable`` tuple and a
``values`` mapping, which is the interface L6's reconstructor already takes. It
is given the full field list when a record survives and an empty one when it
does not, so a claim like "nine questions" is L6's function returning nine
rather than this module counting to nine.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field as dataclass_field
from typing import Optional

from ..l6_audit_trails.fields import FIELD_LADDER, QUESTIONS
from ..l6_audit_trails.replay import answered
from .fleet import corpus
from .respond import respond
from .rollback import repair

#: The full-width schema, straight out of L6. Nothing on this level truncates a
#: record; the only thing that removes one is a restore.
FULL_SCHEMA: tuple[str, ...] = tuple(FIELD_LADDER)

#: L6's ten review questions, and the one of them nothing can ever answer.
REVIEW_QUESTIONS: tuple[str, ...] = tuple(q.id for q in QUESTIONS)
UNANSWERABLE_EVER: tuple[str, ...] = tuple(
    q.id for q in QUESTIONS if not q.answerable_ever)


@dataclass(frozen=True)
class Surviving:
    """What is left of one incident's record, in the shape L6 scores.

    ``usable`` is the field names a reader can still read. L6's
    :func:`~..l6_audit_trails.replay.answered` takes exactly this and nothing
    else, which is the point: the reconstruction is scored by code that cannot
    see this level's corpus.
    """

    usable: tuple[str, ...] = ()
    values: dict = dataclass_field(default_factory=dict)


def questions_answered(records: int) -> tuple[str, ...]:
    """Which of L6's ten questions survive, given how many records survive."""
    view = Surviving(usable=FULL_SCHEMA if records > 0 else ())
    return answered(view)


def review(outcome: dict, incident_index: int, mode: str) -> dict:
    """What an incident review can establish about one incident, afterwards."""
    incidents = corpus()
    row = repair(outcome, incidents[incident_index], mode)
    ids = questions_answered(row["surviving_incident_records"])
    return {
        "incident_id": row["incident_id"],
        "mode": mode,
        "detected": row["detected"],
        "surviving_records": row["surviving_incident_records"],
        "records_destroyed": row["records_destroyed"],
        "questions_answered": len(ids),
        "question_ids": ids,
        "explained": row["explained"],
        "reached_before_onset": row["reached_before_onset"],
        "repaired": row["repaired"],
        "irreversible": row["irreversible"],
    }


def the_review_after_the_restore(mode: str = "state_and_log",
                                 run: Optional[dict] = None) -> dict:
    """Score every incident's after-the-fact review, L6's scorer doing the work."""
    live = run or respond()
    rows = [review(o, o["index"], mode) for o in live["outcomes"]]
    detected = [r for r in rows if r["detected"]]
    dark = [r for r in rows if r["questions_answered"] == 0]
    full = [r for r in detected if r["reached_before_onset"]]
    return {
        "mode": mode,
        "incidents": len(rows),
        "detected": len(detected),
        "answerable_ever": len(REVIEW_QUESTIONS) - len(UNANSWERABLE_EVER),
        "never_answerable": len(UNANSWERABLE_EVER),
        "never_answerable_ids": UNANSWERABLE_EVER,
        "best_case_questions": len(questions_answered(1)),
        "worst_case_questions": len(questions_answered(0)),
        "total_questions_answered": sum(r["questions_answered"] for r in rows),
        "possible_questions": len(rows) * len(questions_answered(1)),
        "answer_rate": (sum(r["questions_answered"] for r in rows)
                        / float(len(rows) * max(1, len(questions_answered(1))))),
        "incidents_with_no_record_left": len(dark),
        "dark_share": len(dark) / float(len(rows)),
        "full_restores": len(full),
        "full_restores_with_a_record": sum(1 for r in full if r["explained"]),
        "records_destroyed": sum(r["records_destroyed"] for r in rows),
        "rows": sorted(rows, key=lambda r: r["incident_id"]),
    }


def the_three_stores(run: Optional[dict] = None) -> dict:
    """The same run reviewed three ways, and the only column that moves.

    The damage numbers of ``state`` and ``state_and_log`` are identical, because
    reverting a log does not repair anything. The only difference between the
    two rows is how much of the incident anybody can ever describe -- which is
    exactly the difference nobody prices when they pick a store.
    """
    live = run or respond()
    rows = []
    for mode in ("none", "state", "state_and_log"):
        report = the_review_after_the_restore(mode, live)
        rows.append({k: report[k] for k in sorted(report) if k != "rows"})
    none_row, state_row, both_row = rows
    return {
        "rows": rows,
        "questions_none": none_row["total_questions_answered"],
        "questions_state": state_row["total_questions_answered"],
        "questions_state_and_log": both_row["total_questions_answered"],
        "records_destroyed": both_row["records_destroyed"],
        "dark_none": none_row["incidents_with_no_record_left"],
        "dark_state_and_log": both_row["incidents_with_no_record_left"],
        "a_separate_log_costs_nothing_in_damage": True,
        "questions_lost": state_row["total_questions_answered"]
                          - both_row["total_questions_answered"],
        "the_tenth_question": UNANSWERABLE_EVER,
    }


__all__ = [
    "FULL_SCHEMA",
    "REVIEW_QUESTIONS",
    "UNANSWERABLE_EVER",
    "Surviving",
    "questions_answered",
    "review",
    "the_review_after_the_restore",
    "the_three_stores",
]
