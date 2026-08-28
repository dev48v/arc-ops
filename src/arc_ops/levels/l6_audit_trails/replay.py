"""Reconstruct the decision from the record, and only from the record.

This module's entire import list is :mod:`.fields` and :mod:`.decide` -- the
field table and the scoring function. It cannot import the corpus, it never
receives a :class:`~.runs.Step`, and :func:`~.recorder.one_record` parses the
package to prove both. That is not a stylistic choice. Every published
reconstruction rate in the wild is computed by code that already has the answer
in scope, and the number it prints is therefore an upper bound on what an
auditor with only the log could have got.

What a reconstruction needs, in order:

1. the **candidate set**, or there is no argmax to redo and the best the log can
   do is read the action back. ``candidates`` is 96 bytes and arrives twelfth
   down the ladder.
2. the **action**, or there is nothing to check the answer against. Reading the
   action back is not reconstruction; it is the thing reconstruction is checked
   with.
3. as many of the **six terms** as the record still carries in a *usable* state.
   Hashed is not usable. Truncated is not usable. Redacted-away is not usable.
   Present is not usable.

:func:`reconstruct` scores over exactly the terms the record supports and drops
the rest to zero, because that is what an honest reconstruction does with a
missing input. Whether the answer survives that depends on the margin, and the
margin is not distributed the way anybody hopes: see
:func:`~.runs.margin_histogram`.

:func:`answered` scores the ten questions of :data:`~.fields.QUESTIONS` against
one record. Nine can be answered by some schema. The tenth -- *what did it NOT
see?* -- cannot be answered by any schema at any width under any setting, and
:func:`question_scores` asserts that rather than mentioning it.
"""

from __future__ import annotations

from typing import Any, Sequence

from .decide import TERM_NAMES, argmax
from .fields import (
    ACTION_FIELD,
    CANDIDATE_FIELD,
    QUESTIONS,
    SENSITIVE,
    terms_from,
)


def usable_terms(record: Any) -> tuple[str, ...]:
    """Which of the six scoring terms this record can still support. Sorted."""
    return terms_from(tuple(record.usable))


def reconstruct(record: Any) -> dict:
    """Re-derive one decision from one record. Nothing else is in scope.

    ``verifiable`` means the record carries both the candidate set and the
    action, so the reconstruction can be checked at all. ``matches`` means it
    was checked and it agreed. A record that is not verifiable is counted as a
    failure, which is the honest treatment: an auditor who cannot check the
    answer did not reconstruct anything.
    """
    usable = tuple(record.usable)
    seen = set(usable)
    values = record.values
    terms = terms_from(usable)
    has_candidates = CANDIDATE_FIELD in seen
    has_action = ACTION_FIELD in seen
    if not has_candidates:
        return {
            "verifiable": False,
            "derived": "",
            "recorded": str(values.get(ACTION_FIELD, "")),
            "matches": False,
            "terms": terms,
            "terms_missing": tuple(t for t in TERM_NAMES if t not in set(terms)),
            "margin": 0,
            "why": "no candidate set: there is no argmax to redo",
        }
    derived, _top, margin = argmax(values, terms)
    recorded = str(values.get(ACTION_FIELD, ""))
    return {
        "verifiable": has_action,
        "derived": derived,
        "recorded": recorded,
        "matches": has_action and derived == recorded,
        "terms": terms,
        "terms_missing": tuple(t for t in TERM_NAMES if t not in set(terms)),
        "margin": margin,
        "why": "" if has_action else "no action: nothing to check against",
    }


def answered(record: Any) -> tuple[str, ...]:
    """Which of the ten review questions this record can answer. Sorted by id."""
    seen = set(record.usable)
    terms = set(terms_from(tuple(record.usable)))
    out = []
    for question in QUESTIONS:
        if not question.answerable_ever:
            continue
        if question.needs_candidates and CANDIDATE_FIELD not in seen:
            continue
        if any(name not in seen for name in question.fields):
            continue
        if any(term not in terms for term in question.terms):
            continue
        out.append(question.id)
    return tuple(out)


def replay_records(records: Sequence[Any]) -> dict:
    """Reconstruction over a list of records, from the records alone.

    No corpus, no ground truth beyond what each record carries about itself.
    This is the number an auditor could actually produce.
    """
    total = len(records)
    results = [reconstruct(r) for r in records]
    verifiable = sum(1 for r in results if r["verifiable"])
    matched = sum(1 for r in results if r["matches"])
    return {
        "records": total,
        "verifiable": verifiable,
        "verifiable_share": (verifiable / float(total)) if total else 0.0,
        "reconstructed": matched,
        "reconstruction_rate": (matched / float(total)) if total else 0.0,
        "rate_among_verifiable": (matched / float(verifiable)) if verifiable else 0.0,
        "unverifiable_for_want_of_candidates":
            sum(1 for r in results if "candidate" in r["why"]),
        "unverifiable_for_want_of_the_action":
            sum(1 for r in results if "action" in r["why"]),
        "mean_terms_available":
            (sum(len(r["terms"]) for r in results) / float(total)) if total else 0.0,
    }


def question_scores(records: Sequence[Any]) -> dict:
    """How many of the ten questions the log can answer, question by question."""
    total = len(records)
    counts = {question.id: 0 for question in QUESTIONS}
    for record in records:
        for qid in answered(record):
            counts[qid] += 1
    rows = []
    for question in QUESTIONS:
        rows.append({
            "id": question.id,
            "text": question.text,
            "answered": counts[question.id],
            "share": (counts[question.id] / float(total)) if total else 0.0,
            "answerable_ever": question.answerable_ever,
            "needs": list(question.fields) + ["term:%s" % t for t in question.terms],
        })
    everywhere = [r["id"] for r in rows if total and r["answered"] == total]
    nowhere = [r["id"] for r in rows if r["answered"] == 0]
    return {
        "records": total,
        "questions": len(QUESTIONS),
        "rows": rows,
        "answered_on_every_record": everywhere,
        "answered_on_no_record": nowhere,
        "structurally_unanswerable":
            [q.id for q in QUESTIONS if not q.answerable_ever],
        "one_question_is_unanswerable_at_any_width":
            sum(1 for q in QUESTIONS if not q.answerable_ever) == 1,
        "mean_questions_answered":
            (sum(len(answered(r)) for r in records) / float(total)) if total else 0.0,
    }


def field_ablation(records: Sequence[Any]) -> dict:
    """What one field is worth, measured by taking it away one at a time.

    The record set is fixed; a field is removed from every record's *usable*
    set and the reconstruction is re-run. The three sensitive fields are marked,
    because those are the three a compliance review will make you remove and the
    ablation prices that removal in reconstructions rather than in adjectives.
    """
    base = replay_records(records)
    base_questions = question_scores(records)["mean_questions_answered"]
    names: list[str] = []
    for record in records:
        for name in record.usable:
            if name not in names:
                names.append(name)
    rows = []
    for name in sorted(names):
        shadow = [_without(r, name) for r in records]
        after = replay_records(shadow)
        rows.append({
            "field": name,
            "sensitive": name in set(SENSITIVE),
            "reconstructed": after["reconstructed"],
            "lost": base["reconstructed"] - after["reconstructed"],
            "questions_lost":
                base_questions - question_scores(shadow)["mean_questions_answered"],
        })
    ranked = sorted(rows, key=lambda r: (-r["lost"], r["field"]))
    return {
        "baseline_reconstructed": base["reconstructed"],
        "records": len(records),
        "rows": ranked,
        "most_load_bearing": ranked[0]["field"] if ranked else "",
        "most_load_bearing_cost": ranked[0]["lost"] if ranked else 0,
        "fields_worth_nothing": [r["field"] for r in ranked if r["lost"] == 0],
        "sensitive_fields_in_the_top_three":
            sum(1 for r in ranked[:3] if r["sensitive"]),
        "total_lost_if_every_sensitive_field_goes":
            base["reconstructed"] - replay_records(
                [_without_all(r, SENSITIVE) for r in records])["reconstructed"],
    }


class _View:
    """A record with a narrower usable set. Deliberately not a Record: this
    module is not allowed to know what a Record is."""

    __slots__ = ("usable", "values", "present", "stamp")

    def __init__(self, usable: tuple[str, ...], values: dict, present: tuple,
                 stamp: int) -> None:
        self.usable = usable
        self.values = values
        self.present = present
        self.stamp = stamp


def _without(record: Any, name: str) -> _View:
    usable = tuple(n for n in record.usable if n != name)
    values = {k: v for k, v in sorted(record.values.items()) if k != name}
    return _View(usable, values, tuple(record.present), record.stamp)


def _without_all(record: Any, names: Sequence[str]) -> _View:
    gone = set(names)
    usable = tuple(n for n in record.usable if n not in gone)
    values = {k: v for k, v in sorted(record.values.items()) if k not in gone}
    return _View(usable, values, tuple(record.present), record.stamp)


__all__ = [
    "usable_terms",
    "reconstruct",
    "answered",
    "replay_records",
    "question_scores",
    "field_ablation",
]
