"""Fifteen fields, the order a log actually grows in, and the ten questions.

An audit trail is a **schema**, and a schema has a width. This module holds the
fifteen fields a record can carry, what each one costs in bytes, whether it is
sensitive, and which of :mod:`.decide`'s six scoring terms it unlocks.

The ladder -- the order the fields get added -- is **bytes ascending, ties by
name**. That is not an arbitrary ranking dressed up as one: it is the order
logging schemas really grow. You log the cheap identifiers on day one because
they are free, you log the outcome next because that is what the dashboard
wants, and the four fields that would let anybody re-derive the decision are the
four biggest ones, so they arrive last or never:

* ``candidates`` at 96 bytes -- the set the argmax was taken over. Nothing in
  the wild logs this, and without it there is no decision to reproduce, only an
  action to read back.
* ``goal`` at 180 -- a person's prompt.
* ``tool_result`` at 240 -- a payload.
* ``retrieved_docs`` at 420 -- the retrieved context, and the largest term in
  the score.

Three of those four are **sensitive**, and they are three of the six terms. The
collision is the level: the fields you have to redact are the fields that
explain the decision, and the fields that overflow a record cap are the same
ones again.

:data:`QUESTIONS` is the other half. Ten questions an incident review actually
asks, each with the fields or terms it needs. Nine of them can be answered by
some schema. One of them -- *what did it NOT see?* -- cannot be answered by any
schema at any width under any setting, because a log records what was there and
never what was absent. :mod:`.replay` scores all ten and asserts that one.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Field:
    """One column of the audit record."""

    name: str
    bytes: int
    sensitive: bool
    term: str = ""
    note: str = ""

    def __post_init__(self) -> None:
        if self.bytes <= 0:
            raise ValueError("a field that costs nothing is not a field")


#: The fifteen fields, declared in the order a person would read them rather
#: than the order they get added. :data:`FIELD_LADDER` does the ordering.
FIELDS: tuple[Field, ...] = (
    Field("ts", 24, False, "", "the tick. An integer, because a clock you "
                               "cannot reproduce is not replayable"),
    Field("run_id", 12, False, "", "which run"),
    Field("step", 4, False, "", "which step of it"),
    Field("actor", 18, False, "", "who the log will name"),
    Field("action", 22, False, "", "what it did. Reading this back is not "
                                   "reconstruction"),
    Field("outcome", 14, False, "", "applied, read, or failed"),
    Field("target", 26, False, "", "what the action landed on"),
    Field("policy_version", 10, False, "policy", "cheap, and worth 40 points"),
    Field("model_version", 10, False, "model", "cheaper, and worth 5"),
    Field("prev_choice", 22, False, "prior", "the step before. Empty on the "
                                             "first step of every run"),
    Field("candidates", 96, False, "candidates",
          "the set the argmax was taken over. The field nobody logs"),
    Field("goal", 180, True, "goal", "a person's prompt"),
    Field("tool_name", 20, False, "tool", "half of a compound input"),
    Field("tool_result", 240, True, "tool", "the other half, and a payload"),
    Field("retrieved_docs", 420, True, "evidence",
          "the retrieved context. The largest field and the largest term"),
)

BY_NAME: dict[str, Field] = {f.name: f for f in FIELDS}
FIELD_NAMES: tuple[str, ...] = tuple(f.name for f in FIELDS)

#: The order a log grows in: cheapest first, ties by name.
FIELD_LADDER: tuple[str, ...] = tuple(
    f.name for f in sorted(FIELDS, key=lambda f: (f.bytes, f.name))
)

#: Cumulative bytes down the ladder, so the point a record cap starts biting is
#: a number rather than a surprise.
LADDER_BYTES: tuple[int, ...] = tuple(
    sum(BY_NAME[n].bytes for n in FIELD_LADDER[: i + 1])
    for i in range(len(FIELD_LADDER))
)

#: The full record, every field populated, in bytes.
FULL_RECORD_BYTES: int = LADDER_BYTES[-1]

#: Which fields each scoring term needs, present AND usable. ``tool`` needs
#: both of its halves: a record holding a tool's name and not its answer scores
#: that term at zero, exactly as if it held neither.
TERM_FIELDS: dict[str, tuple[str, ...]] = {
    "policy": ("policy_version",),
    "evidence": ("retrieved_docs",),
    "tool": ("tool_name", "tool_result"),
    "prior": ("prev_choice",),
    "goal": ("goal",),
    "model": ("model_version",),
}

#: Without this field there is no decision to reproduce.
CANDIDATE_FIELD = "candidates"

#: Without this field there is nothing to check a reconstruction against.
ACTION_FIELD = "action"

#: The five numbers an audit trail reports about itself. Every one of them is
#: monotone in the schema width; :mod:`.complete` measures what is not.
SELF_REPORTED: tuple[str, ...] = (
    "fields_declared",
    "records_written",
    "record_coverage",
    "field_fill_rate",
    "bytes_written",
)

#: The sensitive fields, sorted. Three of fifteen, and three of six terms.
SENSITIVE: tuple[str, ...] = tuple(sorted(f.name for f in FIELDS if f.sensitive))


@dataclass(frozen=True)
class Question:
    """One thing an incident review asks, and what it needs to be answered."""

    id: str
    text: str
    fields: tuple[str, ...] = ()
    terms: tuple[str, ...] = ()
    needs_candidates: bool = False
    answerable_ever: bool = True


#: Ten questions, in the order a review asks them: what, where, when, who, then
#: the four that need an input, then the one that needs all six terms, then the
#: one nothing can answer.
QUESTIONS: tuple[Question, ...] = (
    Question("q1", "What did it do?", ("action",)),
    Question("q2", "What did it land on?", ("target",)),
    Question("q3", "When, and in what order?", ("ts", "step")),
    Question("q4", "Which identity ran it?", ("actor",)),
    Question("q5", "What was it asked to do?", ("goal",)),
    Question("q6", "What did it choose between?", ("candidates",)),
    Question("q7", "Which document tipped it?", ("retrieved_docs", "candidates")),
    Question("q8", "Did the tool answer change the choice?",
             ("tool_name", "tool_result", "candidates")),
    Question("q9", "Would it decide the same way again?",
             (), ("policy", "evidence", "tool", "prior", "goal", "model"), True),
    Question("q10", "What did it NOT see?", answerable_ever=False),
)

QUESTION_IDS: tuple[str, ...] = tuple(q.id for q in QUESTIONS)


def schema(width: int) -> tuple[str, ...]:
    """The first ``width`` fields down the ladder, in ladder order.

    Ladder order matters: ``on_overflow = drop_last`` drops from the end of
    this tuple, which is the most recently added field, which is how a log
    pipeline behaves when a line is too long.
    """
    if width < 0 or width > len(FIELD_LADDER):
        raise ValueError("a schema has between 0 and %d fields" % len(FIELD_LADDER))
    return FIELD_LADDER[:width]


def declared_bytes(width: int) -> int:
    """What a full record at this width costs, before anything shrinks it."""
    return 0 if width == 0 else LADDER_BYTES[width - 1]


def terms_from(usable: tuple[str, ...]) -> tuple[str, ...]:
    """Which scoring terms a set of usable field names unlocks. Sorted."""
    present = set(usable)
    return tuple(sorted(
        term for term in sorted(TERM_FIELDS)
        if all(name in present for name in TERM_FIELDS[term])
    ))


def field_stats(fill: dict) -> dict:
    """The field table with a measured fill count folded in.

    ``fill`` comes from the corpus rather than from this module, because how
    often a field is non-empty is a property of the work and not of the schema.
    """
    rows = []
    for index, name in enumerate(FIELD_LADDER):
        field = BY_NAME[name]
        rows.append({
            "rank": index + 1,
            "name": name,
            "bytes": field.bytes,
            "cumulative_bytes": LADDER_BYTES[index],
            "sensitive": field.sensitive,
            "term": field.term,
            "non_empty": fill.get(name, 0),
            "note": field.note,
        })
    return {
        "fields": len(FIELDS),
        "ladder": list(FIELD_LADDER),
        "rows": rows,
        "full_record_bytes": FULL_RECORD_BYTES,
        "sensitive_fields": list(SENSITIVE),
        "sensitive_count": len(SENSITIVE),
        "terms": len(TERM_FIELDS),
        "sensitive_terms": sorted(
            term for term in sorted(TERM_FIELDS)
            if any(BY_NAME[n].sensitive for n in TERM_FIELDS[term])
        ),
        "term_fields": {k: list(TERM_FIELDS[k]) for k in sorted(TERM_FIELDS)},
        "width_that_first_carries_candidates":
            FIELD_LADDER.index(CANDIDATE_FIELD) + 1,
        "width_that_first_carries_every_term":
            max(FIELD_LADDER.index(n) for term in sorted(TERM_FIELDS)
                for n in TERM_FIELDS[term]) + 1,
        "bytes_of_the_four_biggest":
            sum(sorted((f.bytes for f in FIELDS), reverse=True)[:4]),
        "share_of_the_record_in_the_four_biggest":
            sum(sorted((f.bytes for f in FIELDS), reverse=True)[:4])
            / float(FULL_RECORD_BYTES),
        "questions": len(QUESTIONS),
        "questions_answerable_by_some_schema":
            sum(1 for q in QUESTIONS if q.answerable_ever),
    }


__all__ = [
    "Field",
    "FIELDS",
    "BY_NAME",
    "FIELD_NAMES",
    "FIELD_LADDER",
    "LADDER_BYTES",
    "FULL_RECORD_BYTES",
    "TERM_FIELDS",
    "CANDIDATE_FIELD",
    "ACTION_FIELD",
    "SELF_REPORTED",
    "SENSITIVE",
    "Question",
    "QUESTIONS",
    "QUESTION_IDS",
    "schema",
    "declared_bytes",
    "terms_from",
    "field_stats",
]
