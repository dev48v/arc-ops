"""L6 -- Audit trails. BUILT.

    Can I reconstruct why it did that, from logs alone?

L5 bounds what a wrong agent can reach. Nothing in it reconstructs *why* it
reached. This level is the one that asks, and the answer is not the one the
question expects.

The whole level in one sentence: **an audit trail's completeness and its
reconstructability are different quantities, they are optimised by opposite
decisions, and every metric a log reports about itself measures the first one.**
Measured, over twenty-four hand-written runs and one hundred and fifty-six
decisions:

* at the reference settings the log reconstructs **84 of 156 decisions (53.85%)**
  -- **81.40%** of the ones nobody will ever ask about and **36.84%** of the
  thirty-eight irreversible ones, which are the only steps a person opens an
  audit trail to read. It is worst exactly where it is read.
* **hashing a sensitive field instead of dropping it buys +0.1406 of field-fill
  rate and exactly ZERO reconstructions.** The two settings destroy identical
  information. Only the number they report differs.
* the schema's last three fields -- the prompt, the tool payload and the
  retrieved context, the three that carry a reason -- cost **5,264 bytes a run
  and buy 0 reconstructions**, because the redaction that a compliance review
  requires makes them unreadable at every width. Under those settings *would it
  decide the same way again* is unanswerable at **every** width of the schema.
* a per-record size cap is not a size limit, it is a **filter**: at 512 bytes,
  ``on_deny``-style dropping keeps **20 of 156** records, and those twenty
  retrieved **0.00** documents and made **0** tool calls between them. It keeps
  **4 of the 38** irreversible steps. The chain over those twenty entries
  verifies perfectly.

Eight things are measured rather than asserted, each against a control:

* :mod:`.decide` -- six scoring terms, the argmax, and :func:`~.decide.is_fragile`,
  which asks whether removing any single term changes the decision. 113 of 156
  decisions say yes.
* :mod:`.runs` -- twenty-four hand-written runs. The corpus, and the margins.
* :mod:`.fields` -- fifteen fields, their byte cost, their sensitivity, and the
  ladder they get added in: cheapest first, which is how a log really grows and
  which puts all four reason-carrying fields last.
* :mod:`.journal` -- an append-only hash chain, and the three things it does and
  does not catch. Edits: 20 of 20. Deletions: 19 of 20, because it cannot see
  its own tail. Omissions: **0 of 136**, and a four-byte sequence stamp catches
  all 136.
* :mod:`.recorder` -- three implementations, two settings with no default, and
  :func:`~.recorder.one_record`, which parses the package with :mod:`ast` and
  proves the load-bearing claim: **:mod:`.replay` imports the field table and the
  scoring function and nothing else, so it cannot see the answer it is checked
  against.**
* :mod:`.replay` -- the reconstruction, and the ten questions an incident review
  asks. One of the ten cannot be answered by any schema at any width, because a
  log records what was there and never what was absent.
* :mod:`.retention` -- the L0 door, with L0's real store and real ledger. A retry
  writes a second record; the two-by-two of {keyed log} x {keyed effect} has
  exactly **one** clean cell and is wrong in **both** directions.
* :mod:`.complete` -- every number above, swept over every width, every overflow
  rule, every redaction setting and ten record caps.
* :mod:`.demo` -- all of it, printed by running the code.

Two controls ship, both selectable from ``config.yaml``:

* ``summary_log`` -- THE control named in the spec. A log that records outcomes
  but not inputs, so the reconstruction visibly fails: **0 of 156**. It is worth
  looking at twice, because every field it declares is always populated and it
  therefore scores a **field-fill rate of 1.0000** -- the best number anything on
  this level reports.
* ``none`` -- no log at all. The floor, and the honest comparison for every rate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

from .. import LevelSpec
from .complete import (
    CAPS,
    cap_sweep,
    control_table,
    measure,
    questions_at,
    redaction_is_free_for_the_metric,
    sweep,
    the_chain_proves_the_wrong_thing,
    the_overflow_rule_decides_what_can_lie,
    the_questions_a_review_asks,
    the_steps_a_review_opens,
    what_the_log_reports,
    which_records_the_cap_keeps,
)
from .decide import (
    ACTION_NAMES,
    ACTIONS,
    IRREVERSIBILITY,
    SEED,
    TERM_NAMES,
    argmax,
    below,
    draws,
    fragile_terms,
    is_fragile,
    mix,
    score,
    term_values,
)
from .fields import (
    FIELD_LADDER,
    FIELDS,
    FULL_RECORD_BYTES,
    LADDER_BYTES,
    QUESTIONS,
    SELF_REPORTED,
    SENSITIVE,
    TERM_FIELDS,
    Field,
    Question,
    declared_bytes,
    field_stats,
    schema,
    terms_from,
)
from .journal import Entry, Journal, canonical, chain_stats, deleted, edited, link
from .recorder import (
    ON_OVERFLOW,
    REDACTIONS,
    REFERENCE_MAX_BYTES,
    REFERENCE_WIDTH,
    SUMMARY_FIELDS,
    USES,
    Record,
    Recorder,
    emit,
    field_fill,
    field_values,
    one_record,
    record_corpus,
    reference_recorder,
)
from .replay import (
    answered,
    field_ablation,
    question_scores,
    reconstruct,
    replay_records,
    usable_terms,
)
from .retention import (
    RETRIES,
    one_cell,
    sweep_retries,
    the_log_is_not_the_ledger,
    where_the_duplicate_lands,
)
from .runs import (
    DOC_IDS,
    RUNS,
    TARGETS,
    TOOL_NAMES,
    Run,
    Step,
    all_steps,
    corpus_stats,
    incidents,
    margin_histogram,
    steps_of,
)

SPEC = LevelSpec(
    index=6,
    slug="audit_trails",
    title="Audit trails",
    question="Can I reconstruct why it did that, from logs alone?",
    teaser=(
        "Completeness as a measurable property: replay the decision from the record "
        "with nothing left in memory -- and completeness turns out not to be the "
        "property that matters. Every number a log reports about itself improves as "
        "the schema widens, while the share of decisions anybody could re-derive "
        "from it peaks three fields early and the share of the IRREVERSIBLE ones "
        "runs at 36.84%."
    ),
    control=(
        "summary_log and none: a log that records outcomes but not inputs, so the "
        "reconstruction visibly fails at 0 of 156 while reporting a field-fill rate "
        "of 1.0000, and no log at all."
    ),
    built=True,
    options=("event_log", "summary_log", "none"),
    default="event_log",
)


@dataclass
class AuditPolicy:
    """A live audit policy: a schema, a size cap, and two settings nobody writes.

    Four parts, and only the first is the one people configure. The other three
    decide whether the fields in the first one arrive in a state anybody can
    read.
    """

    use: str
    on_overflow: str
    redact: str
    fields: tuple[str, ...] = ()
    max_bytes: int = REFERENCE_MAX_BYTES

    @property
    def recording(self) -> bool:
        return self.use != "none"

    @property
    def recorder(self) -> Recorder:
        return Recorder(use=self.use, on_overflow=self.on_overflow,
                        redact=self.redact, fields=self.fields,
                        max_bytes=self.max_bytes)

    def declared(self) -> tuple[str, ...]:
        """The fields this policy claims to write."""
        return self.recorder.declared

    def usable_terms(self) -> tuple[str, ...]:
        """Which of the six scoring terms survive the redaction. Sorted.

        The honest bound on a schema: not what it declares, but what it declares
        in a state a reconstruction can read.
        """
        readable = tuple(n for n in self.declared()
                         if n not in set(SENSITIVE) or self.redact == "none")
        return terms_from(readable)

    def blind_terms(self) -> tuple[str, ...]:
        """The terms this policy declares a field for and cannot use."""
        declared_terms = terms_from(self.declared())
        usable = set(self.usable_terms())
        return tuple(t for t in declared_terms if t not in usable)

    def execute(self) -> dict:
        """The whole corpus through this policy. One row of every table."""
        return measure(self.recorder)

    def measure(self) -> dict:
        return measure(self.recorder)

    def as_dict(self) -> dict:
        row = self.execute()
        return {
            "use": self.use,
            "on_overflow": self.on_overflow,
            "redact": self.redact,
            "fields": list(self.fields),
            "declared": len(self.declared()),
            "max_bytes": self.max_bytes,
            "recording": self.recording,
            "declared_bytes_per_record": declared_bytes(len(self.declared())),
            "usable_terms": list(self.usable_terms()),
            "blind_terms": list(self.blind_terms()),
            "records_written": row["records_written"],
            "field_fill_rate": row["field_fill_rate"],
            "reconstruction_rate": row["reconstruction_rate"],
            "incident_rate": row["incident_rate"],
        }


def build(config: Optional[Mapping[str, Any]] = None) -> AuditPolicy:
    """Turn the ``l6_audit_trails`` block of the config into a live audit policy.

    Two settings are required and have **no default anywhere in the stack**:
    ``on_overflow`` and ``redact``.

    ``on_overflow`` decides what a logging pipeline does when a record does not
    fit its cap. Every pipeline has a cap and none of them writes down what
    happens at it. ``truncate_largest`` keeps the field and throws away its
    contents; ``drop_last`` throws away the newest field; ``drop_record`` throws
    away the line. Measured at the reference cap on the raw log, those three
    reconstruct 101, 101 and **20** of 156 -- and the third one is the only
    setting on this level under which the log's own coverage number can fall,
    which is to say the only one that tells you it happened.

    ``redact`` decides what happens to the three sensitive fields, which are also
    three of the six scoring terms. ``hash`` and ``drop`` destroy identical
    information; the first reports a field-fill rate 0.1406 higher than the
    second for it. ``none`` is the only setting that answers *why*, and it does
    that by keeping every prompt and every payload in plain text at 1.59x the
    bytes. A default here would be this project deciding, on your behalf, whether
    your audit trail is evidence or an index.

    ``fields`` is required when ``use = event_log``, because a schema with no
    declared fields is either every field or none and this project will not
    pick. The controls still have to state the ``on_overflow`` and ``redact``
    they ignore, so a control row and a recording row are comparable numbers
    rather than two experiments.
    """
    block = dict((config or {}).get("l6_audit_trails", {}) or {})
    use = str(block.get("use", SPEC.default))
    if use not in USES:
        raise KeyError("l6_audit_trails.use = %r; options are %s" % (use, ", ".join(USES)))
    settings = dict(block.get("settings", {}) or {})

    on_overflow = settings.get("on_overflow")
    if on_overflow is None:
        raise KeyError(
            "l6_audit_trails.settings.on_overflow is required -- every logging "
            "pipeline has a per-record size cap and not one of them writes down "
            "what it does at the cap. It is the difference between a log that "
            "quietly holds a stub where the reasons were and one whose own "
            "coverage number falls far enough for somebody to notice"
        )
    on_overflow = str(on_overflow)
    if on_overflow not in ON_OVERFLOW:
        raise KeyError("on_overflow = %r; options are %s"
                       % (on_overflow, ", ".join(ON_OVERFLOW)))

    redact = settings.get("redact")
    if redact is None:
        raise KeyError(
            "l6_audit_trails.settings.redact is required -- the three sensitive "
            "fields are three of the six scoring terms, so this setting decides "
            "whether the log is evidence or an index. 'hash' and 'drop' remove "
            "exactly the same information and report a field-fill rate 0.1406 "
            "apart"
        )
    redact = str(redact)
    if redact not in REDACTIONS:
        raise KeyError("redact = %r; options are %s" % (redact, ", ".join(REDACTIONS)))

    declared = settings.get("fields")
    if use == "event_log" and declared is None:
        raise KeyError(
            "l6_audit_trails.settings.fields is required when use = event_log -- a "
            "schema with no declared fields is either everything or nothing, and "
            "which one it is decides whether the level reconstructs 156 decisions "
            "or 0"
        )
    names = tuple(str(n) for n in (declared or ()))
    known = set(f.name for f in FIELDS)
    for name in names:
        if name not in known:
            raise KeyError(
                "l6_audit_trails.settings.fields names %r, which is not one of the "
                "%d fields; run arc-ops l6 for the list" % (name, len(FIELDS))
            )

    max_bytes = int(settings.get("max_bytes", REFERENCE_MAX_BYTES))
    if max_bytes < 1:
        raise ValueError("a record cap of zero writes nothing and measures nothing")

    return AuditPolicy(use=use, on_overflow=on_overflow, redact=redact,
                       fields=names, max_bytes=max_bytes)


__all__ = [
    "SPEC",
    "USES",
    "ON_OVERFLOW",
    "REDACTIONS",
    "SELF_REPORTED",
    "SENSITIVE",
    "SUMMARY_FIELDS",
    "REFERENCE_WIDTH",
    "REFERENCE_MAX_BYTES",
    "FULL_RECORD_BYTES",
    "FIELDS",
    "FIELD_LADDER",
    "LADDER_BYTES",
    "TERM_FIELDS",
    "TERM_NAMES",
    "QUESTIONS",
    "ACTIONS",
    "ACTION_NAMES",
    "IRREVERSIBILITY",
    "DOC_IDS",
    "TOOL_NAMES",
    "TARGETS",
    "RUNS",
    "RETRIES",
    "CAPS",
    "SEED",
    "Field",
    "Question",
    "Run",
    "Step",
    "Entry",
    "Journal",
    "Record",
    "Recorder",
    "AuditPolicy",
    "build",
    "schema",
    "declared_bytes",
    "terms_from",
    "field_stats",
    "mix",
    "below",
    "term_values",
    "score",
    "argmax",
    "is_fragile",
    "fragile_terms",
    "draws",
    "all_steps",
    "steps_of",
    "incidents",
    "corpus_stats",
    "margin_histogram",
    "canonical",
    "link",
    "edited",
    "deleted",
    "chain_stats",
    "field_values",
    "field_fill",
    "emit",
    "record_corpus",
    "reference_recorder",
    "one_record",
    "usable_terms",
    "reconstruct",
    "answered",
    "replay_records",
    "question_scores",
    "field_ablation",
    "one_cell",
    "the_log_is_not_the_ledger",
    "sweep_retries",
    "where_the_duplicate_lands",
    "measure",
    "sweep",
    "questions_at",
    "the_steps_a_review_opens",
    "what_the_log_reports",
    "redaction_is_free_for_the_metric",
    "the_overflow_rule_decides_what_can_lie",
    "which_records_the_cap_keeps",
    "cap_sweep",
    "control_table",
    "the_chain_proves_the_wrong_thing",
    "the_questions_a_review_asks",
]
