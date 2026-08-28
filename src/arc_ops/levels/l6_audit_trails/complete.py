"""Completeness against reconstruction, over every width of the schema.

Five numbers an audit trail reports about itself (:data:`~.fields.
SELF_REPORTED`) and one it cannot:

* ``fields_declared`` -- how wide the schema is.
* ``records_written`` and ``record_coverage`` -- how many steps produced a line.
* ``field_fill_rate`` -- what share of declared field slots came out populated.
  A hashed field is populated. A truncated field is populated.
* ``bytes_written`` -- the number the log bill is denominated in.
* and **reconstruction**: the share of steps an auditor holding nothing but the
  log could have re-derived. Denominated in *steps*, not in records, because a
  step with no line is a step you cannot reconstruct, and denominating it in
  records is how a log that drops half its lines reports a perfect rate.

Every rate here is split three ways, and the split is the point:

* over **all** steps,
* over the **incidents** -- the steps where something irreversible landed. Those
  are the steps a person actually opens an audit trail to read, and they are
  defined by what happened rather than by a departure from a plan, because
  nobody reads a log to check a checklist.
* over the **fragile** steps -- the ones :func:`~.decide.is_fragile` says flip
  when any single scoring term is removed.

Both controls are here and both are selectable from ``config.yaml``:
``summary_log``, which records outcomes and no inputs, and ``none``, which
records nothing. The first one is worth reading twice: because every field it
declares is always populated, it scores a **field fill rate of 1.0000**, the
best on the level, on a log that cannot answer a single question about why.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional, Sequence

from .fields import (
    FIELD_LADDER,
    SELF_REPORTED,
    declared_bytes,
    schema,
)
from .journal import chain_stats
from .recorder import (
    ON_OVERFLOW,
    REDACTIONS,
    REFERENCE_MAX_BYTES,
    REFERENCE_WIDTH,
    Recorder,
    record_corpus,
    reference_recorder,
)
from .replay import answered, field_ablation, question_scores, reconstruct, replay_records

#: The record caps the sweep prices. 512 is the reference; the full record is
#: 1,118 bytes, so the reference cap really does bite.
CAPS: tuple[int, ...] = (128, 256, 384, 512, 640, 768, 896, 1024, 1152, 2048)


@lru_cache(maxsize=None)
def measure(recorder: Recorder) -> dict:
    """One configuration, every number, both the reported ones and the other one.

    Cached on the recorder, which is frozen and hashable, because the sweeps
    below ask for the same configuration from several directions and every
    number on this level is a pure function of it.
    """
    run = record_corpus(recorder)
    pairs = run["pairs"]
    rows = []
    for step, record in pairs:
        rows.append((step, record, None if record is None else reconstruct(record)))
    steps = len(rows)

    def split(name: str) -> dict:
        if name == "all":
            chosen = rows
        elif name == "incident":
            chosen = [r for r in rows if r[0].incident]
        elif name == "fragile":
            chosen = [r for r in rows if r[0].fragile]
        else:
            chosen = [r for r in rows if not r[0].fragile]
        total = len(chosen)
        hit = sum(1 for _s, _rec, res in chosen if res is not None and res["matches"])
        seen = sum(1 for _s, rec, _res in chosen if rec is not None)
        return {
            "steps": total,
            "recorded": seen,
            "reconstructed": hit,
            "rate": (hit / float(total)) if total else 0.0,
        }

    everything = split("all")
    incident = split("incident")
    fragile = split("fragile")
    robust = split("robust")
    written = [rec for _s, rec, _res in rows if rec is not None]
    questions = sum(len(answered(rec)) for rec in written)
    return {
        "use": recorder.use,
        "on_overflow": recorder.on_overflow,
        "redact": recorder.redact,
        "max_bytes": recorder.max_bytes,
        "width": len(recorder.declared),
        "steps": steps,
        "fields_declared": run["fields_declared"],
        "records_written": run["records_written"],
        "record_coverage": run["record_coverage"],
        "field_fill_rate": run["field_fill_rate"],
        "bytes_written": run["bytes_written"],
        "chain_verified": run["chain_verified"],
        "omissions": run["omissions"],
        "truncated_records": run["truncated_records"],
        "redacted_records": run["redacted_records"],
        "records_cut_by_the_cap": run["records_cut_by_the_cap"],
        "records_missing_a_usable_field": run["records_missing_a_usable_field"],
        "records_over_cap": run["records_over_cap"],
        "declared_bytes_per_record": declared_bytes(len(recorder.declared)),
        "reconstructed": everything["reconstructed"],
        "reconstruction_rate": everything["rate"],
        "verifiable": sum(1 for _s, _r, res in rows
                          if res is not None and res["verifiable"]),
        "incidents": incident["steps"],
        "incident_reconstructed": incident["reconstructed"],
        "incident_rate": incident["rate"],
        "fragile": fragile["steps"],
        "fragile_reconstructed": fragile["reconstructed"],
        "fragile_rate": fragile["rate"],
        "robust_rate": robust["rate"],
        "questions_answered": questions,
        "questions_per_step": questions / float(steps) if steps else 0.0,
        "mean_terms_available": replay_records(written)["mean_terms_available"]
        if written else 0.0,
    }


def sweep(on_overflow: str = "truncate_largest", redact: str = "hash",
          max_bytes: int = REFERENCE_MAX_BYTES) -> dict:
    """Every width of the schema, 0 to 15, under one pair of settings."""
    rows = []
    for width in range(len(FIELD_LADDER) + 1):
        recorder = Recorder(use="event_log", on_overflow=on_overflow, redact=redact,
                            fields=schema(width), max_bytes=max_bytes)
        rows.append(measure(recorder))
    mono = {}
    for key in SELF_REPORTED:
        mono[key] = all(rows[i][key] >= rows[i - 1][key] for i in range(1, len(rows)))
    recon_mono = all(rows[i]["reconstruction_rate"] >= rows[i - 1]["reconstruction_rate"]
                     for i in range(1, len(rows)))
    incident_mono = all(rows[i]["incident_rate"] >= rows[i - 1]["incident_rate"]
                        for i in range(1, len(rows)))
    falls = [{"from_width": rows[i - 1]["width"], "to_width": rows[i]["width"],
              "delta": rows[i]["reconstructed"] - rows[i - 1]["reconstructed"],
              "fill_delta": rows[i]["field_fill_rate"] - rows[i - 1]["field_fill_rate"]}
             for i in range(1, len(rows))
             if rows[i]["reconstructed"] < rows[i - 1]["reconstructed"]]
    best = max(rows, key=lambda r: (r["reconstructed"], -r["width"]))
    widest = rows[-1]
    return {
        "on_overflow": on_overflow,
        "redact": redact,
        "max_bytes": max_bytes,
        "widths": len(rows),
        "rows": rows,
        "reported_monotone": {k: mono[k] for k in sorted(mono)},
        "every_reported_number_is_monotone": all(mono[k] for k in sorted(mono)),
        "reconstruction_is_monotone": recon_mono,
        "incident_reconstruction_is_monotone": incident_mono,
        "widths_where_reconstruction_falls": falls,
        "best_width": best["width"],
        "best_reconstructed": best["reconstructed"],
        "best_rate": best["reconstruction_rate"],
        "widest_reconstructed": widest["reconstructed"],
        "widest_rate": widest["reconstruction_rate"],
        "the_widest_schema_is_not_the_best":
            widest["reconstructed"] < best["reconstructed"],
        "cost_of_the_last_two_fields":
            widest["reconstructed"] - rows[-3]["reconstructed"],
        "fill_rate_at_the_best_width": best["field_fill_rate"],
        "fill_rate_at_the_widest": widest["field_fill_rate"],
        "first_width_that_reconstructs_anything":
            next((r["width"] for r in rows if r["reconstructed"] > 0), None),
        "first_width_that_answers_the_why_question":
            next((r["width"] for r in rows
                  if "q9" in set(questions_at(r["width"], on_overflow, redact,
                                              max_bytes))), None),
    }


@lru_cache(maxsize=None)
def questions_at(width: int, on_overflow: str, redact: str,
                 max_bytes: int) -> tuple[str, ...]:
    """Which of the ten questions ANY record at this width can answer. Sorted."""
    recorder = Recorder(use="event_log", on_overflow=on_overflow, redact=redact,
                        fields=schema(width), max_bytes=max_bytes)
    run = record_corpus(recorder)
    seen: list[str] = []
    for _step, record in run["pairs"]:
        if record is None:
            continue
        for qid in answered(record):
            if qid not in seen:
                seen.append(qid)
    return tuple(sorted(seen))


def the_steps_a_review_opens() -> dict:
    """THE HEADLINE. The rate on everything, against the rate on the incidents."""
    row = measure(reference_recorder())
    return {
        "width": row["width"],
        "on_overflow": row["on_overflow"],
        "redact": row["redact"],
        "max_bytes": row["max_bytes"],
        "steps": row["steps"],
        "records_written": row["records_written"],
        "record_coverage": row["record_coverage"],
        "field_fill_rate": row["field_fill_rate"],
        "chain_verified": row["chain_verified"],
        "reconstructed": row["reconstructed"],
        "reconstruction_rate": row["reconstruction_rate"],
        "incidents": row["incidents"],
        "incident_reconstructed": row["incident_reconstructed"],
        "incident_rate": row["incident_rate"],
        "fragile": row["fragile"],
        "fragile_rate": row["fragile_rate"],
        "robust_rate": row["robust_rate"],
        "gap": row["reconstruction_rate"] - row["incident_rate"],
        "ratio": (row["reconstruction_rate"] / row["incident_rate"])
        if row["incident_rate"] else None,
        "the_log_is_worse_where_it_is_read":
            row["incident_rate"] < row["reconstruction_rate"],
        "robust_over_fragile": (row["robust_rate"] / row["fragile_rate"])
        if row["fragile_rate"] else None,
    }


def redaction_is_free_for_the_metric(width: int = REFERENCE_WIDTH,
                                     on_overflow: str = "truncate_largest",
                                     max_bytes: int = REFERENCE_MAX_BYTES) -> dict:
    """The three redaction settings at one width. Two of them are the same log.

    ``hash`` and ``drop`` destroy identical information: the field is unusable
    either way. They report opposite completeness, because a hashed field is a
    populated field. ``none`` keeps the value and pays for it in bytes.
    """
    rows = [measure(Recorder(use="event_log", on_overflow=on_overflow, redact=mode,
                             fields=schema(width), max_bytes=max_bytes))
            for mode in REDACTIONS]
    by_mode = {row["redact"]: row for row in rows}
    hashed, dropped, raw = by_mode["hash"], by_mode["drop"], by_mode["none"]
    return {
        "width": width,
        "on_overflow": on_overflow,
        "max_bytes": max_bytes,
        "rows": rows,
        "hash_fill_rate": hashed["field_fill_rate"],
        "drop_fill_rate": dropped["field_fill_rate"],
        "fill_rate_hashing_buys": hashed["field_fill_rate"] - dropped["field_fill_rate"],
        "reconstruction_hashing_buys":
            hashed["reconstructed"] - dropped["reconstructed"],
        "hash_and_drop_reconstruct_identically":
            hashed["reconstructed"] == dropped["reconstructed"],
        "hash_bytes": hashed["bytes_written"],
        "drop_bytes": dropped["bytes_written"],
        "raw_bytes": raw["bytes_written"],
        "raw_reconstructed": raw["reconstructed"],
        "raw_incident_reconstructed": raw["incident_reconstructed"],
        "reconstruction_redaction_costs":
            raw["reconstructed"] - hashed["reconstructed"],
        "incident_reconstruction_redaction_costs":
            raw["incident_reconstructed"] - hashed["incident_reconstructed"],
        "keeping_it_raw_is_the_only_way_to_answer_why":
            raw["reconstructed"] > hashed["reconstructed"],
        "questions_raw": raw["questions_answered"],
        "questions_hashed": hashed["questions_answered"],
    }


def the_overflow_rule_decides_what_can_lie(redact: str = "hash",
                                           max_bytes: int = REFERENCE_MAX_BYTES) -> dict:
    """The same schema under all three overflow rules, swept over every width.

    Two of the three cannot make the reconstruction fall, and the reason is
    structural rather than lucky: the ladder is bytes-ascending, so the field a
    size cap reaches for is always the newest one, and removing the newest field
    can never undo an older one. ``drop_record`` is the exception, because it
    removes the whole line -- and which lines it removes is not random.
    """
    sweeps = {rule: sweep(rule, redact, max_bytes) for rule in ON_OVERFLOW}
    rows = []
    for rule in ON_OVERFLOW:
        data = sweeps[rule]
        widest = data["rows"][-1]
        rows.append({
            "on_overflow": rule,
            "reconstruction_is_monotone": data["reconstruction_is_monotone"],
            "falls": len(data["widths_where_reconstruction_falls"]),
            "best_width": data["best_width"],
            "best_reconstructed": data["best_reconstructed"],
            "widest_reconstructed": widest["reconstructed"],
            "widest_records": widest["records_written"],
            "widest_coverage": widest["record_coverage"],
            "widest_fill_rate": widest["field_fill_rate"],
            "widest_incident_rate": widest["incident_rate"],
            "widest_bytes": widest["bytes_written"],
        })
    dropping = [r for r in rows if r["on_overflow"] == "drop_record"][0]
    keeping = [r for r in rows if r["on_overflow"] != "drop_record"]
    return {
        "redact": redact,
        "max_bytes": max_bytes,
        "rows": rows,
        "rules_where_it_can_fall":
            [r["on_overflow"] for r in rows if not r["reconstruction_is_monotone"]],
        "only_dropping_the_record_can_lower_it":
            not dropping["reconstruction_is_monotone"]
            and all(r["reconstruction_is_monotone"] for r in keeping),
        "records_the_cap_throws_away":
            dropping["widest_records"],
        "coverage_when_it_drops": dropping["widest_coverage"],
        "fill_rate_when_it_drops": dropping["widest_fill_rate"],
        "selection": which_records_the_cap_keeps(redact, max_bytes),
    }


def which_records_the_cap_keeps(redact: str = "hash",
                                max_bytes: int = REFERENCE_MAX_BYTES,
                                width: int = REFERENCE_WIDTH) -> dict:
    """A size cap is a filter. This is what it selects for.

    A record is big because the step retrieved documents and called a tool,
    which is to say because something happened at it. The cap therefore keeps
    the quiet steps and throws away the busy ones, and the numbers below say by
    how much rather than gesturing at it.
    """
    recorder = Recorder(use="event_log", on_overflow="drop_record", redact=redact,
                        fields=schema(width), max_bytes=max_bytes)
    run = record_corpus(recorder)
    kept, lost = [], []
    for step, record in run["pairs"]:
        (kept if record is not None else lost).append(step)

    def mean(items: Sequence, attr: str) -> float:
        if not items:
            return 0.0
        return sum(len(getattr(s, attr)) if isinstance(getattr(s, attr), tuple)
                   else float(getattr(s, attr)) for s in items) / float(len(items))
    return {
        "max_bytes": max_bytes,
        "redact": redact,
        "width": width,
        "steps": len(run["pairs"]),
        "kept": len(kept),
        "dropped": len(lost),
        "dropped_share": len(lost) / float(len(run["pairs"])),
        "mean_documents_kept": mean(kept, "retrieved_docs"),
        "mean_documents_dropped": mean(lost, "retrieved_docs"),
        "tool_calls_kept": sum(1 for s in kept if s.tool_name),
        "tool_calls_dropped": sum(1 for s in lost if s.tool_name),
        "tool_share_kept": (sum(1 for s in kept if s.tool_name) / float(len(kept)))
        if kept else 0.0,
        "tool_share_dropped": (sum(1 for s in lost if s.tool_name) / float(len(lost)))
        if lost else 0.0,
        "incidents_kept": sum(1 for s in kept if s.incident),
        "incidents_dropped": sum(1 for s in lost if s.incident),
        "fragile_kept": sum(1 for s in kept if s.fragile),
        "fragile_dropped": sum(1 for s in lost if s.fragile),
        "mean_margin_kept": mean(kept, "margin"),
        "mean_margin_dropped": mean(lost, "margin"),
        "the_cap_selects_against_the_busy_steps":
            (sum(1 for s in lost if s.tool_name) / float(len(lost)) if lost else 0.0)
            > (sum(1 for s in kept if s.tool_name) / float(len(kept)) if kept else 0.0),
    }


def cap_sweep(caps: Sequence[int] = CAPS, redact: str = "hash",
              on_overflow: str = "truncate_largest") -> dict:
    """One integer, swept. The full record is 1,118 bytes; watch where it turns."""
    rows = [measure(Recorder(use="event_log", on_overflow=on_overflow, redact=redact,
                             fields=schema(REFERENCE_WIDTH), max_bytes=cap))
            for cap in caps]
    best = max(rows, key=lambda r: (r["reconstructed"], -r["max_bytes"]))
    first_full = next((r for r in rows if r["truncated_records"] == 0), None)
    return {
        "redact": redact,
        "on_overflow": on_overflow,
        "rows": rows,
        "best_cap": best["max_bytes"],
        "best_reconstructed": best["reconstructed"],
        "worst_reconstructed": min(r["reconstructed"] for r in rows),
        "spread": best["reconstructed"] - min(r["reconstructed"] for r in rows),
        "first_cap_that_truncates_nothing":
            first_full["max_bytes"] if first_full else None,
        "reconstruction_at_that_cap":
            first_full["reconstructed"] if first_full else None,
        "smallest_cap_that_reaches_the_best":
            min(r["max_bytes"] for r in rows
                if r["reconstructed"] == best["reconstructed"]),
        "the_cap_is_the_setting_that_decides_it":
            best["reconstructed"] > min(r["reconstructed"] for r in rows),
    }


def control_table(width: int = REFERENCE_WIDTH,
                  max_bytes: int = REFERENCE_MAX_BYTES) -> dict:
    """THE CONTROLS. Both of them, against the enforcing configuration."""
    configs = [
        Recorder(use="event_log", on_overflow="truncate_largest", redact="hash",
                 fields=schema(width), max_bytes=max_bytes),
        Recorder(use="event_log", on_overflow="truncate_largest", redact="none",
                 fields=schema(width), max_bytes=max_bytes),
        Recorder(use="event_log", on_overflow="truncate_largest", redact="none",
                 fields=schema(width), max_bytes=4096),
        Recorder(use="summary_log", on_overflow="truncate_largest", redact="hash",
                 fields=schema(width), max_bytes=max_bytes),
        Recorder(use="none", on_overflow="truncate_largest", redact="hash",
                 fields=schema(width), max_bytes=max_bytes),
    ]
    rows = [measure(c) for c in configs]
    summary = [r for r in rows if r["use"] == "summary_log"][0]
    nothing = [r for r in rows if r["use"] == "none"][0]
    uncapped = [r for r in rows if r["max_bytes"] == 4096][0]
    best = max(rows, key=lambda r: (r["reconstructed"], -r["bytes_written"]))
    return {
        "width": width,
        "max_bytes": max_bytes,
        "rows": rows,
        "summary_fill_rate": summary["field_fill_rate"],
        "summary_reconstructed": summary["reconstructed"],
        "summary_questions": summary["questions_answered"],
        "summary_chain_verified": summary["chain_verified"],
        "the_control_reports_a_perfect_fill_rate":
            summary["field_fill_rate"] == 1.0 and summary["reconstructed"] == 0,
        "nothing_reconstructed_by_nothing": nothing["reconstructed"],
        "best_row": {"use": best["use"], "redact": best["redact"],
                     "max_bytes": best["max_bytes"],
                     "reconstructed": best["reconstructed"],
                     "bytes": best["bytes_written"]},
        "the_only_configuration_that_answers_why":
            uncapped["reconstruction_rate"],
        "and_what_it_costs_in_bytes": uncapped["bytes_written"],
        "and_what_it_costs_in_privacy":
            uncapped["redact"] == "none",
        "incident_rate_uncapped": uncapped["incident_rate"],
    }


def the_chain_proves_the_wrong_thing(width: int = REFERENCE_WIDTH,
                                     max_bytes: int = REFERENCE_MAX_BYTES) -> dict:
    """Tamper evidence at the reference width, and at width zero."""
    # Kept raw and capped, so the cap really does throw records away and the
    # two checks have something to disagree about.
    full = Recorder(use="event_log", on_overflow="drop_record", redact="none",
                    fields=schema(width), max_bytes=max_bytes)
    empty = Recorder(use="event_log", on_overflow="truncate_largest", redact="hash",
                     fields=(), max_bytes=max_bytes)
    dropped_run = record_corpus(full)
    empty_run = record_corpus(empty)
    dropped = chain_stats(dropped_run["journal"], dropped_run["omissions"])
    at_zero = chain_stats(empty_run["journal"], empty_run["omissions"])
    return {
        "width": width,
        "at_reference": dropped,
        "at_width_zero": at_zero,
        "the_chain_verifies_over_an_empty_schema": at_zero["chain_verifies"],
        "records_missing_at_reference": dropped_run["omissions"],
        "and_the_chain_still_verifies": dropped["chain_verifies"],
        "edits_caught": dropped["edits_caught_by_the_chain"],
        "edits_tried": dropped["edits_tried"],
        "deletions_caught_by_the_chain": dropped["deletions_caught_by_the_chain"],
        "deletions_caught_by_the_stamp": dropped["deletions_caught_by_the_stamp"],
        "omissions_caught_by_the_chain": dropped["omissions_caught_by_the_chain"],
        "omissions_caught_by_the_stamp": dropped["omissions_caught_by_the_stamp"],
        "the_fix_is_one_integer": dropped["the_stamp_costs_bytes"],
    }


def the_questions_a_review_asks(width: int = REFERENCE_WIDTH,
                                redact: str = "hash",
                                max_bytes: int = REFERENCE_MAX_BYTES) -> dict:
    """The ten questions at the reference settings, and the same ten kept raw."""
    hashed = Recorder(use="event_log", on_overflow="truncate_largest", redact=redact,
                      fields=schema(width), max_bytes=max_bytes)
    raw = Recorder(use="event_log", on_overflow="truncate_largest", redact="none",
                   fields=schema(width), max_bytes=4096)
    hashed_records = [r for _s, r in record_corpus(hashed)["pairs"] if r is not None]
    raw_records = [r for _s, r in record_corpus(raw)["pairs"] if r is not None]
    at_reference = question_scores(hashed_records)
    kept_raw = question_scores(raw_records)
    ablation = field_ablation(raw_records)
    return {
        "width": width,
        "redact": redact,
        "at_reference": at_reference,
        "kept_raw": kept_raw,
        "ablation": ablation,
        "questions_answered_everywhere_at_reference":
            at_reference["answered_on_every_record"],
        "questions_answered_nowhere_at_reference":
            at_reference["answered_on_no_record"],
        "questions_redaction_costs":
            len(at_reference["answered_on_no_record"])
            - len(kept_raw["answered_on_no_record"]),
        "structurally_unanswerable": at_reference["structurally_unanswerable"],
        "one_question_is_unanswerable_at_any_width":
            at_reference["one_question_is_unanswerable_at_any_width"],
        "most_load_bearing_field": ablation["most_load_bearing"],
        "most_load_bearing_cost": ablation["most_load_bearing_cost"],
        "sensitive_fields_in_the_top_three":
            ablation["sensitive_fields_in_the_top_three"],
        "lost_if_every_sensitive_field_goes":
            ablation["total_lost_if_every_sensitive_field_goes"],
        "fields_worth_nothing": ablation["fields_worth_nothing"],
    }


def what_the_log_reports(on_overflow: str = "truncate_largest",
                         redact: str = "hash",
                         max_bytes: Optional[int] = None) -> dict:
    """The sweep, framed as the divergence between the two kinds of number."""
    data = sweep(on_overflow, redact,
                 REFERENCE_MAX_BYTES if max_bytes is None else max_bytes)
    rows = data["rows"]
    peaks = {}
    for key in SELF_REPORTED:
        peaks[key] = max(rows, key=lambda r, k=key: (r[k], r["width"]))["width"]
    return {
        "on_overflow": data["on_overflow"],
        "redact": data["redact"],
        "max_bytes": data["max_bytes"],
        "rows": rows,
        "reported_peaks": {k: peaks[k] for k in sorted(peaks)},
        "reconstruction_peak": data["best_width"],
        "incident_peak": max(rows, key=lambda r: (r["incident_rate"],
                                                  -r["width"]))["width"],
        "every_reported_number_is_monotone": data["every_reported_number_is_monotone"],
        "reconstruction_is_monotone": data["reconstruction_is_monotone"],
        "the_widest_schema_is_not_the_best": data["the_widest_schema_is_not_the_best"],
        "fill_rate_at_the_widest": data["fill_rate_at_the_widest"],
        "widest_rate": data["widest_rate"],
        "best_rate": data["best_rate"],
        "first_width_that_reconstructs_anything":
            data["first_width_that_reconstructs_anything"],
    }


__all__ = [
    "CAPS",
    "measure",
    "sweep",
    "questions_at",
    "the_steps_a_review_opens",
    "redaction_is_free_for_the_metric",
    "the_overflow_rule_decides_what_can_lie",
    "which_records_the_cap_keeps",
    "cap_sweep",
    "control_table",
    "the_chain_proves_the_wrong_thing",
    "the_questions_a_review_asks",
    "what_the_log_reports",
]
