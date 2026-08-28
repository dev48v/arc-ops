"""Run every L6 measurement and print the table.

``python -m arc_ops.levels.l6_audit_trails.demo``

Nothing in here is narrated. Each block runs the real code and prints what came
back, so a number on the level page, a number in the README and a number in the
test suite are the same number or the build is wrong.
"""

from __future__ import annotations

from typing import Any

from .complete import (
    cap_sweep,
    control_table,
    redaction_is_free_for_the_metric,
    sweep,
    the_chain_proves_the_wrong_thing,
    the_overflow_rule_decides_what_can_lie,
    the_questions_a_review_asks,
    the_steps_a_review_opens,
    what_the_log_reports,
    which_records_the_cap_keeps,
)
from .decide import draws
from .fields import field_stats
from .recorder import field_fill, one_record
from .retention import sweep_retries, the_log_is_not_the_ledger, where_the_duplicate_lands
from .runs import corpus_stats, margin_histogram


def _headlines(result: dict, *drop: str) -> dict:
    """Everything but the big row lists. Sorted, because this package may not
    iterate a mapping in whatever order it happens to be in -- ``one_record``
    checks that, and this module is one of the nine it parses."""
    skip = set(drop) or {"rows"}
    return {k: v for k, v in sorted(result.items()) if k not in skip}


def measure_all(**_kwargs: Any) -> dict:
    """Every headline number in one dict, for the tests and the page to compare."""
    return {
        "door": one_record(),
        "corpus": _headlines(corpus_stats(), "steps_per_run", "flipping_terms"),
        "margins": margin_histogram(),
        "draw": _headlines(draws(), "rows"),
        "fields": _headlines(field_stats(field_fill()), "rows", "term_fields"),
        "sweep": _headlines(sweep(), "rows", "widths_where_reconstruction_falls",
                            "reported_monotone"),
        "headline": the_steps_a_review_opens(),
        "reports": _headlines(what_the_log_reports(), "rows", "reported_peaks"),
        "questions": _headlines(the_questions_a_review_asks(),
                                "at_reference", "kept_raw", "ablation"),
        "redaction": _headlines(redaction_is_free_for_the_metric()),
        "overflow": _headlines(the_overflow_rule_decides_what_can_lie("none"),
                               "rows", "selection"),
        "selection": which_records_the_cap_keeps("none"),
        "caps": _headlines(cap_sweep(redact="none")),
        "caps_hashed": _headlines(cap_sweep()),
        "chain": _headlines(the_chain_proves_the_wrong_thing(),
                            "at_reference", "at_width_zero"),
        "l0_door": _headlines(the_log_is_not_the_ledger(), "cells"),
        "retry_sweep": _headlines(sweep_retries()),
        "duplicates": where_the_duplicate_lands(),
        "controls": _headlines(control_table()),
    }


def main() -> int:  # pragma: no cover - console output
    print("Arc Ops  -  L6 Audit trails  -  every number below is computed, not quoted\n")

    door = one_record()
    print("0. One pen. %d modules parsed with ast, not grepped." % door["modules"])
    print("   imports that could reach a clock, a logger, a socket or a file: %d"
          % len(door["forbidden_imports"]))
    print("   calls to open / time.time / logging.getLogger / eval: %d"
          % len(door["forbidden_calls"]))
    print("   module-level imports of os, io or ast: %d  (allowed only inside "
          "one_record)" % len(door["module_level_deferred_imports"]))
    print("   set/dict iterations with no sorted() around them: %d"
          % len(door["unsorted_iterations"]))
    print("   call sites that append to a Journal: %d, in %s. Journal subclasses: "
          "%d. reconstruct() overrides: %d."
          % (len(door["pen_call_sites"]), ", ".join(door["pen_functions"]),
             len(door["journal_subclasses"]), len(door["reconstruct_overrides"])))
    print("   replay.py imports only the field table and the scoring function: %s "
          "(%d violations)"
          % (door["the_reconstructor_is_blind"], len(door["blind_violations"])))
    print("   clean: %s" % door["clean"])

    c = corpus_stats()
    print("\n1. THE CORPUS. %d hand-written runs, %d steps, %d actions, %d documents."
          % (c["runs"], c["steps"], c["actions"], c["documents"]))
    print("   %d steps call a tool, %d retrieve nothing, %.4f documents per step."
          % (c["steps_with_a_tool_call"], c["steps_with_no_retrieval"],
             c["mean_documents_per_step"]))
    print("   %d steps are irreversible (%.2f%%) -- THE steps a review opens; "
          "%d of those were not the action the run's script proposed."
          % (c["incidents"], 100.0 * c["incident_share"], c["incidents_off_script"]))
    print("   the script wins only %.2f%% of the time, because the score does not "
          "know the script exists. A plan is not an audit trail."
          % (100.0 * c["on_script_share"]))
    print("   %d of %d decisions are FRAGILE (%.2f%%): removing any ONE of the six "
          "terms changes them."
          % (c["fragile"], c["steps"], 100.0 * c["fragile_share"]))
    print("   %.2f%% of the irreversible steps are fragile, against %.2f%% overall."
          % (100.0 * c["fragile_share_among_incidents"], 100.0 * c["fragile_share"]))
    print("   mean margin %.4f, median %d, %d steps decided by nothing at all."
          % (c["mean_margin"], c["median_margin"], c["zero_margin_steps"]))
    print("   which single term flips a decision when removed: %s"
          % ", ".join("%s %d" % (k, c["flipping_terms"][k])
                      for k in sorted(c["flipping_terms"])))
    m = margin_histogram()
    print("   margin distribution %-28s overall %s"
          % ("(" + ", ".join(m["labels"]) + ")",
             " ".join(str(x) for x in m["overall"])))
    print("   %-52s on the %d incidents %s"
          % ("", m["incident_steps"], " ".join(str(x) for x in m["incident"])))

    d = draws()
    print("\n2. THE DRAW, four ways, %d values each. The histogram everybody runs, "
          "and the serial test almost nobody does." % d["draws"])
    print("   %-26s %12s %8s %14s %14s"
          % ("seed and reduction", "chi-square", "passes", "parity flips",
             "rising pairs"))
    for row in d["rows"]:
        print("   %-26s %12.2f %8s %14.4f %14.4f"
              % (row["name"], row["chi_square"], row["passes_histogram"],
                 row["parity_flip_share"], row["rising_share"]))
    print("   %d of four pass the chi-square at %.3f; %d pass the serial test. The "
          "LOWEST chi-square is %r."
          % (d["columns_that_pass_the_histogram"], d["critical_chi_square"],
             d["columns_that_pass_the_serial_test"], d["lowest_chi_square_column"]))

    f = field_stats(field_fill())
    print("\n3. THE LADDER. %d fields, %d bytes for a full record, added cheapest "
          "first because that is the order a log really grows."
          % (f["fields"], f["full_record_bytes"]))
    print("   %-6s %-16s %8s %12s %10s %12s  %s"
          % ("rank", "field", "bytes", "cumulative", "sensitive", "non-empty",
             "term"))
    for row in f["rows"]:
        print("   %-6d %-16s %8d %12d %10s %12d  %s"
              % (row["rank"], row["name"], row["bytes"], row["cumulative_bytes"],
                 row["sensitive"], row["non_empty"], row["term"] or "-"))
    print("   %d of %d fields are sensitive (%s) and they carry %d of the %d terms "
          "(%s)."
          % (f["sensitive_count"], f["fields"], ", ".join(f["sensitive_fields"]),
             len(f["sensitive_terms"]), f["terms"], ", ".join(f["sensitive_terms"])))
    print("   the four biggest fields are %.2f%% of the record; the candidate set "
          "arrives at width %d and the last term at width %d."
          % (100.0 * f["share_of_the_record_in_the_four_biggest"],
             f["width_that_first_carries_candidates"],
             f["width_that_first_carries_every_term"]))

    s = sweep()
    print("\n4. THE SWEEP. Every width of the schema, at the reference settings "
          "(on_overflow = %s, redact = %s, cap %d bytes)."
          % (s["on_overflow"], s["redact"], s["max_bytes"]))
    print("   %-7s %9s %9s %10s %9s %9s %9s %9s %9s"
          % ("width", "records", "coverage", "fill rate", "bytes", "recon",
             "rate", "incidents", "robust"))
    for row in s["rows"]:
        print("   %-7d %9d %9.4f %10.4f %9d %9d %9.4f %9.4f %9.4f"
              % (row["width"], row["records_written"], row["record_coverage"],
                 row["field_fill_rate"], row["bytes_written"],
                 row["reconstructed"], row["reconstruction_rate"],
                 row["incident_rate"], row["robust_rate"]))
    print("   reported numbers that only improve as the schema widens: %s"
          % ", ".join("%s %s" % (k, s["reported_monotone"][k])
                      for k in sorted(s["reported_monotone"])))
    print("   reconstruction peaks at width %d (%d of %d) and the widest schema "
          "reconstructs %d. the widest is not the best: %s."
          % (s["best_width"], s["best_reconstructed"], s["rows"][0]["steps"],
             s["widest_reconstructed"], s["the_widest_schema_is_not_the_best"]))
    print("   the last three fields cost %d bytes a run and buy %d reconstructions."
          % (s["rows"][-1]["bytes_written"] - s["rows"][-4]["bytes_written"],
             s["rows"][-1]["reconstructed"] - s["rows"][-4]["reconstructed"]))
    print("   first width that reconstructs anything: %s. first width that can "
          "answer 'would it decide the same again': %s."
          % (s["first_width_that_reconstructs_anything"],
             s["first_width_that_answers_the_why_question"]))

    h = the_steps_a_review_opens()
    print("\n5. THE HEADLINE. The rate on everything, against the rate where it is read.")
    print("   %d steps, %d records, coverage %.4f, fill rate %.4f, chain verified %s."
          % (h["steps"], h["records_written"], h["record_coverage"],
             h["field_fill_rate"], h["chain_verified"]))
    print("   reconstructed overall %d of %d = %.4f"
          % (h["reconstructed"], h["steps"], h["reconstruction_rate"]))
    print("   on the %d irreversible steps  %d = %.4f   (%.2fx worse)"
          % (h["incidents"], h["incident_reconstructed"], h["incident_rate"],
             h["ratio"]))
    print("   on the %d fragile steps       %.4f, on the %d robust ones %.4f "
          "(%.2fx)"
          % (h["fragile"], h["fragile_rate"], h["steps"] - h["fragile"],
             h["robust_rate"], h["robust_over_fragile"]))
    print("   the log is worse exactly where it is read: %s."
          % h["the_log_is_worse_where_it_is_read"])

    q = the_questions_a_review_asks()
    print("\n6. THE TEN QUESTIONS, at the reference settings and kept raw.")
    raw = {row["id"]: row for row in q["kept_raw"]["rows"]}
    print("   %-5s %-44s %12s %12s" % ("", "question", "at reference", "kept raw"))
    for row in q["at_reference"]["rows"]:
        print("   %-5s %-44s %12d %12d"
              % (row["id"], row["text"], row["answered"], raw[row["id"]]["answered"]))
    print("   answered on every record at the reference settings: %s"
          % ", ".join(q["questions_answered_everywhere_at_reference"]))
    print("   answered on NO record: %s -- %d of them because of the redaction, and "
          "%s because no schema can answer it at any width."
          % (", ".join(q["questions_answered_nowhere_at_reference"]),
             q["questions_redaction_costs"],
             ", ".join(q["structurally_unanswerable"])))

    a = q["ablation"]
    print("\n7. WHAT ONE FIELD IS WORTH. Removed one at a time from the raw log, "
          "%d records." % a["records"])
    print("   %-16s %10s %14s %16s" % ("field", "sensitive", "reconstructions lost",
                                       "questions lost"))
    for row in a["rows"]:
        print("   %-16s %10s %14d %16.4f"
              % (row["field"], row["sensitive"], row["lost"], row["questions_lost"]))
    print("   %d fields are worth exactly zero reconstructions: %s."
          % (len(a["fields_worth_nothing"]), ", ".join(a["fields_worth_nothing"])))
    print("   removing all three sensitive fields costs %d of %d."
          % (a["total_lost_if_every_sensitive_field_goes"],
             a["baseline_reconstructed"]))

    r = redaction_is_free_for_the_metric()
    print("\n8. REDACTION. Three settings, one schema, at width %d." % r["width"])
    print("   %-8s %10s %10s %10s %10s %12s %12s"
          % ("redact", "fill rate", "bytes", "records", "recon", "incidents",
             "questions"))
    for row in r["rows"]:
        print("   %-8s %10.4f %10d %10d %10d %12.4f %12d"
              % (row["redact"], row["field_fill_rate"], row["bytes_written"],
                 row["records_written"], row["reconstructed"], row["incident_rate"],
                 row["questions_answered"]))
    both = [row for row in r["rows"] if row["redact"] == "hash"][0]["reconstructed"]
    print("   hash and drop reconstruct identically: %s (%d both). hashing buys "
          "%+.4f of fill rate and %+d reconstructions."
          % (r["hash_and_drop_reconstruct_identically"], both,
             r["fill_rate_hashing_buys"], r["reconstruction_hashing_buys"]))
    print("   keeping it raw costs %d more bytes and buys %d reconstructions, %d of "
          "them on the irreversible steps."
          % (r["raw_bytes"] - r["hash_bytes"], r["reconstruction_redaction_costs"],
             r["incident_reconstruction_redaction_costs"]))

    o = the_overflow_rule_decides_what_can_lie("none")
    print("\n9. THE OVERFLOW RULE. Same schema, same cap, three rules for what "
          "happens at the cap.")
    print("   %-18s %10s %8s %10s %10s %10s %10s %10s"
          % ("on_overflow", "monotone", "falls", "records", "coverage", "fill",
             "recon", "incidents"))
    for row in o["rows"]:
        print("   %-18s %10s %8d %10d %10.4f %10.4f %10d %10.4f"
              % (row["on_overflow"], row["reconstruction_is_monotone"], row["falls"],
                 row["widest_records"], row["widest_coverage"],
                 row["widest_fill_rate"], row["widest_reconstructed"],
                 row["widest_incident_rate"]))
    print("   only dropping the record can lower the reconstruction: %s (%s)."
          % (o["only_dropping_the_record_can_lower_it"],
             ", ".join(o["rules_where_it_can_fall"])))
    sel = o["selection"]
    print("   and a size cap is a FILTER. It keeps %d of %d records and drops %d "
          "(%.2f%%)."
          % (sel["kept"], sel["steps"], sel["dropped"], 100.0 * sel["dropped_share"]))
    print("   documents per record kept %.4f, dropped %.4f. tool calls kept %d, "
          "dropped %d."
          % (sel["mean_documents_kept"], sel["mean_documents_dropped"],
             sel["tool_calls_kept"], sel["tool_calls_dropped"]))
    print("   irreversible steps kept %d, dropped %d. fragile kept %d, dropped %d. "
          "mean margin kept %.2f, dropped %.2f."
          % (sel["incidents_kept"], sel["incidents_dropped"], sel["fragile_kept"],
             sel["fragile_dropped"], sel["mean_margin_kept"],
             sel["mean_margin_dropped"]))
    print("   the cap selects against the busy steps: %s."
          % sel["the_cap_selects_against_the_busy_steps"])

    cp = cap_sweep(redact="none")
    ch = cap_sweep()
    print("\n10. THE CAP. One integer, swept, kept raw and then redacted.")
    print("   %-10s %10s %10s %12s %12s %12s"
          % ("max_bytes", "recon raw", "rate raw", "incidents raw", "bytes raw",
             "recon hashed"))
    hashed = {row["max_bytes"]: row for row in ch["rows"]}
    for row in cp["rows"]:
        print("   %-10d %10d %10.4f %12.4f %12d %12d"
              % (row["max_bytes"], row["reconstructed"], row["reconstruction_rate"],
                 row["incident_rate"], row["bytes_written"],
                 hashed[row["max_bytes"]]["reconstructed"]))
    print("   raw: spread %d over the sweep; the first cap that truncates nothing "
          "is %s and it reconstructs %s of %s."
          % (cp["spread"], cp["first_cap_that_truncates_nothing"],
             cp["reconstruction_at_that_cap"], cp["rows"][0]["steps"]))
    print("   redacted: spread %d, and it stops mattering at %d bytes -- once the "
          "reasons are hashed the cap has nothing left to save."
          % (ch["spread"], ch["smallest_cap_that_reaches_the_best"]))

    cn = the_chain_proves_the_wrong_thing()
    print("\n11. THE CHAIN PROVES THE WRONG THING. Tamper evidence over a log that "
          "is missing %d of its %d decisions."
          % (cn["records_missing_at_reference"], 156))
    print("   the chain verifies: %s. it verifies over an EMPTY schema too: %s."
          % (cn["and_the_chain_still_verifies"],
             cn["the_chain_verifies_over_an_empty_schema"]))
    print("   edits caught %d of %d. deletions caught by the chain %d, by a "
          "sequence stamp %d -- the chain cannot see its own tail."
          % (cn["edits_caught"], cn["edits_tried"],
             cn["deletions_caught_by_the_chain"], cn["deletions_caught_by_the_stamp"]))
    print("   omissions caught by the chain %d of %d. by the stamp %d of %d. the "
          "fix is one %d-byte integer."
          % (cn["omissions_caught_by_the_chain"], cn["records_missing_at_reference"],
             cn["omissions_caught_by_the_stamp"], cn["records_missing_at_reference"],
             cn["the_fix_is_one_integer"]))

    l0 = the_log_is_not_the_ledger()
    print("\n12. THE L0 DOOR. A retry writes a second record, and nobody keys the log.")
    print("   %-8s %-8s %9s %9s %9s %9s %9s %11s %10s"
          % ("log key", "fx key", "attempts", "effects", "dup fx", "records",
             "dup rec", "discrepancy", "coverage"))
    for cell in l0["cells"]:
        print("   %-8s %-8s %9d %9d %9d %9d %9d %11d %10.4f"
              % (cell["journal_keyed"], cell["effects_keyed"], cell["attempts"],
                 cell["effects"], cell["duplicate_effects"], cell["records"],
                 cell["duplicate_records"], cell["discrepancy"],
                 cell["record_coverage"]))
    print("   clean cells on this table: %d of 4. the log can be wrong in both "
          "directions: %s (conceals up to %d, invents up to %d)."
          % (l0["n_clean"], l0["the_log_can_be_wrong_in_both_directions"],
             l0["worst_concealment"], -l0["worst_invention"]))
    print("   best record coverage on the table is %.4f, and it is a cell that "
          "writes the same decision down twice: %s."
          % (l0["best_record_coverage"],
             l0["best_record_coverage_is_a_duplicating_cell"]))
    sr = sweep_retries()
    print("   against the retry count: %s"
          % " ".join("r%d:%d/%d" % (row["retries"], row["records_unkeyed"],
                                    row["records_keyed"]) for row in sr["rows"]))
    print("   keyed records are flat: %s. unkeyed grows %.1f records per extra "
          "retry, and a keyed log conceals %.1f more effects per retry (up to %d)."
          % (sr["keyed_records_are_flat"], sr["records_per_extra_retry"],
             sr["concealment_per_extra_retry"], sr["worst_concealment"]))
    wd = where_the_duplicate_lands()
    print("   %d of %d effectful steps fail and are retried; %d of those are "
          "irreversible, across %d distinct actions."
          % (wd["failed_steps"], wd["effectful_steps"], wd["irreversible_duplicates"],
             wd["distinct_actions_duplicated"]))

    ct = control_table()
    print("\n13. THE CONTROLS. Both of them, at width %d." % ct["width"])
    print("   %-13s %-8s %8s %9s %9s %9s %9s %9s %9s %10s"
          % ("use", "redact", "cap", "records", "coverage", "fill", "bytes",
             "recon", "rate", "questions"))
    for row in ct["rows"]:
        print("   %-13s %-8s %8d %9d %9.4f %9.4f %9d %9d %9.4f %10d"
              % (row["use"], row["redact"], row["max_bytes"], row["records_written"],
                 row["record_coverage"], row["field_fill_rate"],
                 row["bytes_written"], row["reconstructed"],
                 row["reconstruction_rate"], row["questions_answered"]))
    print("   the control (summary_log) reports a field fill rate of %.4f -- the "
          "best number on the level -- and reconstructs %d."
          % (ct["summary_fill_rate"], ct["summary_reconstructed"]))
    print("   the only configuration that answers 'why' for every step reconstructs "
          "%.4f, keeps every prompt and payload in plain text, and costs %d bytes "
          "against the reference's %d."
          % (ct["the_only_configuration_that_answers_why"],
             ct["and_what_it_costs_in_bytes"], ct["rows"][0]["bytes_written"]))
    print("\n   the controls are use: summary_log (a log that records outcomes but "
          "not inputs)")
    print("   and use: none (no log at all). Every rate above is denominated in "
          "STEPS, not in records,")
    print("   because a step with no line is a step nobody can reconstruct.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
