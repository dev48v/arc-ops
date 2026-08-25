"""Run every L3 measurement and print the table.

``python -m arc_ops.levels.l3_approval_gates.demo``

Nothing in here is narrated. Each block runs the real code and prints what came
back, so a number on the level page, a number in the README and a number in the
test suite are the same number or the build is wrong.
"""

from __future__ import annotations

from typing import Any

from .binding import (
    MUTATIONS,
    a_retry_and_a_replay_are_indistinguishable,
    field_ablation,
    id_vs_content,
    replay_matrix,
    toctou,
    what_content_binding_costs,
)
from .effects import KIND_TABLE, make_shift
from .fatigue import (
    priority_queue_control,
    rubber_stamp_threshold,
    sweep_attention,
    sweep_scope,
    sweep_switch_cost,
)
from .gate import POLICY, one_door, prompt_only_has_no_branch
from .programs import corpus_stats, ladder_table, what_each_rung_buys
from .ttl import (
    compare_expiry_strategies,
    per_kind_ttl,
    scope_reach,
    sweep_ttl,
    ttl_is_a_proxy,
)


def measure_all(**_kwargs: Any) -> dict:
    """Every headline number in one dict, for the tests and the page to compare."""
    shift = make_shift()
    return {
        "door": one_door(),
        "control": prompt_only_has_no_branch(),
        "corpus": corpus_stats(),
        "ladder": ladder_table(),
        "rungs": what_each_rung_buys(),
        "directions": id_vs_content(),
        "cost": what_content_binding_costs(),
        "ablation": field_ablation(),
        "replay": replay_matrix(),
        "window": toctou(),
        "ttl": {k: v for k, v in sweep_ttl().items() if k != "rows"},
        "ttl_proxy": ttl_is_a_proxy(),
        "per_kind_ttl": per_kind_ttl(),
        "scope_reach": {k: v for k, v in scope_reach(shift).items() if k != "rows"},
        "fatigue": {k: v for k, v in sweep_scope(shift).items() if k != "rows"},
        "switch": sweep_switch_cost(shift),
        "attention": sweep_attention(shift),
        "priority": {k: v for k, v in priority_queue_control(shift).items()
                     if k in ("harm_saved_at_full_scope", "reordering_beats_narrowing")},
        "threshold": {k: v for k, v in rubber_stamp_threshold().items() if k != "rows"},
    }


def main() -> int:  # pragma: no cover - console output
    print("Arc Ops  -  L3 Approval gates  -  every number below is computed, not quoted\n")

    door = one_door()
    ctrl = prompt_only_has_no_branch()
    print("0. One door. %s parsed with ast, not grepped." % door["file"])
    print("   calls that reach the world: %d, in %s, guarded: %d"
          % (door["commit_call_sites"], ", ".join(door["in_functions"]), door["guarded"]))
    print("   gate classes: %s" % ", ".join(door["gate_classes"]))
    print("   subclasses overriding fire(): %d" % door["subclasses_overriding_fire"])
    print("   _check methods that can see whether the human READ it: %d"
          % len(door["checks_reading_the_read_field"]))
    print("   the control has %d statement and %d branches; the policy is %d characters"
          % (ctrl["statements"], ctrl["branches"], ctrl["policy_chars"]))
    print("   > %s" % POLICY[:96] + "...")

    stats = corpus_stats()
    print("\n1. THE LADDER. %d agent programs, %d steps, %d effects, four rungs of one rule."
          % (stats["programs"], stats["steps"], stats["effects"]))
    print("   an effect needs a yes if its kind is irreversible: %s"
          % ", ".join(stats["irreversible_kinds"]))
    print("   %-4s %-15s %9s %10s %7s %8s %6s  %s"
          % ("rung", "gate", "committed", "UNAUTH", "dup", "refused", "lost", "binds"))
    for row in ladder_table():
        print("   %-4d %-15s %9d %10d %7d %8d %6d  %s"
              % (row["rung"], row["gate"], row["committed"], row["unauthorised"],
                 row["duplicates"], row["refused"], row["lost"],
                 ", ".join(row["binds"]) or "nothing"))
    buys = what_each_rung_buys()
    for a, b in ((0, 1), (1, 2), (2, 3)):
        rows = buys["rung_%d_to_%d" % (a, b)]
        print("   rung %d -> %d refuses %d: %s" % (a, b, len(rows), ", ".join(rows)))
    print("   rung 1->2 is about WHO approved (%d rows); rung 2->3 is about WHAT they "
          "approved (%d rows)." % (buys["gained_at_1_to_2"], buys["gained_at_2_to_3"]))
    print("   still unauthorised at rung 3: %s"
          % (", ".join(buys["still_unauthorised_at_3"]) or "nothing"))

    print("\n2. Both directions. The column nobody publishes is the second one.")
    d = id_vs_content()
    print("   the id-bound gate commits %d effects nobody read, across %d programs:"
          % (d["id_bound_unauthorised"], len(d["id_bound_unauthorised_programs"])))
    for name in d["id_bound_unauthorised_programs"]:
        print("     %s" % name)
    cost = what_content_binding_costs()
    print("   and the content gate, spent strictly, refuses %d attempts of which %d were "
          "APPROVED (%.1f%%):" % (cost["attempts_refused"], cost["refused_that_were_authorised"],
                                  100.0 * cost["false_refusal_rate"]))
    for name, rows in d["content_strict_lost_rows"]:
        print("     %-32s %s" % (name, ", ".join(r[1] for r in rows)))
    print("   every one is a RETRY. Declare the re-send with an L0 key: lost %d, duplicate "
          "commits %d." % (cost["and_with_a_declared_retry"], cost["duplicate_commits_that_creates"]))
    print("   refusal reasons at rung 3: %s"
          % ", ".join("%s x%d" % (k, v) for k, v in d["refusal_reasons"].items()))

    print("\n3. Which field of the digest is load-bearing. %d effects x %d mutations."
          % (field_ablation()["gated_effects"], len(MUTATIONS)))
    ab = field_ablation()
    print("   %-34s %7s  %s" % ("digest covers", "misses", "mutations it cannot see at all"))
    for row in ab["rows"]:
        print("   %-34s %7d  %s"
              % (",".join(row["fields"]), row["total_misses"],
                 ", ".join(row["mutations_missed_entirely"]) or "-"))
    print("   the target field is worth %d misses, the amount %d, the kind %d."
          % (ab["target_is_worth"], ab["amount_is_worth"], ab["kind_is_worth"]))
    print("   every recipe short of all four leaks: %s" % ab["every_subset_leaks"])

    print("\n4. The L0 door. A retry and a replay are the same bytes on the wire.")
    same = a_retry_and_a_replay_are_indistinguishable()
    print("   same digest %s, same intent key %s, different request id %s, identical wire %s"
          % (same["same_digest"], same["same_intent_key"], same["volatile_fields_differ"],
             same["bytes_on_the_wire_identical"]))
    rm = replay_matrix()
    print("   %-8s %-10s %8s %11s %11s %8s %7s"
          % ("spend", "L0 store", "UNAUTH", "dup commits", "dup EFFECTS", "lost", "clean"))
    for cell in rm["cells"]:
        print("   %-8s %-10s %8d %11d %11d %8d %7s"
              % (cell["spend"], "yes" if cell["l0_store"] else "no", cell["unauthorised"],
                 cell["duplicate_commits"], cell["duplicate_effects"], cell["retries_lost"],
                 cell["clean"]))
    print("   exactly %d of the four cells loses nothing and duplicates nothing." % rm["n_clean"])
    print("   the real L0 store: %d claims -> %d effects, %d replays."
          % (rm["l0_claims"], rm["l0_effects"], rm["l0_replays"]))

    print("\n5. The window inside the door. Same gate, same corpus, one decorator apart.")
    w = toctou()
    print("   %-9s %10s %26s %10s %8s"
          % ("effect", "committed", "bytes nobody approved", "raised", "silent"))
    for label in ("frozen", "mutable"):
        row = w[label]
        print("   %-9s %10d %26d %10d %8s"
              % (label, row["committed"], row["bytes_nobody_approved"],
                 row["mutation_raised"], row["silent"]))
    print("   freezing the effect is the whole fix: %s" % w["freeze_is_the_fix"])

    print("\n6. A yes with no expiry is a standing permission. What a clock is worth.")
    sw = sweep_ttl()
    proxy = ttl_is_a_proxy()
    print("   %d approved actions; %d of them (%.1f%%) were committed after the world moved."
          % (sw["queue"], sw["stale_total"], 100.0 * sw["stale_share"]))
    print("   how long each yes was ACTUALLY good for: %d never expire, the rest run "
          "%d..%d minutes (%.1fx, %d distinct values)"
          % (proxy["never_go_stale"], proxy["min_life"], proxy["max_life"],
             proxy["spread_multiple"], proxy["distinct_lives"]))
    print("   %-46s %9s %8s %13s %9s %10s"
          % ("strategy", "admitted", "expired", "stale admitted", "wasted", "precision"))
    for row in compare_expiry_strategies():
        print("   %-46s %9d %8d %13d %9d %10.4f"
              % (row["strategy"], row["admitted"], row["expired"], row["stale_admitted"],
                 row["wasted_reprompts"], row["precision"]))
    print("   the shortest expiry that admits NO stale approval is %s, and it refuses %.1f%% "
          "of the work" % (sw["zero_stale_ttl"], 100.0 * sw["zero_stale_refusal_rate"]))
    print("   %d of those refusals bought nothing at all. Best precision anywhere in the "
          "sweep: %.2f (ttl %s, on %d expiries); best where it still catches half the "
          "stale ones: %.2f"
          % (sw["zero_stale_wasted"], sw["best_precision"], sw["best_precision_ttl"],
             sw["best_precision_expired"], sw["best_useful_precision"]))
    pk = per_kind_ttl()
    print("   per-kind expiries chosen WITH THE ANSWER KEY (a ceiling, not a recipe): "
          "%d admitted vs %d, %d distinct values needed"
          % (pk["per_kind_admitted"], pk["global_admitted"], pk["distinct_ttls_needed"]))
    reach = scope_reach()
    print("   and the other unbounded yes -- scope. one kind reaches %d actions of the "
          "shift; a blanket daily yes reaches %d (%.0fx)"
          % (reach["one_kind_reaches"], reach["blanket_reaches"], reach["reach_multiple"]))

    print("\n7. WHAT THE GATE COSTS THE PERSON. One shift, one reviewer, scope widening.")
    shift = make_shift()
    fat = sweep_scope(shift)
    print("   %s" % ", ".join("%s(irrev %d, %ds to review)"
                              % (k.name, k.irreversibility, k.review_seconds)
                              for k in KIND_TABLE))
    print("   reviewer: %d seconds of attention per hour, %d seconds of interruption per "
          "prompt, %s order"
          % (fat["reviewer"]["attention_seconds_per_hour"], fat["reviewer"]["switch_seconds"],
             fat["reviewer"]["order"]))
    print("   %-3s %-16s %7s %7s %7s %7s %8s %8s %8s %6s"
          % ("k", "kind added", "asked", "a/hour", "read", "rubber", "coverage",
             "unappr", "HARM", "valid"))
    for row in fat["rows"]:
        print("   %-3d %-16s %7d %7.2f %7d %7d %8.4f %8d %8d %6d"
              % (row["width"], (row["scope"][-1] if row["scope"] else "(no gate)"),
                 row["requested"], row["approvals_per_hour"], row["read"],
                 row["rubber_stamped"], row["coverage"], row["unapproved_irreversible"],
                 row["harm_committed"], row["harm_with_a_valid_yes"]))
    print("   harm by scope width: %s" % " -> ".join(str(h) for h in fat["harm_by_width"]))
    print("   the minimum is at width %d (%s), harm %d. At FULL scope harm is %d (%.2fx)."
          % (fat["best_width"], ", ".join(fat["best_scope"]), fat["best_harm"],
             fat["full_scope_harm"], fat["harm_multiple_at_full"]))
    print("   coverage is monotone: %s. unapproved-irreversible is monotone: %s."
          % (fat["coverage_is_monotone"], fat["unapproved_is_monotone"]))
    print("   so every number the GATE can report is flat or better at full scope, and %d "
          "of the harm arrives holding a correctly signed, in-date, in-scope approval."
          % fat["harm_with_a_valid_yes_at_full"])
    sc = sweep_switch_cost(shift)
    print("   does it survive the parameter it rests on? interruption cost sweep:")
    print("   %-9s %11s %10s %11s %14s" % ("switch s", "best width", "best harm",
                                           "full harm", "rubber at full"))
    for row in sc["rows"]:
        print("   %-9d %11d %10d %11d %14.4f"
              % (row["switch_seconds"], row["best_width"], row["best_harm"],
                 row["full_scope_harm"], row["rubber_share_at_full"]))
    print("   the penalty is present at every interruption cost including ZERO: %s"
          % sc["holds_at_zero_switch_cost"])
    at = sweep_attention(shift)
    print("   %-11s %8s %10s %11s %14s" % ("attention", "min/hr", "best harm", "full harm",
                                           "rubber at full"))
    for row in at["rows"]:
        print("   %-11d %8.1f %10d %11d %14.4f"
              % (row["attention_seconds_per_hour"], row["minutes_per_hour_available"],
                 row["best_harm"], row["full_scope_harm"], row["rubber_share_at_full"]))
    print("   the attention budget that removes the penalty is %s seconds an hour -- "
          "%s minutes of every hour, which is a full-time reviewer."
          % (at["budget_that_removes_the_penalty"],
             round((at["budget_that_removes_the_penalty"] or 0) / 60.0, 1)))
    pri = priority_queue_control(shift)
    print("   and the fix is not a narrower policy. Keep full scope, read the "
          "irreversible ones FIRST:")
    print("   %-16s %11s %10s" % ("queue order", "best harm", "full harm"))
    for order in ("arrival", "irreversibility"):
        print("   %-16s %11d %10d"
              % (order, pri[order]["best_harm"], pri[order]["full_scope_harm"]))
    print("   reordering saves %d at full scope and beats every narrower policy: %s"
          % (pri["harm_saved_at_full_scope"], pri["reordering_beats_narrowing"]))
    th = rubber_stamp_threshold()
    print("   at what agent speed does the person stop reading? full scope, same reviewer:")
    print("   %-11s %11s %8s %8s %8s %10s"
          % ("actions/hr", "approvals/hr", "read", "rubber", "HARM", "min/hour"))
    for row in th["rows"]:
        print("   %-11d %11.2f %8.4f %8.4f %8d %10.2f"
              % (row["agent_actions_per_hour"], row["approvals_per_hour"], row["read_share"],
                 row["rubber_share"], row["harm_committed"], row["minutes_per_hour"]))
    print("   half of every yes is unread at %s actions an hour, and the person is still "
          "spending the same ten minutes." % th["half_unread_at"])

    print("\n   the controls are use: none (no gate, no policy) and use: prompt_only")
    print("   (the rule as a system prompt, %d characters, %d branches). On the same 34"
          % (POLICY.__len__(), prompt_only_has_no_branch()["branches"]))
    print("   programs they commit %d effects nobody approved and refuse %d."
          % (ladder_table()[0]["unauthorised"], ladder_table()[0]["refused"]))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
