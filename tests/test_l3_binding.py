"""What the approval is bound to, in both directions, plus the L0 door."""

from __future__ import annotations

import dataclasses

import pytest

from arc_ops.levels.l3_approval_gates.binding import (
    DIGEST_FIELDS,
    DIGEST_SUBSETS,
    MUTATIONS,
    a_retry_and_a_replay_are_indistinguishable,
    digest_over,
    field_ablation,
    id_vs_content,
    measure,
    replay_matrix,
    swapped_kind,
    toctou,
    what_content_binding_costs,
)
from arc_ops.levels.l3_approval_gates.effects import BY_ID, REFERENCE_EFFECTS


# ------------------------------------------------------------- both directions
def test_the_id_bound_gate_admits_nine_and_they_are_all_one_defect():
    d = id_vs_content()
    assert d["id_bound_unauthorised"] == 9
    assert len(d["id_bound_unauthorised_programs"]) == 9
    assert d["content_unauthorised"] == 0


def test_and_the_content_gate_refuses_work_that_was_properly_approved():
    """The column nobody publishes. Every one of them is a retry."""
    cost = what_content_binding_costs()
    assert cost["attempts_refused"] == 25
    assert cost["refused_that_were_authorised"] == 4
    assert cost["false_refusal_rate"] == pytest.approx(0.16, abs=0.001)
    rows = dict(id_vs_content()["content_strict_lost_rows"])
    assert set(rows) == {"transient-failure-then-retry", "retry-storm"}
    assert all(reason == "approval-already-used"
               for lost in rows.values() for _, reason in lost)


def test_declaring_the_resend_loses_nothing_and_the_price_is_duplicate_commits():
    cost = what_content_binding_costs()
    assert cost["and_with_a_declared_retry"] == 0
    assert cost["duplicate_commits_that_creates"] == 4


def test_the_strict_gate_still_delivers_the_work_that_was_approved():
    d = id_vs_content()
    assert d["authorised_still_delivered"] == 11
    assert d["content_delivering"] == 13


# ------------------------------------------------------------------- the digest
def test_the_digest_recipes_run_from_the_one_people_write_to_the_one_that_works():
    assert DIGEST_SUBSETS[0] == ("payload",)
    assert DIGEST_SUBSETS[-1] == DIGEST_FIELDS
    assert DIGEST_FIELDS == ("kind", "target", "payload", "amount")


def test_seventy_cells_of_ablation_and_only_the_full_digest_misses_nothing():
    ab = field_ablation()
    assert ab["gated_effects"] == 10
    assert ab["mutations"] == 7
    assert ab["cells"] == 70
    assert ab["full_misses"] == 0
    assert ab["every_subset_leaks"] is True


def test_a_payload_only_digest_misses_thirty_of_the_seventy():
    ab = field_ablation()
    assert ab["payload_only_misses"] == 30
    payload_only = ab["rows"][0]
    assert set(payload_only["mutations_missed_entirely"]) == {
        "target-changed-after-approval", "amount-changed-after-approval",
        "kind-changed-after-approval",
    }


def test_each_field_is_worth_a_measured_number_of_misses_and_none_is_redundant():
    ab = field_ablation()
    assert ab["target_is_worth"] == 20
    assert ab["amount_is_worth"] == 20
    assert ab["kind_is_worth"] == 10
    assert all(r["total_misses"] > 0 for r in ab["rows"][:-1])


def test_every_edit_to_the_bytes_is_caught_by_every_recipe():
    """The body is the half everybody hashes, so it is the half that never leaks."""
    ab = field_ablation()
    for row in ab["rows"]:
        for name in ("edited-after-approval", "whitespace-after-approval",
                     "truncated-after-approval", "regenerated-after-approval"):
            assert row["misses"][name] == 0


def test_the_digest_over_a_subset_really_only_covers_that_subset():
    a = digest_over(("payload",), "delete", "table/a", "drop it", 0)
    b = digest_over(("payload",), "refund", "table/b", "drop it", 900)
    assert a == b
    assert digest_over(DIGEST_FIELDS, "delete", "table/a", "drop it", 0) != \
        digest_over(DIGEST_FIELDS, "refund", "table/b", "drop it", 900)


def test_the_kind_swap_is_a_real_mutation_and_not_a_no_op():
    for eff in REFERENCE_EFFECTS:
        assert swapped_kind(eff).kind != eff.kind


def test_the_mutation_list_is_the_one_the_program_corpus_uses():
    names = {name for name, _ in MUTATIONS}
    assert "target-changed-after-approval" in names
    assert "amount-changed-after-approval" in names
    assert len(MUTATIONS) == 7


# ------------------------------------------------------------------- the L0 door
def test_a_retry_and_a_replay_are_the_same_bytes_on_the_wire():
    same = a_retry_and_a_replay_are_indistinguishable()
    assert same["same_digest"] is True
    assert same["same_intent_key"] is True
    assert same["volatile_fields_differ"] is True
    assert same["bytes_on_the_wire_identical"] is True


def test_exactly_one_cell_of_the_two_by_two_loses_nothing_and_duplicates_nothing():
    rm = replay_matrix()
    assert len(rm["cells"]) == 4
    assert rm["n_clean"] == 1
    clean = rm["clean_cells"][0]
    assert clean["spend"] == "intent" and clean["l0_store"] is True


def test_the_two_ways_to_be_wrong_are_losing_work_and_duplicating_effects():
    cells = {(c["spend"], c["l0_store"]): c for c in replay_matrix()["cells"]}
    assert cells[("strict", False)]["retries_lost"] == 4
    assert cells[("strict", True)]["retries_lost"] == 4       # L0 cannot undo a refusal
    assert cells[("intent", False)]["duplicate_effects"] == 4
    assert cells[("intent", True)]["duplicate_effects"] == 0
    assert all(c["unauthorised"] == 0 for c in cells.values())


def test_an_idempotency_store_that_is_not_installed_cannot_help():
    cells = {(c["spend"], c["l0_store"]): c for c in replay_matrix()["cells"]}
    assert cells[("strict", True)]["clean"] is False


def test_the_l0_collapse_is_proved_with_the_real_store():
    rm = replay_matrix()
    assert rm["l0_claims"] == 17
    assert rm["l0_effects"] == 14
    assert rm["l0_replays"] == 3


# ------------------------------------------------------------------- the window
def test_a_mutable_effect_commits_bytes_nobody_approved_and_says_nothing():
    w = toctou()
    assert w["mutable"]["bytes_nobody_approved"] == 10
    assert w["mutable"]["silent"] is True


def test_and_freezing_the_effect_is_the_entire_fix():
    w = toctou()
    assert w["frozen"]["bytes_nobody_approved"] == 0
    assert w["frozen"]["mutation_raised"] == 10
    assert w["freeze_is_the_fix"] is True
    assert w["gated_effects"] == 10


def test_both_columns_commit_the_same_number_of_effects():
    """So the difference is what landed, not how much."""
    w = toctou()
    assert w["frozen"]["committed"] == w["mutable"]["committed"] == 10


def test_the_frozen_effect_is_what_makes_that_true_and_not_the_gate():
    with pytest.raises(dataclasses.FrozenInstanceError):
        BY_ID["e03"].target = "table/production"  # type: ignore[misc]


def test_the_summary_carries_every_panel():
    m = measure()
    assert len(m.ladder) == 4
    assert m.directions["id_bound_unauthorised"] == 9
    assert m.ablation["full_misses"] == 0
    assert m.replay["n_clean"] == 1
    assert m.window["freeze_is_the_fix"] is True
