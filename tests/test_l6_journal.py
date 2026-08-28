"""The hash chain, and the three failure modes it sees one and a half of."""

from __future__ import annotations

import pytest

from arc_ops.levels.l6_audit_trails.journal import (
    GENESIS,
    Journal,
    canonical,
    chain_stats,
    deleted,
    edited,
    link,
)


def _filled(count: int = 12) -> Journal:
    journal = Journal()
    for i in range(count):
        journal.considered = i + 1
        journal.write(i, {"run_id": "r%02d" % (i % 4), "step": i, "action": "write_note"}, 60)
    return journal


def test_the_canonical_form_is_key_sorted_and_type_stable():
    assert canonical({"b": 1, "a": 2}) == "a=2|b=1"
    assert canonical({"a": ("x", "y")}) == "a=x,y"
    assert canonical({"a": None}) == "a="
    assert canonical({"a": True, "b": False}) == "a=true|b=false"
    assert canonical({}) == ""


def test_two_records_that_differ_only_in_key_order_are_the_same_record():
    assert canonical({"a": 1, "b": 2}) == canonical({"b": 2, "a": 1})


def test_the_link_is_sixteen_hex_characters_and_depends_on_both_halves():
    a = link(GENESIS, "x=1")
    assert len(a) == 16 and all(c in "0123456789abcdef" for c in a)
    assert a != link(GENESIS, "x=2")
    assert a != link("f" * 16, "x=1")


def test_an_empty_journal_chains_from_the_written_down_genesis():
    journal = Journal()
    assert len(journal) == 0
    assert journal.verify_chain()["ok"] is True
    assert journal.stats()["head"] == GENESIS


def test_every_entry_points_at_the_one_before_it():
    journal = _filled()
    previous = GENESIS
    for entry in journal.entries:
        assert entry.prev == previous
        assert entry.digest == link(entry.prev, entry.body)
        previous = entry.digest
    assert journal.verify_chain()["ok"] is True
    assert journal.bytes_written == 12 * 60


def test_editing_any_entry_breaks_the_chain_at_that_entry():
    journal = _filled()
    for index in range(len(journal)):
        result = journal.verify_chain(edited(journal.entries, index))
        assert result["ok"] is False
        assert result["first_bad"] == index


def test_deleting_from_the_middle_is_caught_and_deleting_the_tail_is_not():
    journal = _filled()
    total = len(journal)
    for index in range(total - 1):
        assert journal.verify_chain(deleted(journal.entries, index))["ok"] is False
    assert journal.verify_chain(deleted(journal.entries, total - 1))["ok"] is True


def test_the_stamp_catches_the_tail_the_chain_cannot_see():
    journal = _filled()
    total = len(journal)
    truncated = deleted(journal.entries, total - 1)
    assert journal.verify_chain(truncated)["ok"] is True
    assert journal.missing_stamps(total, truncated) == (total - 1,)


def test_a_record_that_was_never_written_leaves_no_gap_in_the_chain():
    """The whole point. There is no hole in a chain of the things that exist."""
    journal = Journal()
    journal.considered = 10
    for i in (0, 1, 2, 7, 8, 9):
        journal.write(i, {"step": i}, 40)
    assert journal.verify_chain()["ok"] is True
    assert journal.missing_stamps() == (3, 4, 5, 6)


def test_the_stats_price_both_checks_against_all_three_failure_modes():
    journal = _filled()
    stats = chain_stats(journal, omissions=0)
    assert stats["entries"] == 12
    assert stats["chain_verifies"] is True
    assert stats["edits_caught_by_the_chain"] == stats["edits_tried"] == 12
    assert stats["edit_detection_rate"] == 1.0
    assert stats["deletions_caught_by_the_chain"] == 11
    assert stats["deletions_caught_by_the_stamp"] == 12
    assert stats["stamp_deletion_detection_rate"] == 1.0
    assert stats["tail_deletion_caught_by_the_chain"] is False
    assert stats["the_chain_cannot_see_its_own_tail"] is True
    assert stats["the_chain_catches_every_edit"] is True
    assert stats["the_chain_catches_no_omission"] is True
    assert stats["omissions_caught_by_the_chain"] == 0
    assert stats["the_stamp_costs_bytes"] == 4


def test_the_chain_verifies_perfectly_over_a_log_that_is_missing_most_of_itself():
    journal = Journal()
    journal.considered = 100
    for i in range(0, 100, 10):
        journal.write(i, {"step": i}, 30)
    assert journal.verify_chain()["ok"] is True
    assert len(journal.missing_stamps()) == 90
    assert chain_stats(journal, 90)["omissions_caught_by_the_stamp"] == 90


def test_a_chain_of_one_cannot_be_broken_in_the_middle_and_says_so():
    journal = Journal()
    journal.considered = 1
    journal.write(0, {"step": 0}, 10)
    with pytest.raises(ValueError):
        chain_stats(journal)


def test_an_entry_reports_the_field_names_it_carries():
    journal = _filled(3)
    entry = journal.entries[0]
    assert entry.names == ("action", "run_id", "step")
    assert entry.as_dict()["fields"] == ["action", "run_id", "step"]
    assert entry.as_dict()["stamp"] == 0
