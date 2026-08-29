"""The advisory lock, and the parse that proves there is no concurrency here."""

from __future__ import annotations

from arc_ops.levels.l7_queues.locks import (
    DEFERRED_IMPORTS,
    FORBIDDEN_CALLS,
    FORBIDDEN_IMPORTS,
    ON_CONFLICT,
    THE_DOOR,
    THE_WRITE,
    ResourceLocks,
    one_lease,
)


def test_a_free_lock_is_granted():
    locks = ResourceLocks()
    assert locks.acquire("ledger:main", 0) is True
    assert locks.acquisitions == 1


def test_a_held_lock_is_refused_and_counted():
    locks = ResourceLocks()
    locks.acquire("ledger:main", 0)
    assert locks.acquire("ledger:main", 1) is False
    assert locks.conflicts == 1
    assert locks.conflicts_by_resource["ledger:main"] == 1


def test_the_holder_may_ask_again():
    locks = ResourceLocks()
    locks.acquire("ledger:main", 0)
    assert locks.acquire("ledger:main", 0) is True


def test_releasing_hands_it_to_the_next_worker():
    locks = ResourceLocks()
    locks.acquire("ledger:main", 0)
    locks.release("ledger:main", 0)
    assert locks.acquire("ledger:main", 1) is True


def test_a_worker_that_never_held_it_cannot_release_it():
    locks = ResourceLocks()
    locks.acquire("ledger:main", 0)
    locks.release("ledger:main", 7)
    assert locks.acquire("ledger:main", 1) is False


def test_a_disabled_lock_grants_everything_and_blocks_nobody():
    locks = ResourceLocks(enabled=False)
    assert locks.acquire("ledger:main", 0) is True
    assert locks.acquire("ledger:main", 1) is True
    assert locks.conflicts == 0


def test_different_resources_do_not_contend():
    locks = ResourceLocks()
    assert locks.acquire("ledger:main", 0) is True
    assert locks.acquire("inbox:acme", 1) is True


def test_the_lock_report_names_the_hottest_contended_resource():
    locks = ResourceLocks()
    locks.acquire("ledger:main", 0)
    locks.acquire("ledger:main", 1)
    locks.acquire("ledger:main", 2)
    assert locks.report()["hottest_contended"] == "ledger:main"
    assert locks.report()["conflicts"] == 2


def test_the_report_is_empty_and_honest_before_anything_happens():
    assert ResourceLocks().report()["hottest_contended"] is None


def test_the_two_conflict_rules_are_the_only_two():
    assert ON_CONFLICT == ("block", "skip")


# ------------------------------------------------------------------ the parse
def test_the_package_parses_clean():
    assert one_lease()["clean"] is True


def test_there_is_no_concurrency_in_a_level_about_concurrency():
    door = one_lease()
    assert door["there_is_no_concurrency_here"] is True
    assert door["forbidden_imports"] == []
    assert door["forbidden_calls"] == []


def test_the_forbidden_list_names_the_things_that_would_make_it_unreproducible():
    for name in ("threading", "asyncio", "random", "time", "queue", "socket"):
        assert name in FORBIDDEN_IMPORTS
    for name in ("open", "eval", "time.time", "threading.Lock"):
        assert name in FORBIDDEN_CALLS


def test_ast_io_and_os_are_imported_only_inside_the_parse():
    door = one_lease()
    assert door["module_level_deferred_imports"] == []
    assert DEFERRED_IMPORTS == frozenset({"ast", "io", "os"})


def test_exactly_one_call_site_takes_a_message_off_the_queue():
    door = one_lease()
    assert len(door["door_call_sites"]) == 1
    assert door["door_functions"] == ["run"]
    assert door["one_door"] is True
    assert THE_DOOR == "take"


def test_exactly_one_call_site_changes_the_world():
    door = one_lease()
    assert len(door["write_call_sites"]) == 1
    assert door["write_functions"] == ["run"]
    assert door["one_write"] is True
    assert THE_WRITE == "write"


def test_nothing_subclasses_the_broker_or_redefines_take():
    door = one_lease()
    assert door["broker_subclasses"] == []
    assert door["take_overrides"] == []


def test_nothing_iterates_a_set_or_dict_without_sorting_it():
    assert one_lease()["unsorted_iterations"] == []


def test_the_parse_covers_every_module_in_the_package():
    door = one_lease()
    assert door["modules"] == len(door["module_names"])
    for name in ("broker.py", "execute.py", "interleave.py", "locks.py",
                 "work.py", "latency.py", "dedupe.py", "complete.py", "demo.py",
                 "draw.py", "__init__.py"):
        assert name in door["module_names"]


def test_the_parse_reads_a_directory_it_is_given():
    """So the claim is about files on disk and not about imported objects."""
    import os

    here = os.path.dirname(os.path.abspath(
        __import__("arc_ops.levels.l7_queues.locks", fromlist=["x"]).__file__))
    assert one_lease(here)["package"] == "l7_queues"


def test_the_package_uses_sorted_rather_a_lot():
    assert one_lease()["sorted_calls"] > 20
