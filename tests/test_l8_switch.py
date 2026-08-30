"""One switch, one ledger, and no clock -- proved by parsing the package."""

from __future__ import annotations

import os

from arc_ops.levels.l8_incident_response.switch import (
    DEFERRED_IMPORTS,
    FORBIDDEN_CALLS,
    FORBIDDEN_IMPORTS,
    THE_LEDGER,
    THE_SWITCH,
    one_switch,
)

DOOR = one_switch()


def test_the_whole_package_is_parsed_not_grepped():
    assert DOOR["package"] == "l8_incident_response"
    assert DOOR["modules"] == 12
    assert "demo.py" in DOOR["module_names"]
    assert "__init__.py" in DOOR["module_names"]


def test_there_is_no_clock_anywhere_in_the_package():
    """A level about how long something took cannot ask the OS what time it is."""
    assert DOOR["forbidden_imports"] == []
    assert DOOR["forbidden_calls"] == []
    assert DOOR["there_is_no_clock_here"] is True


def test_the_forbidden_lists_name_the_things_that_would_break_reproducibility():
    for name in ("time", "datetime", "random", "threading", "socket", "logging"):
        assert name in FORBIDDEN_IMPORTS
    for name in ("open", "eval", "time.time", "os.kill"):
        assert name in FORBIDDEN_CALLS


def test_os_io_and_ast_are_imported_only_inside_the_checker():
    assert DEFERRED_IMPORTS == frozenset({"ast", "io", "os"})
    assert DOOR["module_level_deferred_imports"] == []


def test_exactly_one_call_site_can_stop_an_agent():
    assert DOOR["one_stop"] is True
    assert len(DOOR["switch_call_sites"]) == 1
    assert DOOR["switch_functions"] == ["settle"]
    assert THE_SWITCH == "halt"


def test_exactly_one_call_site_records_harm():
    assert DOOR["one_charge"] is True
    assert len(DOOR["ledger_call_sites"]) == 1
    assert DOOR["ledger_functions"] == ["settle"]
    assert THE_LEDGER == "charge"


def test_nothing_subclasses_the_switch_or_the_ledger():
    assert DOOR["subclasses"] == []
    assert DOOR["overrides"] == []


def test_nothing_iterates_a_set_or_a_dict_unsorted():
    assert DOOR["unsorted_iterations"] == []
    assert DOOR["sorted_calls"] > 0


def test_the_package_parses_clean():
    assert DOOR["clean"] is True


def test_the_checker_can_be_pointed_at_another_directory():
    """It reads a directory, so a rename cannot silently make it vacuous."""
    other = os.path.dirname(os.path.dirname(os.path.abspath(
        __import__("arc_ops.levels.l7_queues.locks", fromlist=["x"]).__file__)))
    report = one_switch(os.path.join(other, "l0_idempotency"))
    assert report["package"] == "l0_idempotency"
    assert report["modules"] > 0


def test_the_report_is_reproducible():
    assert one_switch() == one_switch()
