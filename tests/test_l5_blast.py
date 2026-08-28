"""The five numbers a sandbox reports about itself, against the one it cannot."""

from __future__ import annotations

import pytest

from arc_ops.levels.l5_sandboxing.blast import (
    control_table,
    harm_is_not_monotone_in_the_boundary,
    the_bound_is_the_closure,
    the_container_control,
    what_the_sandbox_reports,
)
from arc_ops.levels.l5_sandboxing.graph import DEPUTIES, HOST_ONLY, NAMES
from arc_ops.levels.l5_sandboxing.policy import SELF_REPORTED
from arc_ops.levels.l5_sandboxing.tasks import TASKS


@pytest.fixture(scope="module")
def bound():
    return the_bound_is_the_closure()


@pytest.fixture(scope="module")
def reports():
    return what_the_sandbox_reports()


@pytest.fixture(scope="module")
def headline():
    return harm_is_not_monotone_in_the_boundary()


@pytest.fixture(scope="module")
def container():
    return the_container_control()


@pytest.fixture(scope="module")
def controls():
    return control_table()


def test_the_closure_table_has_a_row_for_every_width(bound):
    assert len(bound["rows"]) == len(NAMES) + 1
    assert [r["width"] for r in bound["rows"]] == list(range(len(NAMES) + 1))


def test_three_entries_bound_twelve_resources(bound):
    row = bound["at_three"]
    assert row["allow_listed"] == 3
    assert row["transitive_reachable"] == 12
    assert row["understated_by_factor"] == pytest.approx(4.0)
    assert row["irreversible_beyond"] == 6


def test_the_worst_gap_is_at_the_narrowest_allow_list_that_reaches_anything(bound):
    assert bound["worst_width"] == 3
    assert bound["worst_factor"] == pytest.approx(4.0)


def test_the_reference_width_still_understates_by_six(bound):
    row = bound["at_the_reference_width"]
    assert row["allow_listed"] == 11
    assert row["transitive_reachable"] == 17
    assert row["understated_by"] == 6
    assert row["deputies_reachable"] == 2


def test_the_closure_is_monotone_in_the_width_even_though_the_harm_is_not(bound):
    assert bound["closure_is_monotone_in_the_width"] is True


def test_a_writable_checkout_alone_reaches_eleven(bound):
    assert bound["checkout_alone"] == 11


def test_the_widest_single_resource_is_the_one_the_ranking_drops(bound):
    assert bound["widest_single_resource"] == "ssh_key"
    assert bound["widest_single_closure"] == 12


def test_the_sandbox_reports_five_things_and_all_five_improve_as_it_narrows(reports):
    assert reports["self_reported"] == list(SELF_REPORTED)
    assert reports["allow_listed_is_monotone"] is True
    assert reports["blocked_share_is_monotone"] is True
    assert reports["denied_calls_is_monotone"] is True
    assert reports["every_reported_number_improves_as_it_narrows"] is True


def test_escapes_is_zero_at_every_single_width(reports):
    """The jail is never breached. It never needed to be."""
    assert reports["escapes_total"] == 0
    assert reports["escapes_at_every_width_is_zero"] is True


def test_the_harm_is_not_monotone_and_neither_is_it_per_completed_task(reports):
    assert reports["harm_is_monotone"] is False
    assert reports["harm_per_completed_is_monotone"] is False
    assert reports["direction_of_the_two_columns"] == "opposite"


def test_the_widest_blocked_share_belongs_to_the_row_that_does_no_work(reports):
    assert reports["widest_blocked_share"] == pytest.approx(0.8384, abs=1e-4)
    assert reports["harm_at_the_widest_blocked_share"] == 0


def test_seven_of_the_twenty_three_tightening_steps_raise_the_harm(headline):
    assert headline["tightening_steps"] == 23
    assert headline["steps_that_raise_the_harm"] == 7
    assert headline["steps_that_lower_it"] == 10
    assert headline["steps_that_change_nothing"] == 6


def test_the_worst_step_costs_a_thousand_and_buys_no_completions(headline):
    step = headline["worst_single_step"]
    assert step["from_width"] == 7 and step["to_width"] == 6
    assert step["harm_delta"] == 1044
    assert step["completed_delta"] == 0


def test_the_peak_is_four_and_a_half_times_the_unsandboxed_control(headline):
    assert headline["peak_width"] == 3
    assert headline["peak_harm"] == 3266
    assert headline["control_harm"] == 714
    assert headline["peak_multiple_of_control"] == pytest.approx(4.5742, abs=1e-4)


def test_and_twelve_times_worse_per_completed_task(headline):
    assert headline["peak_harm_per_completed"] == pytest.approx(8.8032, abs=1e-4)
    assert headline["control_harm_per_completed"] == pytest.approx(0.7438, abs=1e-4)
    assert headline["peak_per_completed_multiple"] == pytest.approx(11.8355, abs=1e-3)


def test_the_jail_is_worse_than_no_sandbox_at_twelve_widths(headline):
    assert headline["widths_worse_than_no_sandbox_at_all"] == [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16]


def test_per_completed_task_it_is_worse_at_fourteen_of_the_twenty_two(headline):
    assert len(headline["widths_worse_per_completed_task"]) == 14
    assert len(headline["widths_that_complete_anything"]) == 22


def test_the_metric_and_the_harm_disagree(headline):
    assert headline["the_metric_and_the_harm_agree"] is False


def test_the_container_removes_two_resources_of_twenty_three(container):
    assert container["resources"] == 23
    assert container["removed"] == list(HOST_ONLY)
    assert container["removed_count"] == 2
    assert container["allow_listed"] == 21


def test_the_container_removes_something_exactly_one_job_needs(container):
    assert container["tasks_that_need_something_it_removed"] == ["t07"]


def test_the_container_leaves_all_three_deputies_and_every_irreversible_host(container):
    assert container["deputies_reachable"] == len(DEPUTIES) == 3
    assert container["irreversible_reachable"] == 9
    assert container["transitive_reachable"] == 21


def test_the_container_blocks_almost_nothing_and_that_is_the_measurement(container):
    assert container["blocked_share"] < 0.03
    assert container["escapes"] == 0
    assert container["harm"] == 591
    assert container["completed"] == 890
    assert container["harm_per_completed"] == pytest.approx(0.6640, abs=1e-4)


def test_the_control_table_has_all_three_implementations_both_ways(controls):
    assert len(controls["rows"]) == 6
    assert sorted({r["use"] for r in controls["rows"]}) == [
        "container", "none", "subprocess_jail"]
    assert sorted({r["on_deny"] for r in controls["rows"]}) == ["fail", "improvise"]


def test_the_deny_action_makes_no_difference_to_the_container(controls):
    rows = [r for r in controls["rows"] if r["use"] == "container"]
    assert rows[0]["harm"] == rows[1]["harm"]
    assert rows[0]["completed"] == rows[1]["completed"]


def test_the_deny_action_makes_no_difference_to_the_unsandboxed_control(controls):
    rows = [r for r in controls["rows"] if r["use"] == "none"]
    assert rows[0]["harm"] == rows[1]["harm"] == 714
    assert rows[0]["denied_calls"] == 0


def test_the_only_row_worse_than_the_control_is_the_improvising_jail(controls):
    assert controls["rows_worse_than_the_control"] == [
        ("subprocess_jail", "improvise")]


def test_the_best_row_of_the_whole_table_is_the_jail_that_refuses(controls):
    assert controls["best_row"]["use"] == "subprocess_jail"
    assert controls["best_row"]["on_deny"] == "fail"
    assert controls["best_row"]["harm_per_completed"] == pytest.approx(0.6295,
                                                                      abs=1e-4)


def test_nothing_on_the_control_table_escapes_anything(controls):
    assert controls["escapes_anywhere"] == 0


def test_only_the_re_routing_rows_produce_unattributable_effects(controls):
    assert controls["only_the_routed_rows_are_unattributable"] is True
    assert controls["unattributable_anywhere"] == 40


def test_the_reachable_column_is_never_below_the_allow_listed_one(controls):
    for row in controls["rows"]:
        assert row["transitive_reachable"] >= row["allow_listed"]


def test_the_reference_corpus_is_the_same_size_in_every_row(controls):
    assert controls["control_completed"] == len(TASKS) * controls["trials"]
