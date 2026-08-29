"""Every sweep, and the number each one exists to make uncomfortable."""

from __future__ import annotations

from arc_ops.levels.l7_queues.complete import (
    LEASES,
    REDELIVERY_LIMITS,
    WORKER_WIDTHS,
    control_table,
    measure,
    sweep_lease,
    sweep_redeliveries,
    the_broker_cannot_see_the_damage,
    the_dead_letter_queue_is_not_a_list_of_lost_work,
    the_lease_is_a_timeout_on_the_service_time,
    the_lock_trades_corruption_for_duplication,
    what_the_lock_needs_from_the_lease,
)
from arc_ops.levels.l7_queues.demo import measure_all


# ------------------------------------------------------------------- headline
def test_the_worker_sweep_walks_one_to_thirty_two():
    h = the_broker_cannot_see_the_damage()
    assert [r["workers"] for r in h["rows"]] == list(WORKER_WIDTHS)
    assert h["widths"] == 32


def test_the_brokers_report_is_identical_across_twenty_four_widths():
    h = the_broker_cannot_see_the_damage()
    assert h["identical_widths"] == 24
    assert h["broker_signature"] == [483, 243, 289, 46, 6, 194, 218, 219, 24]


def test_the_lost_updates_move_from_zero_to_seventeen_hundred_over_the_same_range():
    h = the_broker_cannot_see_the_damage()
    assert h["lost_at_one_worker"] == 0
    assert h["lost_at_the_last_identical_width"] == 1710
    assert 70 < h["mean_lost_updates_per_extra_worker"] < 80


def test_tasks_applied_exactly_once_never_moves_at_any_width():
    h = the_broker_cannot_see_the_damage()
    assert h["exactly_once_is_flat_everywhere"] is True
    assert h["exactly_once_value"] == 194


def test_the_broker_only_starts_to_move_where_two_workers_share_a_message():
    h = the_broker_cannot_see_the_damage()
    assert h["first_width_where_the_broker_moves"] == 25
    assert h["first_width_with_a_double_execution"] == 25
    assert h["double_executions_in_the_identical_block"] == 0


def test_one_worker_is_the_only_correct_width_and_the_slowest():
    h = the_broker_cannot_see_the_damage()
    assert h["one_worker_is_the_only_correct_width"] is True
    assert h["makespan_at_one_worker"] == 18113
    assert round(h["speedup"], 2) == 22.61


def test_a_single_state_error_number_ranks_the_serialised_run_last():
    """Two failures with opposite signs cancel, so the sum is not a damage measure."""
    h = the_broker_cannot_see_the_damage()
    assert h["and_one_worker_has_the_worst_state_error"] is True
    assert h["state_error_at_one_worker"] == 5038
    assert h["lowest_state_error_lost_updates"] > 0


# ------------------------------------------------------------------------ dlq
def test_every_dead_letter_at_the_reference_settings_had_already_run():
    q = the_dead_letter_queue_is_not_a_list_of_lost_work()
    assert q["every_dead_letter_ran"] is True
    assert q["reference"]["dead_letters"] == 46
    assert q["reference"]["dead_lettered_but_applied"] == 46


def test_the_reference_run_loses_nothing_and_the_control_does():
    q = the_dead_letter_queue_is_not_a_list_of_lost_work()
    assert q["the_reference_loses_nothing"] is True
    assert q["the_control_reports_no_failures"] is True
    assert q["the_control_is_the_one_that_loses_work"] is True
    assert q["control"]["never_applied"] == 17


def test_the_dead_letter_queue_is_computable_before_the_run():
    q = the_dead_letter_queue_is_not_a_list_of_lost_work()
    assert q["the_dead_letter_queue_is_exactly_the_slow_tasks"] is True
    assert q["tasks_slower_than_the_lease"] == 46
    assert q["dead_lettered_ids"] == q["slower_than_the_lease"]


def test_the_in_flight_count_beats_the_worker_count():
    q = the_dead_letter_queue_is_not_a_list_of_lost_work()
    assert q["worker_count_beaten_by_inflight"] is True
    assert q["acks_that_arrived_after_the_lease_had_gone"] == 264


# ---------------------------------------------------------------------- lease
def test_the_lease_sweep_covers_every_declared_value():
    s = sweep_lease()
    assert [r["lease_seconds"] for r in s["rows"]] == list(LEASES)


def test_every_number_the_broker_reports_improves_as_the_lease_grows():
    assert sweep_lease()["broker_numbers_improve_monotonically"] is True


def test_the_safe_lease_is_the_maximum_service_time_and_not_a_percentile():
    s = sweep_lease()
    assert s["the_safe_lease_is_the_maximum_not_a_percentile"] is True
    assert s["first_clean_lease"] == s["max_service"] == 108
    assert s["duplicates_at_the_p99"] == 4
    assert s["tasks_over_the_p99"] == 2


def test_no_lease_fixes_a_lost_update():
    s = sweep_lease()
    assert s["lost_updates_are_not_fixed_by_any_lease"] is True
    assert s["control_lost_updates"] > 0


def test_a_longer_lease_costs_the_recovery_of_the_work_that_really_died():
    s = sweep_lease()
    assert s["a_longer_lease_costs_the_recovery"] is True
    assert s["best_makespan_lease"] == 108
    assert s["makespan_at_the_longest_lease"] > s["best_makespan"]


def test_the_false_redelivery_floor_is_cleared_at_every_lease():
    f = the_lease_is_a_timeout_on_the_service_time()
    assert f["every_row_clears_the_floor"] is True
    assert f["first_lease_with_no_slow_tasks"] == 108


def test_nine_tenths_of_the_reference_redeliveries_are_false():
    f = the_lease_is_a_timeout_on_the_service_time()
    assert round(f["false_share_at_the_reference"], 4) == 0.9012
    assert f["worst_false_share"] > 0.95


def test_the_false_share_falls_to_zero_once_the_lease_clears_the_tail():
    f = the_lease_is_a_timeout_on_the_service_time()
    tail = [r for r in f["rows"] if r["lease_seconds"] >= 108]
    assert all(r["false_share"] == 0.0 for r in tail)
    assert all(r["true_redeliveries"] == 17 for r in tail)


# ----------------------------------------------------------------------- lock
def test_the_lock_delivers_its_guarantee_exactly():
    lk = the_lock_trades_corruption_for_duplication()
    assert lk["the_guarantee_holds_exactly"] is True
    assert lk["lost_updates_without_the_lock"] == 377
    assert lk["lost_updates_with_the_lock"] == 0


def test_and_leaves_the_world_six_times_further_from_the_truth():
    lk = the_lock_trades_corruption_for_duplication()
    assert lk["state_error_without"] == 1163
    assert lk["state_error_with"] == 7038
    assert round(lk["state_error_multiple"], 2) == 6.05


def test_the_lock_turns_contention_into_redelivery():
    lk = the_lock_trades_corruption_for_duplication()
    assert lk["extra_redeliveries"] == 108
    assert lk["extra_dead_letters"] == 12
    assert lk["blocked_ticks"] > 20000
    assert round(lk["makespan_multiple"], 2) == 2.37


def test_the_lock_lowers_the_number_of_tasks_done_exactly_once():
    lk = the_lock_trades_corruption_for_duplication()
    assert lk["the_lock_lowers_exactly_once"] is True
    assert (lk["exactly_once_without"], lk["exactly_once_with"]) == (194, 153)


def test_skipping_instead_of_blocking_loses_a_quarter_of_the_corpus():
    lk = the_lock_trades_corruption_for_duplication()
    assert lk["skip_loses_tasks_outright"] == 60
    assert lk["skip_dead_letters"] == 95


def test_not_one_configuration_on_the_lock_table_is_correct():
    assert the_lock_trades_corruption_for_duplication()[
        "no_configuration_here_is_correct"] is True


def test_the_lock_needs_a_lease_four_times_longer_to_be_clean():
    wl = what_the_lock_needs_from_the_lease()
    assert wl["the_lock_needs_a_longer_lease"] is True
    assert wl["first_clean_lease_without_the_lock"] == 108
    assert wl["first_clean_lease_with_the_lock"] == 480
    assert round(wl["multiple"], 2) == 4.44


def test_and_correctness_still_costs_twice_the_makespan():
    wl = what_the_lock_needs_from_the_lease()
    assert round(wl["what_correctness_costs_in_makespan"], 2) == 2.10


# --------------------------------------------------------------- redeliveries
def test_the_redelivery_sweep_covers_every_declared_limit():
    rd = sweep_redeliveries()
    assert [r["max_redeliveries"] for r in rd["rows"]] == list(REDELIVERY_LIMITS)


def test_the_dead_letter_count_does_not_respond_to_the_redelivery_limit():
    rd = sweep_redeliveries()
    assert rd["dead_letters_are_flat"] is True
    assert rd["dead_letter_value"] == 46


def test_neither_does_the_number_of_tasks_done_exactly_once():
    rd = sweep_redeliveries()
    assert rd["exactly_once_value"] == 194
    assert rd["exactly_once_is_flat_from"] == 2


def test_the_limit_multiplies_the_damage_by_fifty_one():
    rd = sweep_redeliveries()
    assert rd["duplicates_at_one"] == 42
    assert rd["duplicates_at_the_top"] == 2144
    assert round(rd["duplicate_multiple"], 2) == 51.05
    assert round(rd["makespan_multiple"], 2) == 17.26


def test_turning_the_limit_off_loses_work_and_still_writes_dead_letters():
    rd = sweep_redeliveries()
    assert rd["turning_it_off_loses_work"] == 17
    assert rd["turning_it_off_still_dead_letters"] == 59
    assert rd["and_most_of_those_had_run"] == 42


# ------------------------------------------------------------------- controls
def test_the_control_table_holds_all_three_implementations():
    ct = control_table()
    assert [r["use"] for r in ct["rows"]] == ["none", "lease", "advisory_lock"]


def test_not_one_implementation_reaches_the_serial_answer():
    ct = control_table()
    assert ct["not_one_of_them_is_correct"] is True
    assert ct["expected_total"] == 4999


def test_the_control_is_the_fastest_and_the_only_one_that_loses_work():
    ct = control_table()
    assert ct["the_control_is_the_fastest"] is True
    assert ct["none_never_applied"] == 17
    assert ct["none_duplicates"] == 0
    assert ct["lease_never_applied"] == 0
    assert ct["lock_lost_updates"] == 0


# ---------------------------------------------------------------------- shape
def test_measure_returns_both_halves_of_the_story():
    row = measure(lease_seconds=30, max_redeliveries=5)
    for key in ("deliveries", "redeliveries", "dead_letters", "lost_updates",
                "duplicate_applies", "never_applied", "state_error", "makespan",
                "p99", "irreversible_p99"):
        assert key in row


def test_measure_all_carries_every_section_the_page_uses():
    everything = measure_all()
    for key in ("door", "corpus", "draw", "headline", "dlq", "lease", "floor",
                "lock", "lock_lease", "redeliveries", "fair", "two_by_two",
                "control_key", "controls", "reference"):
        assert key in everything
    assert everything["door"]["clean"] is True
