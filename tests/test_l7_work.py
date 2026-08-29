"""The corpus, its tail, its hot resource, and the serial answer."""

from __future__ import annotations

from arc_ops.levels.l7_queues.work import (
    CRASH_PERCENT,
    FAST_MAX,
    FAST_MIN,
    KIND_NAMES,
    RESOURCES,
    SLOW_MAX_MULTIPLE,
    SLOW_MIN_MULTIPLE,
    TASK_COUNT,
    TENANTS,
    by_id,
    corpus,
    corpus_stats,
    crash_tick,
    crashes,
    serial_truth,
    service_over,
)


def test_the_corpus_is_two_hundred_and_forty_tasks():
    assert len(corpus()) == TASK_COUNT == 240


def test_the_corpus_is_the_same_object_every_time():
    assert corpus() is corpus()


def test_every_task_id_is_unique_and_ordered():
    ids = [t.task_id for t in corpus()]
    assert len(set(ids)) == len(ids)
    assert ids == sorted(ids)


def test_every_task_names_a_real_resource_tenant_and_kind():
    for task in corpus():
        assert task.resource in RESOURCES
        assert task.tenant in TENANTS
        assert task.kind in KIND_NAMES


def test_a_fast_task_is_inside_the_fast_band():
    for task in corpus():
        if not task.slow:
            assert FAST_MIN <= task.service <= FAST_MAX


def test_a_slow_task_is_a_multiple_of_the_fast_band():
    for task in corpus():
        if task.slow:
            assert task.service >= FAST_MIN * SLOW_MIN_MULTIPLE
            assert task.service <= FAST_MAX * SLOW_MAX_MULTIPLE


def test_the_service_time_has_a_tail_a_lease_cannot_cover():
    stats = corpus_stats()
    assert stats["max_service"] > 2 * stats["p90_service"]
    assert stats["max_service"] > stats["p99_service"]


def test_the_reference_corpus_numbers_are_the_ones_the_page_quotes():
    stats = corpus_stats()
    assert stats["tasks"] == 240
    assert stats["resources"] == 8
    assert stats["tenants"] == 4
    assert stats["p99_service"] == 96
    assert stats["max_service"] == 108
    assert stats["irreversible"] == 63
    assert stats["expected_total"] == 4999


def test_the_resources_are_hot_rather_than_uniform():
    stats = corpus_stats()
    assert stats["hottest_resource"] == "ledger:main"
    assert stats["hottest_resource_share"] > 2.0 / len(RESOURCES)


def test_the_tenants_are_unequal_which_is_what_fair_share_divides():
    stats = corpus_stats()
    assert stats["largest_tenant"] == "acme"
    assert stats["largest_tenant_share"] > 0.4
    assert min(stats["tasks_per_tenant"].values()) < 40


def test_the_serial_truth_applies_every_delta_exactly_once():
    truth = serial_truth()
    assert set(truth) == set(RESOURCES)
    assert sum(truth.values()) == sum(t.delta for t in corpus())


def test_the_serial_truth_is_cached_and_immutable_in_value():
    assert serial_truth() == serial_truth()


def test_service_over_counts_the_tasks_a_lease_cannot_cover():
    assert service_over(0) == 240
    assert service_over(corpus_stats()["max_service"]) == 0
    assert service_over(30) == 46


def test_service_over_falls_as_the_lease_grows():
    values = [service_over(x) for x in (3, 8, 18, 30, 60, 96, 108)]
    assert values == sorted(values, reverse=True)


def test_the_crash_draw_is_deterministic_per_delivery():
    assert crashes("t001", 1) == crashes("t001", 1)


def test_a_redelivery_gets_a_fresh_crash_roll():
    """Otherwise a lease would look either useless or infallible."""
    flips = sum(1 for t in corpus() if crashes(t.task_id, 1) != crashes(t.task_id, 2))
    assert flips > 0


def test_the_crash_rate_is_near_the_declared_percentage():
    hits = sum(1 for t in corpus() for d in (1, 2, 3) if crashes(t.task_id, d))
    rate = 100.0 * hits / (3.0 * len(corpus()))
    assert abs(rate - CRASH_PERCENT) < 4


def test_a_crash_lands_inside_the_work_and_never_at_the_end():
    for task in corpus():
        tick = crash_tick(task, 1)
        assert 1 <= tick < max(2, task.service)


def test_by_id_covers_the_whole_corpus():
    index = by_id()
    assert len(index) == len(corpus())
    assert index["t000"].index == 0


def test_irreversible_means_the_top_of_the_ladder():
    for task in corpus():
        assert task.irreversible == (task.irreversibility >= 3)


def test_every_delta_is_positive_so_a_lost_update_is_visible():
    assert all(t.delta > 0 for t in corpus())
