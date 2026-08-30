"""The monitor, the confirmation window, and the population it selects."""

from __future__ import annotations

import pytest

from arc_ops.levels.l8_incident_response.detect import (
    BLOCK_MAX,
    CONFIRM_WINDOWS,
    JITTER_MAX,
    NOISE_BLOCK,
    NOISE_CEILING,
    REFERENCE_CONFIRM,
    REFERENCE_THRESHOLD,
    alert_report,
    never_paged,
    noise_at,
    readings,
    readings_stats,
    scan,
    the_window_selects_the_population,
)
from arc_ops.levels.l8_incident_response.fleet import HORIZON, corpus


def test_the_noise_is_bounded_by_its_declared_ceiling():
    for index in range(8):
        for tick in range(HORIZON):
            assert 0 <= noise_at(index, tick) <= NOISE_CEILING
    assert NOISE_CEILING == BLOCK_MAX - 1 + JITTER_MAX - 1


def test_the_noise_holds_its_block_component_for_the_block_length():
    """A blip is not one tick long, which is why a window shorter than it fails."""
    block_values = set()
    for tick in range(NOISE_BLOCK):
        block_values.add(noise_at(0, tick) - noise_at(0, 0))
    assert len(block_values) <= JITTER_MAX


def test_the_readings_are_the_noise_before_onset():
    inc = corpus()[0]
    values = readings(inc.index)
    assert len(values) == HORIZON
    for tick in range(inc.onset):
        assert values[tick] == noise_at(inc.index, tick)


def test_the_readings_are_higher_after_onset_on_average():
    for inc in corpus()[:12]:
        stats = readings_stats(inc.index)
        assert stats["mean_after_onset"] > stats["mean_before_onset"]


def test_the_readings_are_cached():
    assert readings(0) is readings(0)


def test_a_confirmation_window_of_zero_is_refused():
    with pytest.raises(ValueError):
        scan(0, REFERENCE_THRESHOLD, 0)


def test_a_page_is_never_before_the_onset():
    for inc in corpus():
        report = scan(inc.index, REFERENCE_THRESHOLD, REFERENCE_CONFIRM)
        if report["page"] is not None:
            assert report["page"] >= inc.onset
            assert report["detect_ticks"] == report["page"] - inc.onset


def test_every_false_page_is_before_the_onset():
    for inc in corpus():
        report = scan(inc.index, REFERENCE_THRESHOLD, REFERENCE_CONFIRM)
        for tick in report["false_pages"]:
            assert tick < inc.onset


def test_a_page_needs_the_condition_to_hold_through_the_window():
    inc = corpus()[0]
    report = scan(inc.index, REFERENCE_THRESHOLD, 4)
    if report["page"] is not None:
        values = readings(inc.index)
        window = values[report["page"] - 3:report["page"] + 1]
        assert all(v >= REFERENCE_THRESHOLD for v in window)


def test_widening_the_window_never_detects_more_incidents():
    counts = [alert_report(REFERENCE_THRESHOLD, k)["detected"] for k in CONFIRM_WINDOWS]
    assert counts == sorted(counts, reverse=True)


def test_widening_the_window_removes_the_false_pages():
    report = the_window_selects_the_population()
    assert report["false_pages_first"] > report["false_pages_last"]
    assert report["false_pages_last"] == 0
    assert report["false_pages_fall"] is True


def test_and_it_raises_the_number_nobody_can_count():
    report = the_window_selects_the_population()
    assert report["missed_last"] > report["missed_first"]
    assert report["missed_harm_last"] > report["missed_harm_first"]


def test_the_survivors_are_louder_than_the_ones_that_stopped_paging():
    """The mechanism behind every self-reported improvement on this level."""
    report = the_window_selects_the_population()
    assert report["loudness_of_the_survivors_rises"] is True
    assert (report["mean_loudness_detected_last"]
            > report["mean_loudness_detected_first"])


def test_the_precision_everybody_optimises_goes_to_one():
    report = the_window_selects_the_population()
    assert report["precision_rises"] is True
    assert report["rows"][-1]["precision"] == 1.0


def test_a_higher_threshold_also_removes_false_pages():
    low = alert_report(18, REFERENCE_CONFIRM)
    high = alert_report(30, REFERENCE_CONFIRM)
    assert high["false_pages"] < low["false_pages"]


def test_the_missed_incidents_are_quieter_than_the_heard_ones():
    silence = never_paged(30, 8)
    assert silence["never_paged"] > 0
    assert silence["mean_loudness_silent"] < silence["mean_loudness_heard"]


def test_nothing_is_invisible_by_arithmetic_at_the_reference_settings():
    """Every incident CAN cross the line; whether it does is the question."""
    silence = never_paged()
    assert silence["never_paged"] == 0
    assert silence["silent_harm"] == 0


def test_the_alert_report_partitions_the_fleet():
    report = alert_report(30, 8)
    assert report["detected"] + report["missed"] == len(corpus())
    assert report["pages"] == report["real_pages"] + report["false_pages"]


def test_the_scan_is_cached_and_reproducible():
    assert scan(0, 24, 3) is scan(0, 24, 3)
    assert alert_report() == alert_report()
