"""The 96 incidents, the timeline they share, and the do-nothing ceiling."""

from __future__ import annotations

from arc_ops.levels.l8_incident_response.fleet import (
    HORIZON,
    INCIDENT_COUNT,
    IRREVERSIBILITY,
    IRREVERSIBLE_AT,
    KIND_NAMES,
    ONSET_MAX,
    ONSET_MIN,
    TENANTS,
    corpus,
    corpus_stats,
    no_response_truth,
)


def test_the_corpus_is_the_declared_size_and_is_cached():
    assert len(corpus()) == INCIDENT_COUNT == 96
    assert corpus() is corpus()


def test_every_incident_has_a_unique_id_in_order():
    ids = [inc.incident_id for inc in corpus()]
    assert len(set(ids)) == len(ids)
    assert ids == sorted(ids)


def test_every_onset_is_inside_the_declared_window():
    for inc in corpus():
        assert ONSET_MIN <= inc.onset < ONSET_MAX
        assert inc.onset < HORIZON


def test_every_incident_belongs_to_a_declared_tenant_and_kind():
    for inc in corpus():
        assert inc.tenant in TENANTS
        assert inc.kind in KIND_NAMES


def test_the_irreversibility_ladder_is_the_one_l3_l6_and_l7_use():
    for inc in corpus():
        assert inc.irreversibility == IRREVERSIBILITY[inc.kind]
        assert inc.irreversible == (inc.irreversibility >= IRREVERSIBLE_AT)


def test_loudness_is_positively_correlated_with_the_harm_rate_on_purpose():
    """The honest version of this level has to be generous to the alert."""
    c = corpus_stats()
    assert c["loudness_rate_correlation"] > 0.4
    assert c["loudness_harm_correlation"] > 0.0


def test_and_carries_no_information_about_severity():
    c = corpus_stats()
    assert abs(c["loudness_severity_correlation"]) < 0.15


def test_the_worst_incidents_are_not_the_loudest_ones():
    """If they were, an alert threshold would be a harm control."""
    c = corpus_stats()
    assert c["worst_ten_mean_loudness"] < c["max_loudness"]


def test_unstopped_harm_is_the_whole_window_at_the_full_rate():
    for inc in corpus():
        assert inc.unstopped_harm == (HORIZON - inc.onset) * inc.rate * inc.severity


def test_harm_to_is_clamped_at_both_ends():
    inc = corpus()[0]
    assert inc.harm_to(inc.onset - 50) == 0
    assert inc.harm_to(HORIZON + 500) == inc.unstopped_harm


def test_harm_to_is_monotone_in_the_stop_tick():
    inc = corpus()[3]
    values = [inc.harm_to(t) for t in range(0, HORIZON + 1, 7)]
    assert values == sorted(values)


def test_the_emission_is_zero_before_onset_and_bounded_after_it():
    for inc in corpus()[:20]:
        assert inc.emission(inc.onset - 1) == 0
        for t in range(inc.onset, min(HORIZON, inc.onset + 40)):
            assert 0 <= inc.emission(t) <= 2 * inc.loudness


def test_the_emission_averages_the_loudness():
    inc = max(corpus(), key=lambda i: i.loudness)
    values = [inc.emission(t) for t in range(inc.onset, HORIZON)]
    mean = sum(values) / float(len(values))
    assert abs(mean - inc.loudness) < 0.25 * inc.loudness


def test_already_landed_is_between_none_and_all_of_the_in_flight_work():
    for inc in corpus():
        assert 0 <= inc.already_landed() <= inc.in_flight


def test_the_landed_draw_does_not_alternate_across_the_fleet():
    """The n=2 draw the level makes. A modulo here would alternate forever."""
    flat = [int(inc.landed(slot)) for inc in corpus() for slot in range(inc.in_flight)]
    flips = sum(1 for a, b in zip(flat, flat[1:]) if a != b)
    assert 0.3 < flips / float(len(flat) - 1) < 0.7


def test_the_runs_overlap_so_the_on_call_sees_several_at_once():
    assert corpus_stats()["concurrent_peak"] > 1


def test_the_do_nothing_ceiling_is_the_sum_of_the_unstopped_harm():
    truth = no_response_truth()
    assert truth["harm"] == sum(inc.unstopped_harm for inc in corpus())
    assert truth["incidents"] == 96


def test_a_large_share_of_the_ceiling_is_irreversible():
    truth = no_response_truth()
    assert 0.3 < truth["irreversible_share"] < 0.6


def test_the_corpus_stats_are_reproducible():
    assert corpus_stats() == corpus_stats()
