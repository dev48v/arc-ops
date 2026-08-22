"""The deterministic generator, the delay schedules, and the arrival histogram."""

from __future__ import annotations

import pytest

from arc_ops.levels.l1_retry_budgets.backoff import (
    BACKOFFS,
    Backoff,
    arrival_histogram,
    compare_backoffs,
)
from arc_ops.levels.l1_retry_budgets.rng import MASK, Lcg, stream


# ------------------------------------------------------------------------ rng
def test_the_generator_is_reproducible_from_a_seed():
    assert stream(1, 8) == stream(1, 8)
    assert stream(1, 8) != stream(2, 8)


def test_the_generator_is_pinned_so_the_javascript_port_cannot_drift():
    # Pinned values. If these change, the level page is measuring something else.
    assert Lcg(0).next_int() == 12345
    assert stream(20260823, 3) == pytest.approx(
        [0.22704038210213184, 0.8803333849646151, 0.9909123042598367], abs=1e-15
    )


def test_every_draw_is_inside_the_unit_interval():
    for v in stream(7, 500):
        assert 0.0 <= v < 1.0


def test_the_generator_stays_inside_31_bits():
    rng = Lcg(2**32 - 1)
    for _ in range(200):
        assert 0 <= rng.next_int() <= MASK


def test_next_below_is_bounded_and_refuses_a_bad_bound():
    rng = Lcg(3)
    for _ in range(100):
        assert 0 <= rng.next_below(7) < 7
    with pytest.raises(ValueError):
        Lcg(3).next_below(0)


def test_a_clone_continues_the_same_sequence():
    a = Lcg(11)
    [a.next_float() for _ in range(5)]
    b = a.clone()
    assert [a.next_float() for _ in range(5)] == [b.next_float() for _ in range(5)]


def test_the_generator_counts_its_draws():
    rng = Lcg(5)
    [rng.next_float() for _ in range(9)]
    assert rng.draws == 9


# -------------------------------------------------------------------- backoff
def test_the_exponential_window_doubles_and_then_caps():
    b = Backoff("t", base=1.0, cap=8.0)
    assert [b.window(a) for a in range(1, 7)] == [1.0, 2.0, 4.0, 8.0, 8.0, 8.0]


def test_a_fixed_schedule_does_not_grow():
    b = Backoff("t", base=3.0, exponential=False)
    assert [b.window(a) for a in (1, 2, 5)] == [3.0, 3.0, 3.0]


def test_attempt_numbering_starts_at_one():
    with pytest.raises(ValueError):
        BACKOFFS["exponential"].window(0)


def test_a_schedule_refuses_nonsense_configuration():
    with pytest.raises(ValueError):
        Backoff("t", jitter="sprinkles")
    with pytest.raises(ValueError):
        Backoff("t", base=0.0)
    with pytest.raises(ValueError):
        Backoff("t", base=10.0, cap=1.0)


def test_jitter_needs_a_generator_so_the_run_stays_reproducible():
    with pytest.raises(ValueError):
        BACKOFFS["exponential_full_jitter"].delay(1)


def test_a_deterministic_delay_ignores_the_generator_entirely():
    b = BACKOFFS["exponential"]
    assert b.delay(2, Lcg(1)) == b.delay(2, Lcg(999)) == 8.0


def test_full_jitter_stays_inside_the_window_and_equal_jitter_inside_its_half():
    full, equal = BACKOFFS["exponential_full_jitter"], BACKOFFS["exponential_equal_jitter"]
    for seed in range(40):
        w = full.window(2)
        assert 0.0 <= full.delay(2, Lcg(seed)) < w
        assert w / 2 <= equal.delay(2, Lcg(seed)) < w


def test_decorrelated_jitter_walks_from_the_previous_delay():
    b = BACKOFFS["decorrelated_jitter"]
    small = b.delay(1, Lcg(4), previous=4.0)
    large = b.delay(1, Lcg(4), previous=40.0)
    assert large > small, "the previous delay had no effect, so it is not decorrelated"
    assert b.delay(1, Lcg(4), previous=1e9) <= b.cap


def test_a_schedule_is_cumulative_and_monotonic():
    times = BACKOFFS["exponential"].schedule(4)
    assert times == [4.0, 12.0, 28.0, 60.0]
    assert all(b > a for a, b in zip(times, times[1:]))


# ------------------------------------------------------------------ histogram
def test_exponential_backoff_alone_does_not_spread_clients_at_all():
    """THE measurement of this module. Fixed and exponential have the same peak."""
    fixed = arrival_histogram(BACKOFFS["fixed"], clients=200, rounds=3)
    expo = arrival_histogram(BACKOFFS["exponential"], clients=200, rounds=3)
    assert fixed.peak == expo.peak == 200
    assert fixed.occupied == expo.occupied == 3
    assert fixed.synchronised_rounds == expo.synchronised_rounds == 3


def test_exponential_spreads_across_rounds_and_not_across_clients():
    expo = arrival_histogram(BACKOFFS["exponential"], clients=200, rounds=3)
    fixed = arrival_histogram(BACKOFFS["fixed"], clients=200, rounds=3)
    assert expo.spread > fixed.spread, "the rounds did not move further apart"
    assert expo.per_round_peak == [200, 200, 200], "a round split without jitter"


def test_jitter_is_what_desynchronises_a_population():
    hs = compare_backoffs(clients=200, rounds=3)
    assert hs["fixed"].synchronised_rounds == 3
    assert hs["exponential"].synchronised_rounds == 3
    for name in ("exponential_equal_jitter", "exponential_full_jitter", "decorrelated_jitter"):
        assert hs[name].synchronised_rounds == 0, "%s left a round synchronised" % name


def test_the_peak_falls_monotonically_as_jitter_improves():
    hs = compare_backoffs(clients=200, rounds=3)
    peaks = [
        hs["fixed"].peak,
        hs["exponential_equal_jitter"].peak,
        hs["exponential_full_jitter"].peak,
        hs["decorrelated_jitter"].peak,
    ]
    assert peaks == [200, 100, 78, 33]
    assert peaks == sorted(peaks, reverse=True)


def test_only_the_best_schedule_is_absorbed_by_sixty_spare_capacity():
    """A result that contradicts the folklore: full jitter alone is not enough here."""
    hs = compare_backoffs(clients=200, rounds=3)
    absorbed = {n: h.absorbed_by(60) for n, h in hs.items()}
    assert absorbed == {
        "fixed": False,
        "exponential": False,
        "exponential_equal_jitter": False,
        "exponential_full_jitter": False,
        "decorrelated_jitter": True,
    }


def test_overflow_is_the_collision_count_that_costs_something():
    hs = compare_backoffs(clients=200, rounds=3)
    assert hs["fixed"].overflow(60) == hs["exponential"].overflow(60) == 420
    assert hs["exponential_full_jitter"].overflow(60) == 23
    assert hs["decorrelated_jitter"].overflow(60) == 0
    with pytest.raises(ValueError):
        hs["fixed"].overflow(-1)


def test_overflow_falls_to_zero_once_capacity_covers_the_peak():
    h = arrival_histogram(BACKOFFS["exponential_full_jitter"], clients=200, rounds=3)
    assert h.overflow(h.peak) == 0
    assert h.overflow(h.peak - 1) > 0


def test_every_client_retry_is_accounted_for():
    h = arrival_histogram(BACKOFFS["exponential_full_jitter"], clients=137, rounds=4)
    assert h.arrivals == 137 * 4
    assert h.collisions == h.arrivals - h.occupied


def test_the_histogram_is_reproducible_and_seed_dependent():
    a = arrival_histogram(BACKOFFS["exponential_full_jitter"], clients=50, seed=1)
    b = arrival_histogram(BACKOFFS["exponential_full_jitter"], clients=50, seed=1)
    c = arrival_histogram(BACKOFFS["exponential_full_jitter"], clients=50, seed=2)
    assert a.slots == b.slots
    assert a.slots != c.slots


def test_no_two_clients_share_a_jitter_stream():
    """If they did, the whole figure would understate the spread."""
    b = BACKOFFS["exponential_full_jitter"]
    first_draws = {b.delay(1, Lcg(20260823 + c * 7919)) for c in range(200)}
    assert len(first_draws) > 190, "clients are colliding on the generator, not on the slot"
