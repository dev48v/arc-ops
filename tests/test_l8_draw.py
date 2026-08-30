"""The generator L8 draws its whole world from, and the n=2 trap it avoids."""

from __future__ import annotations

import pytest

from arc_ops.levels.l1_retry_budgets.rng import Lcg
from arc_ops.levels.l8_incident_response.draw import (
    SEED,
    below,
    below_unfolded,
    coin,
    draws,
    fmix32,
    mix,
    mix_high_only,
)


def test_the_finalizer_is_a_32_bit_function():
    for value in (0, 1, 2 ** 31, 2 ** 32 - 1, 987654321):
        assert 0 <= fmix32(value) < 2 ** 32


def test_the_finalizer_is_deterministic_and_not_the_identity():
    assert fmix32(4242) == fmix32(4242)
    assert fmix32(4242) != fmix32(4243)
    assert fmix32(4242) != 4242


def test_mix_is_stable_across_calls_and_sensitive_to_order():
    assert mix("a", 1) == mix("a", 1)
    assert mix("a", 1) != mix(1, "a")


def test_mix_folds_both_halves_of_the_hash():
    assert mix(SEED, "x") != mix_high_only(SEED, "x")


def test_the_seed_is_this_days_seed():
    assert SEED == 20260831


def test_below_stays_inside_its_bound():
    for bound in (2, 3, 5, 8, 96, 240):
        for i in range(200):
            assert 0 <= below(bound, SEED, "b", i) < bound


def test_below_refuses_a_bound_of_zero_or_less():
    with pytest.raises(ValueError):
        below(0, "x")
    with pytest.raises(ValueError):
        below_unfolded(-1, "x")


def test_below_is_the_high_bits_not_a_modulo():
    for i in range(50):
        expected = (Lcg(mix(SEED, "b", i)).next_int() * 7) >> 31
        assert below(7, SEED, "b", i) == expected


def test_the_high_bit_draw_does_not_alternate_parity_at_bound_two():
    values = [below(2, SEED, "parity", i) for i in range(2000)]
    flips = sum(1 for a, b in zip(values, values[1:]) if a != b)
    assert 0.4 < flips / 1999.0 < 0.6


def test_the_coin_shows_the_low_bit_alternating_on_every_step():
    """One generator, two readings of the same values. Only one is usable."""
    k = coin(4000)
    assert k["low_bit_alternates"] is True
    assert k["low_flip_share"] == 1.0
    assert k["high_bit_alternates"] is False


def test_the_broken_coin_column_has_the_better_histogram():
    """The whole reason a uniformity test cannot find this defect."""
    k = coin(4000)
    assert k["low_chi_square"] == 0.0
    assert k["the_broken_column_has_the_better_histogram"] is True
    assert k["low_ones"] * 2 == k["draws"]


def test_the_coin_high_bit_is_still_close_to_half():
    k = coin(4000)
    assert abs(k["high_ones"] - k["draws"] / 2) < 0.05 * k["draws"]


def test_four_columns_are_scored_twice_each():
    d = draws(count=4000)
    assert len(d["rows"]) == 4
    for row in d["rows"]:
        assert "passes_histogram" in row and "passes_serial" in row


def test_the_shipped_column_passes_both_tests():
    d = draws(count=4000)
    assert d["the_shipped_column_passes_both"] is True


def test_more_than_one_column_passes_the_histogram():
    """A histogram cannot separate the good draw from the predictable one."""
    d = draws(count=4000)
    assert d["columns_that_pass_the_histogram"] > 1
    assert d["the_histogram_cannot_tell_them_apart"] is True


def test_the_lowest_chi_square_column_is_serially_correlated():
    """At the published sample size, which is the one the page quotes."""
    d = draws()
    assert abs(d["lowest_chi_square_parity_flip_share"] - 0.5) > 0.25
    assert d["lowest_chi_square_column"] == "unfolded seed, high bits"


def test_fewer_columns_pass_the_serial_test_than_the_histogram():
    d = draws(count=4000)
    assert (d["columns_that_pass_the_serial_test"]
            < d["columns_that_pass_the_histogram"])


def test_the_draw_is_reproducible():
    assert draws(count=1000)["rows"][0] == draws(count=1000)["rows"][0]
