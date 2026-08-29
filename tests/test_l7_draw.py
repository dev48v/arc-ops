"""The generator L7 draws its whole world from, and its three broken columns."""

from __future__ import annotations

import pytest

from arc_ops.levels.l1_retry_budgets.rng import Lcg
from arc_ops.levels.l7_queues.draw import (
    SEED,
    below,
    below_unfolded,
    draws,
    fmix32,
    mix,
    mix_high_only,
)


def test_the_finalizer_is_a_32_bit_function():
    for value in (0, 1, 2 ** 31, 2 ** 32 - 1, 123456789):
        assert 0 <= fmix32(value) < 2 ** 32


def test_the_finalizer_is_deterministic():
    assert fmix32(999) == fmix32(999)
    assert fmix32(999) != fmix32(1000)


def test_mix_is_stable_across_calls_and_orders():
    assert mix("a", 1) == mix("a", 1)
    assert mix("a", 1) != mix(1, "a")


def test_mix_folds_both_halves_of_the_hash():
    """The control uses only the high half; the shipped seed uses both."""
    assert mix(SEED, "x") != mix_high_only(SEED, "x")


def test_below_stays_inside_its_bound():
    for bound in (2, 3, 5, 8, 100, 240):
        for i in range(200):
            assert 0 <= below(bound, SEED, "b", i) < bound


def test_below_refuses_a_bound_of_zero():
    with pytest.raises(ValueError):
        below(0, "x")
    with pytest.raises(ValueError):
        below_unfolded(-1, "x")


def test_below_is_the_high_bits_not_a_modulo():
    for i in range(50):
        expected = (Lcg(mix(SEED, "b", i)).next_int() * 7) >> 31
        assert below(7, SEED, "b", i) == expected


def test_the_high_bit_draw_does_not_alternate_parity_at_an_even_bound():
    values = [below(2, SEED, "parity", i) for i in range(2000)]
    flips = sum(1 for a, b in zip(values, values[1:]) if a != b)
    assert 0.4 < flips / 1999.0 < 0.6


def test_one_stream_taken_modulo_two_alternates_parity_forever():
    """The L1 defect, kept as a test so it cannot come back unnoticed.

    The multiplier and the increment are both odd, so the low bit flips on
    every step of a single stream.
    """
    lcg = Lcg(mix(SEED, "parity"))
    values = [lcg.next_int() % 2 for _ in range(2000)]
    flips = sum(1 for a, b in zip(values, values[1:]) if a != b)
    assert flips == 1999


def test_and_that_stream_is_perfectly_uniform_while_being_perfectly_predictable():
    lcg = Lcg(mix(SEED, "parity"))
    values = [lcg.next_int() % 2 for _ in range(2000)]
    assert sum(values) == 1000
    assert values[2:] == values[:-2]


def test_the_same_stream_taken_from_the_high_bits_does_not():
    lcg = Lcg(mix(SEED, "parity"))
    values = [(lcg.next_int() * 2) >> 31 for _ in range(2000)]
    flips = sum(1 for a, b in zip(values, values[1:]) if a != b)
    assert flips < 1500


def test_draws_returns_four_named_columns():
    d = draws(count=4000)
    assert len(d["rows"]) == 4
    assert d["rows"][0]["name"] == "folded seed, high bits"
    assert {r["name"] for r in d["rows"]} == {
        "folded seed, high bits", "unfolded seed, high bits",
        "unfolded seed, modulo", "folded seed, modulo"}


def test_the_shipped_column_passes_both_tests():
    d = draws()
    assert d["the_shipped_column_passes_both"] is True


def test_the_control_column_passes_the_histogram_and_fails_the_serial_test():
    d = draws()
    assert d["the_control_passes_only_one"] is True


def test_the_lowest_chi_square_column_is_the_serially_correlated_one():
    """The whole point, on a level about what order two things happen in."""
    d = draws()
    lowest = min(d["rows"], key=lambda r: r["chi_square"])
    assert lowest["passes_histogram"] is True
    assert abs(lowest["parity_flip_share"] - 0.5) > 0.25


def test_the_histogram_cannot_tell_the_columns_apart():
    d = draws()
    assert d["the_histogram_cannot_tell_them_apart"] is True
    assert d["columns_that_pass_the_histogram"] > d["columns_that_pass_the_serial_test"]


def test_every_draw_is_reproducible():
    assert draws(count=2000)["rows"][0] == draws(count=2000)["rows"][0]


def test_the_draw_uses_no_floating_point_for_the_value_itself():
    """Integer multiply and shift only, so the browser port cannot drift."""
    assert isinstance(below(97, SEED, "int", 1), int)
    assert isinstance(below_unfolded(97, SEED, "int", 1), int)


def test_the_bound_is_honoured_at_the_extremes():
    assert below(1, SEED, "one") == 0
    assert 0 <= below(2 ** 20, SEED, "big") < 2 ** 20
