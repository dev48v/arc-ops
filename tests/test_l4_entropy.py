"""Ten named sources, one door, and the structural claim read off the package."""

from __future__ import annotations

import os

import pytest

from arc_ops.levels.l4_determinism.entropy import (
    BY_LAYER,
    BY_NAME,
    FIXABLE,
    FORBIDDEN_CALLS,
    FORBIDDEN_IMPORTS,
    FROZEN_CLOCK,
    LAYERS,
    ORDERING_FAMILY,
    SOURCE_NAMES,
    SOURCES,
    Entropy,
    all_frozen,
    all_live,
    fixed_everything_fixable,
    layer_split,
    mix,
    one_clock,
)

PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "src", "arc_ops", "levels", "l4_determinism")


# ------------------------------------------------------- the structural claim
def test_no_module_in_the_package_imports_a_real_source_of_nondeterminism():
    """The whole level rests on this. One real clock and every number is a guess."""
    door = one_clock(PKG)
    assert door["forbidden_imports"] == []
    assert door["forbidden_calls"] == []


def test_no_module_iterates_an_unordered_collection():
    """The ordering family is the bug this level measures. It may not contain one."""
    assert one_clock(PKG)["unsorted_iterations"] == []


def test_the_package_is_clean_and_every_module_is_parsed():
    door = one_clock(PKG)
    assert door["clean"] is True
    assert door["modules"] == len(door["module_names"])
    assert "entropy.py" in door["module_names"]
    assert "demo.py" in door["module_names"]


def test_the_claim_is_answered_by_parsing_and_not_by_grepping():
    """A regex would count the words in the docstrings, which name every one."""
    with open(os.path.join(PKG, "entropy.py"), "r", encoding="utf-8") as fh:
        text = fh.read()
    for name in ("time.time", "random.random", "uuid.uuid4"):
        assert name in text
    assert one_clock(PKG)["forbidden_calls"] == []


def test_every_draw_site_goes_through_a_named_source():
    door = one_clock(PKG)
    assert door["entropy_call_sites"] > 0
    assert door["sources"] == len(SOURCES)


def test_the_forbidden_lists_are_not_empty_or_the_check_proves_nothing():
    assert len(FORBIDDEN_IMPORTS) >= 5
    assert len(FORBIDDEN_CALLS) >= 8


# --------------------------------------------------------------- the taxonomy
def test_there_are_ten_sources_on_three_layers():
    assert len(SOURCES) == 10
    assert len(SOURCE_NAMES) == len(set(SOURCE_NAMES)) == 10
    assert LAYERS == ("harness", "transport", "model")
    assert [len(BY_LAYER[ly]) for ly in LAYERS] == [6, 2, 2]


def test_eight_of_ten_are_yours_and_the_two_that_are_not_are_the_model():
    assert len(FIXABLE) == 8
    assert sorted(set(SOURCE_NAMES) - FIXABLE) == sorted(BY_LAYER["model"])
    for name in BY_LAYER["model"]:
        assert BY_NAME[name].fixable is False


def test_the_ordering_family_is_three_names_all_of_them_one_sorted_call():
    assert len(ORDERING_FAMILY) == 3
    for name in ORDERING_FAMILY:
        assert "sorted()" in BY_NAME[name].fix
        assert BY_NAME[name].layer == "harness"


def test_every_source_states_a_layer_a_fix_and_whether_the_fix_is_yours():
    for src in SOURCES:
        assert src.layer in LAYERS
        assert src.what and src.fix
        assert isinstance(src.fixable, bool)
        assert src.as_dict()["name"] == src.name


def test_layer_split_partitions_the_names():
    split = layer_split(SOURCE_NAMES)
    assert sorted(n for ly in LAYERS for n in split[ly]) == sorted(SOURCE_NAMES)


# -------------------------------------------------------------- the mechanism
def test_a_frozen_source_does_not_depend_on_the_nonce():
    ent = all_live().freeze("wall_clock")
    assert ent.clock(0, 0) == ent.at(99).clock(0, 0) == FROZEN_CLOCK


def test_a_live_source_does():
    ent = all_live()
    assert len({ent.at(n).clock(0, 0) for n in range(40)}) > 1


def test_nonce_zero_is_the_recording_whatever_is_live():
    """Every panel diffs against nonce 0, so this has to hold or nothing lines up."""
    for source in SOURCE_NAMES:
        live = all_live().at(0)
        frozen = live.freeze(source)
        assert live.draw(source, 1, 2) == frozen.draw(source, 1, 2)


def test_freezing_an_ordering_source_is_literally_sorted():
    ent = all_live().freeze("set_order")
    assert ent.order("set_order", ["c", "a", "b"], 0) == ("a", "b", "c")


def test_a_live_ordering_source_is_a_real_permutation_not_a_rotation():
    ent = all_live()
    seen = {ent.at(n).order("set_order", ["a", "b", "c", "d"], 0) for n in range(60)}
    assert len(seen) > 2


def test_a_frozen_request_id_is_derived_from_the_intent_which_is_l0s_key():
    ent = all_frozen()
    a = ent.request_id("refund|order/1|100", 0, 0)
    b = ent.at(77).request_id("refund|order/1|100", 9, 9)
    assert a == b
    assert a != ent.request_id("refund|order/2|100", 0, 0)


def test_a_live_request_id_is_different_on_every_attempt():
    ent = all_live()
    ids = {ent.at(n).request_id("refund|order/1|100", 0, 0) for n in range(40)}
    assert len(ids) > 30


def test_below_is_uniform_rather_than_a_modulo_of_the_low_bit():
    """The L1 LCG has odd MULT and INC, so draw() % 2 is the seed's low bit + 1.

    Taken as a modulo this came back constant across the first ten nonces, which
    silently froze the sampling source and half of every shuffle.
    """
    for bound in (2, 3, 4, 8):
        seen = [all_live(nonce=n).below("sampling", bound, 0) for n in range(400)]
        assert sorted(set(seen)) == list(range(bound))
        for value in range(bound):
            share = seen.count(value) / len(seen)
            assert 0.6 / bound < share < 1.6 / bound


def test_below_refuses_a_bound_that_is_not_positive():
    with pytest.raises(ValueError):
        all_live().below("sampling", 0, 0)


def test_an_unknown_source_is_an_error_not_a_fallback():
    with pytest.raises(KeyError):
        all_live().draw("cosmic_rays", 0)
    with pytest.raises(KeyError):
        Entropy(live=frozenset({"cosmic_rays"}))


def test_freeze_thaw_only_and_at_are_all_pure():
    ent = all_live()
    assert ent.freeze("wall_clock").live == ent.live - {"wall_clock"}
    assert ent.freeze("wall_clock").thaw("wall_clock").live == ent.live
    assert ent.only("sampling").live == frozenset({"sampling"})
    assert ent.at(7).nonce == 7 and ent.nonce == 0
    assert all_live().live == frozenset(SOURCE_NAMES)
    assert all_frozen().live == frozenset()


def test_fixed_everything_fixable_leaves_exactly_the_model():
    assert fixed_everything_fixable().live == frozenset(BY_LAYER["model"])


def test_mix_is_stable_and_order_dependent():
    assert mix("a", "b") == mix("a", "b")
    assert mix("a", "b") != mix("b", "a")
    assert 0 <= mix("a", "b") < 2 ** 32
