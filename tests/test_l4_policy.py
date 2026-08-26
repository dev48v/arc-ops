"""The config block, the two settings with no default, and the two controls."""

from __future__ import annotations

import pytest

from arc_ops.config import DEFAULT_PATH, load
from arc_ops.levels.l4_determinism import USES, ReplayPolicy
from arc_ops.levels.l4_determinism.cassette import KEY_MODES, MISS_MODES
from arc_ops.levels.l4_determinism.entropy import BY_LAYER, FIXABLE
from arc_ops.registry import build as registry_build
from arc_ops.registry import build_l4_policy


def _l4(use="record_replay", **settings):
    base = {"key": "intent_occurrence", "on_miss": "strict", "record_model": True}
    base.update(settings)
    return build_l4_policy({"l4_determinism": {"use": use, "settings": base}})


def test_the_shipped_config_builds_a_live_l4_policy():
    policy = registry_build(4, load(DEFAULT_PATH))
    assert isinstance(policy, ReplayPolicy)
    assert policy.use == "record_replay"
    assert policy.key == "intent_occurrence"
    assert policy.on_miss == "strict"
    assert policy.record_model is True
    assert policy.replaying is True


def test_the_key_has_no_default_anywhere_in_the_stack():
    """'ordinal' is perfect on the replay that recorded it and lies afterwards."""
    with pytest.raises(KeyError):
        build_l4_policy({"l4_determinism": {"use": "record_replay",
                                            "settings": {"on_miss": "strict",
                                                         "record_model": True}}})


def test_the_miss_policy_has_no_default_either():
    with pytest.raises(KeyError):
        build_l4_policy({"l4_determinism": {"use": "record_replay",
                                            "settings": {"key": "intent",
                                                         "record_model": True}}})


def test_calling_live_on_a_miss_is_a_legal_answer_but_has_to_be_chosen_out_loud():
    assert _l4(on_miss="live").on_miss == "live"
    with pytest.raises(KeyError):
        _l4(on_miss="warn")


def test_an_ordinal_key_is_selectable_because_it_is_what_people_ship():
    assert _l4(key="ordinal").key == "ordinal"
    for key in KEY_MODES:
        assert _l4(key=key).key == key
    with pytest.raises(KeyError):
        _l4(key="sha256_of_the_vibes")


def test_the_record_replay_option_requires_saying_whether_the_model_is_on_the_tape():
    with pytest.raises(KeyError):
        build_l4_policy({"l4_determinism": {"use": "record_replay",
                                            "settings": {"key": "intent",
                                                         "on_miss": "live"}}})
    # the controls do not need one, because they never write a tape
    control = build_l4_policy({"l4_determinism": {"use": "seed_only",
                                                  "settings": {"key": "intent",
                                                               "on_miss": "live"}}})
    assert control.replaying is False


def test_both_controls_still_have_to_state_the_key_they_ignore():
    """Otherwise a control row and a replaying row are two different experiments."""
    for use in ("seed_only", "none"):
        with pytest.raises(KeyError):
            build_l4_policy({"l4_determinism": {"use": use,
                                                "settings": {"on_miss": "live"}}})


def test_an_unknown_l4_implementation_is_an_error_not_a_fallback():
    with pytest.raises(KeyError):
        _l4(use="vcrpy")
    assert USES == ("record_replay", "seed_only", "none")


def test_a_run_with_no_steps_and_a_fleet_of_nothing_are_refused():
    with pytest.raises(ValueError):
        _l4(steps=0)
    with pytest.raises(ValueError):
        _l4(fleet=0)
    with pytest.raises(ValueError):
        _l4(temperature=101)


def test_an_unknown_model_is_caught_at_build_time_not_at_replay_time():
    with pytest.raises(KeyError):
        _l4(model="gpt-9")


def test_only_the_replaying_policy_has_a_tape():
    assert _l4().cassette().key_mode == "intent_occurrence"
    for use in ("seed_only", "none"):
        with pytest.raises(KeyError):
            _l4(use=use).cassette()


def test_the_control_leaves_every_source_you_own_wide_open():
    control = _l4(use="seed_only")
    assert set(control.uncovered_sources()) == set(FIXABLE)
    assert len(control.uncovered_sources()) == 8


def test_the_other_control_leaves_all_ten_open():
    assert len(_l4(use="none").uncovered_sources()) == 10


def test_a_replaying_policy_leaves_nothing_open():
    assert _l4().uncovered_sources() == ()


def test_the_seed_really_does_pin_the_model_layer():
    """It is not a straw man. The two sources it closes are exactly the model's."""
    result = _l4(use="seed_only").replay()
    assert result["model_layer_is_actually_pinned"] is True
    assert result["calls_off_the_tape"] == 0
    assert len(BY_LAYER["model"]) == 2


def test_every_use_produces_a_comparable_replay_result():
    for use in USES:
        result = _l4(use=use).replay()
        assert "reproduced" in result
        assert isinstance(result["reproduced"], bool)


def test_the_l4_policy_serialises_for_the_cli():
    d = _l4().as_dict()
    for key in ("use", "key", "on_miss", "record_model", "steps", "temperature",
                "model", "fleet", "replaying", "uncovered_sources"):
        assert key in d


def test_the_miss_modes_are_only_the_two_that_exist():
    assert MISS_MODES == ("live", "strict")


def test_the_fleet_stats_come_back_for_any_policy():
    stats = _l4(fleet=20).fleet_stats()
    assert stats["runs"] == 20
    assert 0.0 <= stats["pair_agreement"] <= 1.0
