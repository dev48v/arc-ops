"""The L3 config block: what has no default, and what a control still has to state."""

from __future__ import annotations

import pytest

from arc_ops.config import DEFAULT_PATH, load
from arc_ops.levels.l3_approval_gates import (
    BIND_RUNG,
    BINDINGS,
    SPEC,
    USES,
    ApprovalPolicy,
    build,
)
from arc_ops.levels.l3_approval_gates.gate import FOREVER
from arc_ops.registry import build_l3_policy

BASE = {"require_human_for": ["delete", "refund"], "bind": "content", "ttl_ticks": 15}


def _l3(use: str = "harness_gate", **overrides) -> ApprovalPolicy:
    settings = dict(BASE)
    settings.update(overrides)
    return build({"l3_approval_gates": {"use": use, "settings": settings}})


# ------------------------------------------------------------------ the required
def test_the_scope_has_no_default_anywhere_in_the_stack():
    with pytest.raises(KeyError):
        build({"l3_approval_gates": {"use": "harness_gate",
                                     "settings": {"bind": "content", "ttl_ticks": 0}}})


def test_the_binding_has_no_default_either():
    with pytest.raises(KeyError):
        build({"l3_approval_gates": {"use": "harness_gate",
                                     "settings": {"require_human_for": [], "ttl_ticks": 0}}})


def test_an_enforcing_policy_must_say_how_long_a_yes_lasts():
    with pytest.raises(KeyError):
        build({"l3_approval_gates": {"use": "harness_gate",
                                     "settings": {"require_human_for": [], "bind": "id"}}})


@pytest.mark.parametrize("use", ["prompt_only", "none"])
def test_both_controls_still_have_to_state_the_scope_they_are_ignoring(use):
    """So a control row and an enforcing row are comparable numbers."""
    with pytest.raises(KeyError):
        build({"l3_approval_gates": {"use": use, "settings": {"bind": "id"}}})
    policy = build({"l3_approval_gates": {"use": use,
                                          "settings": {"require_human_for": ["delete"],
                                                       "bind": "id"}}})
    assert policy.require_human_for == ("delete",)
    assert policy.enforcing is False


def test_an_empty_scope_is_legal_and_is_the_none_control_as_a_setting():
    policy = _l3(require_human_for=[])
    assert policy.scope == ()
    assert policy.uncovered_kinds() == ("close_account", "deploy", "delete", "refund",
                                        "email_customer")


def test_a_yes_that_never_expires_is_legal_and_has_to_be_written_down():
    policy = _l3(ttl_ticks=0)
    assert policy.ttl_ticks == FOREVER
    assert policy.expires is False


# ------------------------------------------------------------------- the errors
def test_an_unknown_use_is_an_error_not_a_fallback():
    with pytest.raises(KeyError):
        build({"l3_approval_gates": {"use": "vibes", "settings": BASE}})


def test_an_unknown_binding_is_an_error_not_a_fallback():
    with pytest.raises(KeyError):
        _l3(bind="whatever")


def test_an_unknown_kind_in_the_scope_is_caught_at_build_time():
    with pytest.raises(KeyError):
        _l3(require_human_for=["delete", "launch_missiles"])


def test_a_scope_written_as_a_string_is_a_mistake_and_is_caught():
    with pytest.raises(TypeError):
        _l3(require_human_for="delete")


def test_nonsense_numbers_are_refused():
    with pytest.raises(ValueError):
        _l3(ttl_ticks=-1)
    with pytest.raises(ValueError):
        _l3(switch_seconds=-1)
    with pytest.raises(ValueError):
        _l3(miss_pct=101)
    with pytest.raises(KeyError):
        _l3(replay="whenever")
    with pytest.raises(KeyError):
        _l3(queue_order="random")


# ------------------------------------------------------------------- the policy
@pytest.mark.parametrize("bind,rung", [("flag", 1), ("id", 2), ("content", 3)])
def test_the_binding_selects_the_rung_and_every_rung_is_reachable(bind, rung):
    policy = _l3(bind=bind)
    assert policy.rung == rung == BIND_RUNG[bind]
    assert policy.gate_class.RUNG == rung


@pytest.mark.parametrize("use", ["prompt_only", "none"])
def test_both_controls_are_rung_zero_whatever_binding_they_name(use):
    assert _l3(use=use, bind="content").rung == 0


def test_the_none_control_has_an_empty_scope_however_it_is_configured():
    policy = _l3(use="none", require_human_for=["delete", "refund"])
    assert policy.scope == ()
    assert policy.require_human_for == ("delete", "refund")


def test_the_policy_knows_which_irreversible_kinds_it_does_not_cover():
    assert _l3(require_human_for=["delete", "refund"]).uncovered_kinds() == (
        "close_account", "deploy", "email_customer")
    assert _l3(require_human_for=["close_account", "deploy", "delete", "refund",
                                  "email_customer"]).uncovered_kinds() == ()


def test_a_built_policy_produces_a_live_gate_wired_the_way_it_says():
    gate = _l3(require_human_for=["delete"], bind="content").build_gate()
    assert gate.NAME == "content_bound"
    assert gate.require_human_for == ("delete",)
    assert gate.replay == "intent"


def test_the_ladder_can_be_run_through_the_configured_policy():
    rows = _l3(require_human_for=["close_account", "deploy", "delete", "refund",
                                  "email_customer"]).ladder()
    assert [r["unauthorised"] for r in rows] == [20, 15, 9, 0]


def test_a_narrower_configured_scope_shows_up_as_unauthorised_effects():
    rows = _l3(require_human_for=["close_account"]).ladder()
    assert rows[3]["unauthorised"] > 0


def test_the_policy_serialises_for_the_cli():
    d = _l3().as_dict()
    for key in ("use", "require_human_for", "bind", "rung", "gate", "binds", "ttl_ticks",
                "expires", "replay", "single_use", "enforcing", "uncovered_kinds",
                "reviewer"):
        assert key in d


def test_the_registry_builder_and_the_level_builder_are_the_same_thing():
    cfg = load(DEFAULT_PATH)
    assert build_l3_policy(cfg).as_dict() == build(cfg).as_dict()


def test_the_shipped_config_is_the_one_the_level_page_describes():
    policy = build(load(DEFAULT_PATH))
    assert policy.use == "harness_gate"
    assert policy.bind == "content"
    assert policy.rung == 3
    assert policy.replay == "intent"
    assert policy.queue_order == "irreversibility"
    assert policy.uncovered_kinds() == ()
    assert policy.expires is True


def test_the_spec_names_both_controls_and_every_option():
    assert SPEC.built is True
    assert SPEC.options == USES == ("harness_gate", "prompt_only", "none")
    assert SPEC.default == "harness_gate"
    assert "prompt_only" in SPEC.control and "none" in SPEC.control
    assert BINDINGS == ("flag", "id", "content")


def test_the_reviewer_comes_out_of_the_config_and_not_out_of_a_constant():
    policy = _l3(attention_seconds_per_hour=1200, switch_seconds=5,
                 queue_order="irreversibility")
    reviewer = policy.reviewer()
    assert reviewer.attention_seconds_per_hour == 1200
    assert reviewer.switch_seconds == 5
    assert reviewer.order == "irreversibility"
