"""The config reader, the nine specs, and the placeholders that refuse."""

from __future__ import annotations

import importlib.util
import os

import pytest

from arc_ops import __version__
from arc_ops.cli import main as cli_main
from arc_ops.config import DEFAULT_PATH, ConfigError, load, loads
from arc_ops.levels import LevelNotBuilt
from arc_ops.levels.l0_idempotency.store import (
    MemoryIdempotencyStore,
    SqliteIdempotencyStore,
    UnsafeIdempotencyStore,
)
from arc_ops.levels.l1_retry_budgets import RetryPolicy
from arc_ops.levels.l1_retry_budgets.budget import NoBudget, TokenBucketBudget
from arc_ops.levels.l2_cost_caps import CostPolicy
from arc_ops.levels.l3_approval_gates import ApprovalPolicy
from arc_ops.levels.l4_determinism import ReplayPolicy
from arc_ops.registry import (
    BUILDERS,
    LEVELS,
    build,
    build_l0_store,
    build_l1_policy,
    build_l2_policy,
    built_levels,
    spec_for,
)


def test_arc_ops_has_exactly_nine_levels_numbered_zero_to_eight():
    assert len(LEVELS) == 9
    assert [s.index for s in LEVELS] == list(range(9))
    assert len({s.slug for s in LEVELS}) == 9


def test_exactly_five_levels_are_built_today():
    assert [s.index for s in built_levels()] == [0, 1, 2, 3, 4]
    assert ApprovalPolicy is not None and ReplayPolicy is not None
    assert spec_for(0).title == "Idempotency"
    assert spec_for(1).title == "Retry budgets"
    assert spec_for(2).title == "Cost caps"
    assert spec_for(3).title == "Approval gates"
    assert spec_for(4).title == "Determinism & replay"


def test_the_placeholder_generator_refuses_to_overwrite_a_built_level():
    """Otherwise `python tools/make_placeholders.py` deletes a finished level."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "tools", "make_placeholders.py")
    spec = importlib.util.spec_from_file_location("make_placeholders", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.BUILT == frozenset(s.index for s in built_levels()), (
        "tools/make_placeholders.py BUILT and the registry disagree, so the "
        "generator would stub out a shipped level"
    )
    # and the table still documents all eight non-zero levels
    assert [row[0] for row in module.TABLE] == list(range(1, 9))


def test_every_level_declares_a_control_and_a_teaser():
    for spec in LEVELS:
        assert spec.control, "L%d has no control" % spec.index
        assert spec.teaser and spec.question


def test_no_level_strays_into_arc_rector_territory():
    """Arc Rector already owns evaluation, retrieval, embeddings, guardrails."""
    forbidden = ("evaluation", "embedding", "vector", "rerank", "retrieval", "guardrail")
    for spec in LEVELS:
        blob = (spec.title + " " + spec.question + " " + spec.teaser).lower()
        for word in forbidden:
            assert word not in blob, "L%d drifted onto Arc Rector L1: %r" % (spec.index, word)


def test_the_shipped_config_parses_and_names_all_nine_levels():
    cfg = load(DEFAULT_PATH)
    for spec in LEVELS:
        key = "l%d_%s" % (spec.index, spec.slug.replace("-", "_"))
        assert key in cfg, "config.yaml does not mention %s" % key
        assert cfg[key]["use"] in spec.options


def test_the_config_reader_handles_the_subset_it_promises():
    cfg = loads(
        "a:\n"
        "  b: 1\n"
        "  c: 2.5\n"
        "  d: true\n"
        "  e: null\n"
        "  f: [x, y]\n"
        '  g: ":memory:"\n'
        "  h: {}\n"
    )
    assert cfg["a"] == {
        "b": 1,
        "c": 2.5,
        "d": True,
        "e": None,
        "f": ["x", "y"],
        "g": ":memory:",
        "h": {},
    }


def test_the_config_reader_refuses_rather_than_guesses():
    with pytest.raises(ConfigError):
        loads("this line has no colon\n")
    with pytest.raises(ConfigError):
        loads("a:\n\tb: 1\n")


def test_the_window_has_no_default_anywhere_in_the_stack():
    with pytest.raises(KeyError):
        build_l0_store({"l0_idempotency": {"use": "memory", "settings": {}}})


def test_the_config_can_select_every_store_including_the_broken_one():
    def store(use, settings=None):
        return build_l0_store(
            {"l0_idempotency": {"use": use, "settings": dict({"window_seconds": 60}, **(settings or {}))}}
        )

    assert isinstance(store("memory"), MemoryIdempotencyStore)
    assert isinstance(store("sqlite"), SqliteIdempotencyStore)
    assert isinstance(store("unsafe"), UnsafeIdempotencyStore)
    assert store("memory").window_seconds == 60.0


def test_an_unknown_store_name_is_an_error_not_a_fallback():
    with pytest.raises(KeyError):
        build_l0_store({"l0_idempotency": {"use": "redis", "settings": {"window_seconds": 1}}})


@pytest.mark.parametrize("index", [5, 6, 7, 8])
def test_every_unbuilt_level_raises_rather_than_no_ops(index):
    with pytest.raises(LevelNotBuilt):
        build(index, load(DEFAULT_PATH))
    module = __import__(spec_for(index).module, fromlist=["SPEC", "build"])
    assert module.SPEC.built is False
    with pytest.raises(LevelNotBuilt):
        module.build()


def test_asking_for_a_tenth_level_is_an_error():
    with pytest.raises(KeyError):
        spec_for(9)


def test_the_cli_lists_levels_and_prints_the_config(capsys):
    assert cli_main(["levels"]) == 0
    out = capsys.readouterr().out
    assert out.count("[planned]") == 4 and out.count("[built]") == 5
    assert cli_main(["config"]) == 0
    out = capsys.readouterr().out
    assert "MemoryIdempotencyStore" in out
    assert "token_bucket" in out
    assert "110.0" in out and "400.0" in out
    assert "hard_abort" in out and "check_at" in out
    assert "intent_occurrence" in out and "unsorted iterations" in out


def test_the_package_declares_a_version():
    assert __version__.count(".") == 2


# --------------------------------------------------------------------- L1 wiring
def _l1(use="token_bucket", **settings):
    base = {"budget_ratio": 0.1, "jitter": "full"}
    base.update(settings)
    return build_l1_policy({"l1_retry_budgets": {"use": use, "settings": base}})


def test_the_shipped_config_builds_a_live_l1_policy():
    policy = build(1, load(DEFAULT_PATH))
    assert isinstance(policy, RetryPolicy)
    assert policy.use == "token_bucket"
    assert policy.max_retries == 3
    assert policy.budget_ratio == 0.1
    assert policy.backoff.jitter == "full"


def test_the_budget_ratio_has_no_default_anywhere_in_the_stack():
    with pytest.raises(KeyError):
        build_l1_policy({"l1_retry_budgets": {"use": "token_bucket",
                                              "settings": {"jitter": "full"}}})


def test_the_jitter_mode_has_no_default_either():
    with pytest.raises(KeyError):
        build_l1_policy({"l1_retry_budgets": {"use": "token_bucket",
                                              "settings": {"budget_ratio": 0.1}}})


def test_no_jitter_is_a_legal_answer_but_has_to_be_chosen_out_loud():
    assert _l1(jitter="none").backoff.jitter == "none"
    with pytest.raises(KeyError):
        _l1(jitter="sprinkles")


def test_the_config_can_select_the_amplification_control():
    assert isinstance(_l1(use="none").budget, NoBudget)
    assert isinstance(_l1().budget, TokenBucketBudget)


def test_an_unknown_l1_implementation_is_an_error_not_a_fallback():
    with pytest.raises(KeyError):
        _l1(use="hystrix")


def test_the_circuit_breaker_option_requires_its_threshold():
    with pytest.raises(KeyError):
        _l1(use="circuit_breaker")
    policy = _l1(use="circuit_breaker", failure_threshold=5, cooldown_ticks=7)
    assert policy.breaker is not None
    assert (policy.breaker.failure_threshold, policy.breaker.cooldown) == (5, 7)


def test_the_policy_reports_the_two_ceilings_the_level_is_about():
    policy = _l1(max_retries=3)
    assert policy.fleet_ceiling(100.0) == pytest.approx(110.0)
    assert _l1(use="none", max_retries=3).fleet_ceiling(100.0) == 400.0


def test_a_negative_per_call_limit_is_refused():
    with pytest.raises(ValueError):
        _l1(max_retries=-1)


def test_every_built_level_has_a_builder_and_no_unbuilt_one_does():
    assert set(BUILDERS) == {s.index for s in built_levels()}
    for spec in LEVELS:
        if not spec.built:
            assert spec.index not in BUILDERS


def test_the_l1_policy_serialises_for_the_cli():
    d = _l1().as_dict()
    for key in ("use", "max_retries", "backoff", "jitter", "budget", "budget_ratio"):
        assert key in d


# --------------------------------------------------------------------- L2 wiring
def _l2(use="hard_abort", **settings):
    base = {"max_cost_cents": 1200, "check_at": "call", "estimate_safety": 150}
    base.update(settings)
    return build_l2_policy({"l2_cost_caps": {"use": use, "settings": base}})


def test_the_shipped_config_builds_a_live_l2_policy():
    policy = build(2, load(DEFAULT_PATH))
    assert isinstance(policy, CostPolicy)
    assert policy.use == "hard_abort"
    assert policy.max_cost_cents == 1200
    assert policy.check_at == "call"
    assert policy.estimate_safety == 150
    assert policy.enforcing is True


def test_the_ceiling_has_no_default_anywhere_in_the_stack():
    with pytest.raises(KeyError):
        build_l2_policy({"l2_cost_caps": {"use": "hard_abort",
                                          "settings": {"check_at": "call",
                                                       "estimate_safety": 150}}})


def test_the_check_point_has_no_default_either():
    with pytest.raises(KeyError):
        build_l2_policy({"l2_cost_caps": {"use": "hard_abort",
                                          "settings": {"max_cost_cents": 100,
                                                       "estimate_safety": 150}}})


def test_checking_after_the_run_is_a_legal_answer_but_has_to_be_chosen_out_loud():
    assert _l2(check_at="run_end").check_at == "run_end"
    with pytest.raises(KeyError):
        _l2(check_at="hourly")


def test_the_hard_abort_option_requires_a_preflight_estimate_multiplier():
    with pytest.raises(KeyError):
        build_l2_policy({"l2_cost_caps": {"use": "hard_abort",
                                          "settings": {"max_cost_cents": 100,
                                                       "check_at": "call"}}})
    # the controls do not need one, because they never refuse anything
    assert build_l2_policy({"l2_cost_caps": {"use": "soft_warn",
                                             "settings": {"max_cost_cents": 100,
                                                          "check_at": "call"}}}).enforcing is False


def test_both_controls_still_have_to_state_the_ceiling_they_ignore():
    """Otherwise a control row and an enforcing row are different experiments."""
    for use in ("soft_warn", "none"):
        with pytest.raises(KeyError):
            build_l2_policy({"l2_cost_caps": {"use": use, "settings": {"check_at": "call"}}})


def test_the_config_can_select_the_unbounded_control():
    assert _l2(use="none").cap is None
    assert _l2(use="soft_warn").cap == 1200
    assert _l2(use="hard_abort").cap == 1200


def test_only_the_enforcing_policy_actually_stops_the_reference_run():
    assert _l2(use="hard_abort", max_cost_cents=250).execute().completed is False
    assert _l2(use="soft_warn", max_cost_cents=250).execute().completed is True
    assert _l2(use="none", max_cost_cents=250).execute().completed is True


def test_an_unknown_l2_implementation_is_an_error_not_a_fallback():
    with pytest.raises(KeyError):
        _l2(use="stripe_alert")


def test_a_ceiling_of_zero_is_refused_rather_than_run_nothing_silently():
    with pytest.raises(ValueError):
        _l2(max_cost_cents=0)
    with pytest.raises(ValueError):
        _l2(estimate_safety=0)
    with pytest.raises(ValueError):
        _l2(checkpoint_overhead_cents=-1)


def test_the_recovery_and_concurrency_options_are_validated_too():
    assert _l2(recovery="restart").recovery == "restart"
    assert _l2(concurrency="check_then_act").concurrency == "check_then_act"
    with pytest.raises(KeyError):
        _l2(recovery="pray")
    with pytest.raises(KeyError):
        _l2(concurrency="optimistic")


def test_the_worst_case_bill_is_the_ceiling_plus_one_indivisible_unit():
    policy = _l2(max_cost_cents=250)
    assert policy.worst_case_bill() == 650  # 250 + the 400 cent unit
    # neither control has a worst case below the whole price of the run
    assert _l2(use="soft_warn", max_cost_cents=250).worst_case_bill() == 741
    assert _l2(use="none", max_cost_cents=250).worst_case_bill() == 741


def test_the_l2_policy_serialises_for_the_cli():
    d = _l2().as_dict()
    for key in ("use", "max_cost_cents", "check_at", "estimate_safety", "recovery",
                "checkpoint_overhead_cents", "concurrency", "enforcing"):
        assert key in d
