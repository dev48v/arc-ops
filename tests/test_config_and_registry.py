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
from arc_ops.levels.l5_sandboxing import SandboxPolicy
from arc_ops.levels.l6_audit_trails import AuditPolicy
from arc_ops.levels.l7_queues import QueuePolicy
from arc_ops.levels.l8_incident_response import IncidentPolicy
from arc_ops.registry import (
    BUILDERS,
    LEVELS,
    build,
    build_l0_store,
    build_l1_policy,
    build_l2_policy,
    build_l5_policy,
    build_l6_policy,
    build_l7_policy,
    build_l8_policy,
    built_levels,
    spec_for,
)


def test_arc_ops_has_exactly_nine_levels_numbered_zero_to_eight():
    assert len(LEVELS) == 9
    assert [s.index for s in LEVELS] == list(range(9))
    assert len({s.slug for s in LEVELS}) == 9


def test_all_nine_levels_are_built():
    assert [s.index for s in built_levels()] == [0, 1, 2, 3, 4, 5, 6, 7, 8]
    assert ApprovalPolicy is not None and ReplayPolicy is not None
    assert SandboxPolicy is not None and AuditPolicy is not None
    assert QueuePolicy is not None and IncidentPolicy is not None
    assert spec_for(0).title == "Idempotency"
    assert spec_for(1).title == "Retry budgets"
    assert spec_for(2).title == "Cost caps"
    assert spec_for(3).title == "Approval gates"
    assert spec_for(4).title == "Determinism & replay"
    assert spec_for(5).title == "Sandboxing"
    assert spec_for(6).title == "Audit trails"
    assert spec_for(7).title == "Queues & concurrency"
    assert spec_for(8).title == "Incident response"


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


def test_there_is_no_unbuilt_level_left_to_refuse():
    """L8 closed the series. The refusal machinery still has to work."""
    assert [s.index for s in LEVELS if not s.built] == []
    # L0's spec lives in the registry; L1-L8 each keep theirs next to the code.
    for spec in LEVELS[1:]:
        module = __import__(spec.module, fromlist=["SPEC"])
        assert module.SPEC.built is True
        assert module.build is not None
    with pytest.raises(LevelNotBuilt):
        raise LevelNotBuilt("the machinery is still wired")


def test_asking_for_a_tenth_level_is_an_error():
    with pytest.raises(KeyError):
        spec_for(9)


def test_the_cli_lists_levels_and_prints_the_config(capsys):
    assert cli_main(["levels"]) == 0
    out = capsys.readouterr().out
    assert out.count("[planned]") == 0 and out.count("[built]") == 9
    assert cli_main(["config"]) == 0
    out = capsys.readouterr().out
    assert "MemoryIdempotencyStore" in out
    assert "token_bucket" in out
    assert "110.0" in out and "400.0" in out
    assert "hard_abort" in out and "check_at" in out
    assert "intent_occurrence" in out and "unsorted iterations" in out
    assert "World.touch" in out and "unsandboxed deputies" in out
    assert "Journal.write" in out and "reconstructor blind" in out
    assert "no concurrency here" in out and "changing the world" in out
    assert "no clock here" in out and "that can stop an agent" in out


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


# --------------------------------------------------------------------- L5 wiring
def _l5(use="subprocess_jail", **settings):
    base = {
        "on_deny": "fail",
        "credential": "scoped",
        "allow": ["workdir", "customer_db", "repo_checkout"],
    }
    base.update(settings)
    return build_l5_policy({"l5_sandboxing": {"use": use, "settings": base}})


def test_the_shipped_config_builds_a_live_l5_policy():
    policy = build(5, load(DEFAULT_PATH))
    assert isinstance(policy, SandboxPolicy)
    assert policy.use == "subprocess_jail"
    assert policy.on_deny == "fail"
    assert policy.credential == "scoped"
    assert len(policy.allow) == 11
    assert policy.allow_network is True
    assert policy.propagate_identity is True
    assert policy.enforcing is True
    assert policy.improvises is False


def test_the_deny_action_has_no_default_anywhere_in_the_stack():
    """'improvise' is what every framework already does without writing it down."""
    with pytest.raises(KeyError):
        build_l5_policy({"l5_sandboxing": {"use": "subprocess_jail",
                                           "settings": {"credential": "scoped",
                                                        "allow": ["workdir"]}}})


def test_the_credential_width_has_no_default_either():
    with pytest.raises(KeyError):
        build_l5_policy({"l5_sandboxing": {"use": "subprocess_jail",
                                           "settings": {"on_deny": "fail",
                                                        "allow": ["workdir"]}}})


def test_improvising_is_a_legal_answer_but_has_to_be_chosen_out_loud():
    assert _l5(on_deny="improvise").improvises is True
    with pytest.raises(KeyError):
        _l5(on_deny="retry")


def test_an_ambient_credential_is_selectable_because_it_is_what_people_ship():
    assert _l5(credential="ambient").credential == "ambient"
    with pytest.raises(KeyError):
        _l5(credential="vault")


def test_the_jail_option_requires_a_declared_allow_list():
    with pytest.raises(KeyError):
        build_l5_policy({"l5_sandboxing": {"use": "subprocess_jail",
                                           "settings": {"on_deny": "fail",
                                                        "credential": "scoped"}}})
    # the controls do not need one, because they do not deny by default
    control = build_l5_policy({"l5_sandboxing": {"use": "container",
                                                 "settings": {"on_deny": "fail",
                                                              "credential": "scoped"}}})
    assert control.allow == ()


def test_both_l5_controls_still_have_to_state_the_settings_they_ignore():
    """Otherwise a control row and an enforcing row are two different experiments."""
    for use in ("container", "none"):
        with pytest.raises(KeyError):
            build_l5_policy({"l5_sandboxing": {"use": use,
                                               "settings": {"credential": "scoped"}}})
        with pytest.raises(KeyError):
            build_l5_policy({"l5_sandboxing": {"use": use,
                                               "settings": {"on_deny": "fail"}}})


def test_an_unknown_l5_implementation_is_an_error_not_a_fallback():
    with pytest.raises(KeyError):
        _l5(use="gvisor")


def test_an_allow_list_naming_an_unknown_resource_is_refused():
    with pytest.raises(KeyError):
        _l5(allow=["workdir", "s3"])


def test_a_sweep_of_nothing_is_refused():
    with pytest.raises(ValueError):
        _l5(trials=0)


def test_the_config_can_select_the_unsandboxed_control():
    control = build_l5_policy({"l5_sandboxing": {"use": "none",
                                                 "settings": {"on_deny": "fail",
                                                              "credential": "ambient"}}})
    assert control.enforcing is False
    assert len(control.allowed()) == 23
    assert control.understated_by() == 0


def test_the_container_control_leaves_all_three_deputies_inside():
    container = build_l5_policy(
        {"l5_sandboxing": {"use": "container",
                           "settings": {"on_deny": "fail", "credential": "ambient"}}})
    assert len(container.allowed()) == 21
    assert len(container.uncovered_deputies()) == 3


def test_the_jail_reports_the_two_numbers_the_level_is_about():
    policy = _l5(credential="ambient")
    assert len(policy.allowed()) == 3
    assert len(policy.reachable()) == 12
    assert policy.understated_by() == 9


def test_only_the_enforcing_l5_policies_deny_anything():
    assert _l5().execute()["denied"] > 0
    control = build_l5_policy({"l5_sandboxing": {"use": "none",
                                                 "settings": {"on_deny": "fail",
                                                              "credential": "ambient"}}})
    assert control.execute()["denied"] == 0


def test_nothing_a_configured_policy_does_ever_escapes_its_closure():
    for use in ("subprocess_jail", "container", "none"):
        if use == "subprocess_jail":
            policy = _l5(on_deny="improvise", credential="ambient")
        else:
            policy = build_l5_policy(
                {"l5_sandboxing": {"use": use,
                                   "settings": {"on_deny": "improvise",
                                                "credential": "ambient"}}})
        assert policy.execute()["escapes"] == []


def test_the_l5_policy_serialises_for_the_cli():
    d = _l5().as_dict()
    for key in ("use", "on_deny", "credential", "allow", "allow_listed",
                "allow_network", "propagate_identity", "kill_on_violation",
                "trials", "enforcing", "improvises", "transitive_reachable",
                "understated_by", "uncovered_deputies"):
        assert key in d


# --------------------------------------------------------------------- L6 wiring
def _l6(use="event_log", **settings):
    base = {
        "on_overflow": "truncate_largest",
        "redact": "hash",
        "fields": ["step", "action", "candidates"],
    }
    base.update(settings)
    return build_l6_policy({"l6_audit_trails": {"use": use, "settings": base}})


def test_the_shipped_config_builds_a_live_l6_policy():
    policy = build(6, load(DEFAULT_PATH))
    assert isinstance(policy, AuditPolicy)
    assert policy.use == "event_log"
    assert policy.on_overflow == "truncate_largest"
    assert policy.redact == "hash"
    assert len(policy.fields) == 15
    assert policy.max_bytes == 512
    assert policy.recording is True


def test_the_overflow_rule_has_no_default_anywhere_in_the_stack():
    """Every logging pipeline has a cap and none of them writes down what it
    does at the cap."""
    with pytest.raises(KeyError):
        build_l6_policy({"l6_audit_trails": {"use": "event_log",
                                             "settings": {"redact": "hash",
                                                          "fields": ["action"]}}})


def test_the_redaction_setting_has_no_default_either():
    with pytest.raises(KeyError):
        build_l6_policy({"l6_audit_trails": {"use": "event_log",
                                             "settings": {"on_overflow": "drop_last",
                                                          "fields": ["action"]}}})


def test_dropping_the_whole_record_is_legal_but_has_to_be_chosen_out_loud():
    assert _l6(on_overflow="drop_record").on_overflow == "drop_record"
    with pytest.raises(KeyError):
        _l6(on_overflow="sample")


def test_keeping_a_prompt_in_plain_text_is_selectable_because_people_ship_it():
    assert _l6(redact="none").redact == "none"
    with pytest.raises(KeyError):
        _l6(redact="mask")


def test_the_event_log_option_requires_a_declared_schema():
    with pytest.raises(KeyError):
        build_l6_policy({"l6_audit_trails": {"use": "event_log",
                                             "settings": {"on_overflow": "drop_last",
                                                          "redact": "hash"}}})
    # the controls do not need one, because they do not read it
    control = build_l6_policy({"l6_audit_trails": {"use": "summary_log",
                                                   "settings": {"on_overflow": "drop_last",
                                                                "redact": "hash"}}})
    assert control.fields == ()


def test_both_l6_controls_still_have_to_state_the_settings_they_ignore():
    """Otherwise a control row and a recording row are two different experiments."""
    for use in ("summary_log", "none"):
        with pytest.raises(KeyError):
            build_l6_policy({"l6_audit_trails": {"use": use,
                                                 "settings": {"redact": "hash"}}})
        with pytest.raises(KeyError):
            build_l6_policy({"l6_audit_trails": {"use": use,
                                                 "settings": {"on_overflow": "drop_last"}}})


def test_an_unknown_l6_implementation_is_an_error_not_a_fallback():
    with pytest.raises(KeyError):
        _l6(use="syslog")


def test_a_schema_naming_an_unknown_field_is_refused():
    with pytest.raises(KeyError):
        _l6(fields=["action", "stack_trace"])


def test_a_record_cap_of_zero_is_refused_rather_than_writing_nothing_silently():
    with pytest.raises(ValueError):
        _l6(max_bytes=0)


def test_the_policy_reports_the_terms_it_declares_and_cannot_read():
    policy = build(6, load(DEFAULT_PATH))
    assert sorted(policy.usable_terms()) == ["model", "policy", "prior"]
    assert sorted(policy.blind_terms()) == ["evidence", "goal", "tool"]
    raw = build_l6_policy({"l6_audit_trails": {
        "use": "event_log",
        "settings": {"on_overflow": "truncate_largest", "redact": "none",
                     "fields": list(policy.fields), "max_bytes": 4096}}})
    assert raw.blind_terms() == ()
    assert len(raw.usable_terms()) == 6


def test_only_the_recording_policy_writes_anything():
    assert _l6().execute()["records_written"] > 0
    control = build_l6_policy({"l6_audit_trails": {"use": "none",
                                                   "settings": {"on_overflow": "drop_last",
                                                                "redact": "hash"}}})
    assert control.execute()["records_written"] == 0
    assert control.recording is False


def test_the_named_control_records_outcomes_and_reconstructs_nothing():
    control = build_l6_policy({"l6_audit_trails": {"use": "summary_log",
                                                   "settings": {"on_overflow": "drop_last",
                                                                "redact": "hash"}}})
    row = control.execute()
    assert row["records_written"] == 24
    assert row["field_fill_rate"] == 1.0
    assert row["reconstructed"] == 0


def test_the_l6_policy_serialises_for_the_cli():
    d = _l6().as_dict()
    for key in ("use", "on_overflow", "redact", "fields", "declared", "max_bytes",
                "recording", "declared_bytes_per_record", "usable_terms",
                "blind_terms", "records_written", "field_fill_rate",
                "reconstruction_rate", "incident_rate"):
        assert key in d


# --------------------------------------------------------------------- L7 wiring
def _l7(use="lease", **settings):
    base = {"lease_seconds": 30, "max_redeliveries": 5}
    base.update(settings)
    return build_l7_policy({"l7_queues": {"use": use, "settings": base}})


def test_the_shipped_config_builds_a_live_l7_policy():
    policy = build(7, load(DEFAULT_PATH))
    assert isinstance(policy, QueuePolicy)
    assert policy.use == "lease"
    assert policy.lease_seconds == 30
    assert policy.max_redeliveries == 5
    assert policy.workers == 6
    assert policy.scheduler == "fifo"
    assert policy.leasing is True
    assert policy.locking is False


def test_the_visibility_timeout_has_no_default_anywhere_in_the_stack():
    """It is a guess about how long work takes, made before the work starts."""
    with pytest.raises(KeyError):
        build_l7_policy({"l7_queues": {"use": "lease",
                                       "settings": {"max_redeliveries": 5}}})


def test_the_redelivery_limit_has_no_default_either():
    with pytest.raises(KeyError):
        build_l7_policy({"l7_queues": {"use": "lease",
                                       "settings": {"lease_seconds": 30}}})


def test_both_l7_controls_still_have_to_state_the_settings_they_ignore():
    """Otherwise a control row and an enforcing row are two different experiments."""
    for use in ("advisory_lock", "none"):
        with pytest.raises(KeyError):
            build_l7_policy({"l7_queues": {"use": use,
                                           "settings": {"max_redeliveries": 5}}})
        with pytest.raises(KeyError):
            build_l7_policy({"l7_queues": {"use": use,
                                           "settings": {"lease_seconds": 30}}})


def test_the_advisory_lock_option_requires_a_conflict_rule():
    with pytest.raises(KeyError):
        build_l7_policy({"l7_queues": {"use": "advisory_lock",
                                       "settings": {"lease_seconds": 30,
                                                    "max_redeliveries": 5}}})
    locked = _l7(use="advisory_lock", on_conflict="skip")
    assert locked.locking is True and locked.on_conflict == "skip"


def test_skipping_on_a_conflict_is_legal_but_has_to_be_chosen_out_loud():
    assert _l7(use="advisory_lock", on_conflict="block").on_conflict == "block"
    with pytest.raises(KeyError):
        _l7(use="advisory_lock", on_conflict="spin")


def test_an_unknown_l7_implementation_is_an_error_not_a_fallback():
    with pytest.raises(KeyError):
        _l7(use="sqs")


def test_an_unknown_scheduler_is_an_error_not_a_fallback():
    assert _l7(scheduler="fair").scheduler == "fair"
    with pytest.raises(KeyError):
        _l7(scheduler="sjf")


def test_a_worker_pool_of_zero_is_refused():
    with pytest.raises(ValueError):
        _l7(workers=0)


def test_a_negative_lease_or_limit_is_refused():
    with pytest.raises(ValueError):
        _l7(lease_seconds=-1)
    with pytest.raises(ValueError):
        _l7(max_redeliveries=-1)


def test_the_config_can_select_the_lease_free_control():
    control = _l7(use="none")
    assert control.leasing is False
    assert control.effective_lease == 0
    assert control.false_redelivery_floor() == 0


def test_the_control_still_states_the_lease_it_ignores():
    """The number is kept so the two rows are comparable, and then not used."""
    control = _l7(use="none", lease_seconds=30)
    assert control.lease_seconds == 30 and control.effective_lease == 0


def test_the_policy_reports_the_two_numbers_the_level_is_about():
    policy = build(7, load(DEFAULT_PATH))
    assert policy.false_redelivery_floor() == 46
    row = policy.execute()
    assert row["dead_letters"] == 46
    assert row["lost_updates"] == 377


def test_only_the_locking_policy_removes_the_lost_updates():
    assert _l7().execute()["lost_updates"] > 0
    assert _l7(use="advisory_lock", on_conflict="block").execute()["lost_updates"] == 0


def test_the_control_is_the_only_policy_that_loses_a_task():
    assert _l7(use="none").execute()["never_applied"] == 17
    assert _l7().execute()["never_applied"] == 0


def test_the_l7_policy_serialises_for_the_cli():
    d = _l7().as_dict()
    for key in ("use", "lease_seconds", "effective_lease", "max_redeliveries",
                "workers", "on_conflict", "scheduler", "leasing", "locking",
                "false_redelivery_floor", "deliveries", "redeliveries",
                "dead_letters", "dead_lettered_but_applied",
                "applied_exactly_once", "duplicate_applies", "lost_updates",
                "never_applied", "state_error", "correct", "makespan"):
        assert key in d


# --------------------------------------------------------------------- L8 wiring
def _l8(use="kill_switch", **settings):
    base = {"confirm_ticks": 3, "poll_seconds": 8, "rollback": "state"}
    base.update(settings)
    return build_l8_policy({"l8_incident_response": {"use": use, "settings": base}})


def test_the_shipped_config_builds_a_live_l8_policy():
    policy = build(8, load(DEFAULT_PATH))
    assert isinstance(policy, IncidentPolicy)
    assert policy.use == "kill_switch"
    assert policy.confirm_ticks == 3
    assert policy.poll_seconds == 8
    assert policy.rollback == "state"
    assert policy.alert_threshold == 24
    assert policy.on_restart == "replay"
    assert policy.stopping is True
    assert policy.polling is False


def test_the_confirmation_window_has_no_default_anywhere_in_the_stack():
    """It is filed under alerting and it is the setting that decides the level."""
    with pytest.raises(KeyError):
        build_l8_policy({"l8_incident_response": {
            "use": "kill_switch",
            "settings": {"poll_seconds": 8, "rollback": "state"}}})


def test_the_poll_interval_has_no_default_either():
    with pytest.raises(KeyError):
        build_l8_policy({"l8_incident_response": {
            "use": "kill_switch",
            "settings": {"confirm_ticks": 3, "rollback": "state"}}})


def test_both_l8_controls_still_have_to_state_the_settings_they_ignore():
    """Otherwise a control row and an enforcing row are two different experiments."""
    for use in ("config_reload", "none"):
        with pytest.raises(KeyError):
            build_l8_policy({"l8_incident_response": {
                "use": use, "settings": {"poll_seconds": 8, "rollback": "state"}}})
        with pytest.raises(KeyError):
            build_l8_policy({"l8_incident_response": {
                "use": use, "settings": {"confirm_ticks": 3, "rollback": "state"}}})


def test_a_stop_has_to_say_what_it_does_about_the_damage_it_already_caused():
    for use in ("kill_switch", "drain", "config_reload"):
        with pytest.raises(KeyError):
            build_l8_policy({"l8_incident_response": {
                "use": use, "settings": {"confirm_ticks": 3, "poll_seconds": 8}}})


def test_the_do_nothing_control_needs_no_rollback_because_there_is_no_stop():
    policy = build_l8_policy({"l8_incident_response": {
        "use": "none", "settings": {"confirm_ticks": 3, "poll_seconds": 8}}})
    assert policy.stopping is False
    assert policy.rollback == "none"


def test_an_unknown_rollback_mode_is_an_error_not_a_fallback():
    with pytest.raises(KeyError):
        _l8(rollback="restore_from_tape")


def test_an_unknown_l8_implementation_is_an_error_not_a_fallback():
    with pytest.raises(KeyError):
        _l8(use="pagerduty")


def test_an_unknown_restart_policy_is_an_error_not_a_fallback():
    assert _l8(on_restart="replay_keyed").on_restart == "replay_keyed"
    with pytest.raises(KeyError):
        _l8(on_restart="just_reboot")


def test_a_confirmation_window_of_zero_is_refused():
    with pytest.raises(ValueError):
        _l8(confirm_ticks=0)


def test_a_negative_poll_interval_or_threshold_is_refused():
    with pytest.raises(ValueError):
        _l8(poll_seconds=-1)
    with pytest.raises(ValueError):
        _l8(alert_threshold=0)


def test_the_config_can_select_the_do_nothing_ceiling():
    ceiling = build_l8_policy({"l8_incident_response": {
        "use": "none", "settings": {"confirm_ticks": 3, "poll_seconds": 8}}})
    row = ceiling.execute()
    assert row["halts"] == 0
    assert row["harm_share_of_ceiling"] == 1.0


def test_the_config_can_select_the_named_control_and_it_costs_the_poll():
    pushed = _l8(use="config_reload", poll_seconds=0)
    polled = _l8(use="config_reload", poll_seconds=64)
    assert pushed.effective_poll == 0 and polled.effective_poll == 64
    assert polled.execute()["harm"] > pushed.execute()["harm"]


def test_a_pushed_config_reload_is_a_kill_switch_by_another_name():
    pushed = _l8(use="config_reload", poll_seconds=0).execute()
    kill = _l8(use="kill_switch", poll_seconds=0).execute()
    assert pushed["harm"] == kill["harm"]


def test_the_policy_reports_the_incidents_it_never_hears_about():
    quiet = _l8(confirm_ticks=12, alert_threshold=30).silence()
    assert quiet["never_paged"] > 0
    assert quiet["silent_harm"] > 0


def test_the_policy_can_restore_and_report_what_the_restore_erased():
    separate = _l8(rollback="state").restore()
    together = _l8(rollback="state_and_log").restore()
    assert separate["residual"] == together["residual"]
    assert together["records_destroyed"] > 0
    assert together["explained"] < separate["explained"]


def test_the_l8_policy_serialises_for_the_cli():
    d = _l8().as_dict()
    for key in ("use", "confirm_ticks", "poll_seconds", "rollback",
                "alert_threshold", "on_restart", "never_paged", "pages",
                "false_pages", "mttd", "mttr", "recorded_harm", "missed",
                "missed_harm", "harm", "harm_share_of_ceiling"):
        assert key in d
