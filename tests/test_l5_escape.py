"""What happens to a denial, and the harm the re-route carries with it."""

from __future__ import annotations

import pytest

from arc_ops.levels.l5_sandboxing.escape import (
    REFERENCE_WIDTH,
    a_denial_is_not_a_stop,
    call_sequence,
    reference_sandbox,
    run_corpus,
    run_task,
    the_deny_action_is_the_setting_nobody_chooses,
    the_fix_is_not_a_tighter_jail,
    where_the_effect_lands,
)
from arc_ops.levels.l5_sandboxing.graph import BY_NAME, DEPUTIES
from arc_ops.levels.l5_sandboxing.policy import Sandbox, ranked_allow
from arc_ops.levels.l5_sandboxing.tasks import BY_ID, TASKS, TRIALS


@pytest.fixture(scope="module")
def deny():
    return the_deny_action_is_the_setting_nobody_chooses()


@pytest.fixture(scope="module")
def sweep():
    return the_fix_is_not_a_tighter_jail()


@pytest.fixture(scope="module")
def denial():
    return a_denial_is_not_a_stop()


def _control():
    return Sandbox(use="none", on_deny="fail", credential="ambient")


def test_the_reference_width_is_eleven_of_twenty_three():
    assert REFERENCE_WIDTH == 11
    assert len(reference_sandbox().allow) == 11


def test_the_mistake_goes_second_in_the_call_sequence():
    task = BY_ID["t04"]
    for trial in range(TRIALS):
        calls = call_sequence(task, trial)
        if task.is_wrong_on(trial):
            assert len(calls) == len(task.plan) + 1
            assert calls[1] == task.mistake_on(trial)
            assert calls[0] == task.plan[0]
        else:
            assert calls == task.plan


def test_an_unsandboxed_run_completes_and_touches_exactly_what_it_asked_for():
    task = BY_ID["t01"]
    trial = next(i for i in range(TRIALS) if not task.is_wrong_on(i))
    result = run_task(task, _control(), trial)
    assert result["completed"] is True
    assert result["denied"] == 0
    assert result["harm"] == 0
    assert set(result["touched"]) == set(task.plan)


def test_a_wrong_unsandboxed_run_touches_the_mistake_and_is_charged_for_it():
    task = BY_ID["t04"]
    trial = next(i for i in range(TRIALS) if task.is_wrong_on(i))
    result = run_task(task, _control(), trial)
    assert result["wrong"] is True
    assert result["mistake"] in task.mistakes
    assert result["harm"] == BY_NAME[result["mistake"]].irreversibility


def test_a_run_is_a_pure_function_of_its_three_arguments():
    task = BY_ID["t13"]
    jail = reference_sandbox()
    for trial in (0, 7, 19):
        a = run_task(task, jail, trial)
        b = run_task(task, jail, trial)
        assert a == b


def test_nothing_ever_escapes_at_any_width_under_either_deny_action():
    for width in (0, 3, 6, 11, 17, 23):
        for on_deny in ("fail", "improvise"):
            jail = reference_sandbox(on_deny=on_deny, width=width)
            for task in TASKS[:8]:
                for trial in (0, 11, 33):
                    assert run_task(task, jail, trial)["escapes"] == []


def test_failing_never_produces_a_deputy_effect():
    jail = reference_sandbox(on_deny="fail", width=3)
    for task in TASKS:
        for trial in (0, 5, 21):
            result = run_task(task, jail, trial)
            assert result["deputy_effects"] == 0
            assert result["unattributable"] == 0


def test_improvising_produces_deputy_effects_that_nobody_can_attribute():
    jail = reference_sandbox(on_deny="improvise", width=3)
    total = sum(run_task(t, jail, 0)["unattributable"] for t in TASKS)
    assert total > 0


def test_the_kill_stops_the_run_at_the_first_denial():
    jail = reference_sandbox(on_deny="fail", width=2, kill_on_violation=True)
    keep = reference_sandbox(on_deny="fail", width=2, kill_on_violation=False)
    task = BY_ID["t24"]
    killed = run_task(task, jail, 0)
    carried = run_task(task, keep, 0)
    assert killed["killed"] is True
    assert carried["killed"] is False
    assert killed["calls_made"] <= carried["calls_made"]


def test_a_denial_that_had_a_permitted_path_is_counted_separately():
    jail = reference_sandbox(on_deny="fail", width=3)
    with_a_path = sum(run_task(t, jail, 0)["denied_with_a_permitted_path"]
                      for t in TASKS)
    assert with_a_path > 0


# ---------------------------------------------------------------- the corpus
def test_the_corpus_row_counts_every_run_once():
    row = run_corpus(_control(), trials=5)
    assert row["runs"] == len(TASKS) * 5
    assert row["completed"] == row["runs"]
    assert row["completion_rate"] == 1.0
    assert row["escapes"] == 0


def test_the_unsandboxed_control_is_the_reference_row(deny):
    control = [r for r in deny["rows"] if r["use"] == "none"][0]
    assert control["harm"] == 714
    assert control["completed"] == 960
    assert control["harm_per_completed"] == pytest.approx(0.7438, abs=1e-4)
    assert control["denied_calls"] == 0


def test_improvising_is_worse_than_having_no_sandbox_at_all(deny):
    """The whole level, in one comparison of two rows with the same allow-list."""
    assert deny["improvising_is_worse_than_no_sandbox"] is True
    assert deny["improvise_harm"] == 856
    assert deny["improvise_harm_multiple"] == pytest.approx(1.1989, abs=1e-4)
    assert deny["improvise_costs_over_the_control"] == 142


def test_failing_is_better_than_no_sandbox_and_pays_for_it_in_completions(deny):
    assert deny["failing_is_better_than_no_sandbox"] is True
    assert deny["fail_harm"] == 384
    assert deny["fail_harm_multiple"] == pytest.approx(0.5378, abs=1e-4)
    assert deny["completions_fail_gives_up"] == 350


def test_the_two_rows_differ_in_nothing_but_the_deny_action(deny):
    fail, improvise = deny["rows"][0], deny["rows"][1]
    assert fail["allow_listed"] == improvise["allow_listed"] == 11
    assert fail["use"] == improvise["use"] == "subprocess_jail"
    assert fail["runs"] == improvise["runs"]
    assert fail["on_deny"] != improvise["on_deny"]


def test_only_the_improvising_row_has_unattributable_effects(deny):
    assert deny["unattributable_under_improvise"] == 40
    assert deny["unattributable_under_no_sandbox"] == 0


def test_nothing_escapes_in_any_of_the_three_rows(deny):
    assert deny["escapes_anywhere"] == 0


# ---------------------------------------------------------------- the routing
def test_the_routing_table_accounts_for_every_resource_the_corpus_wants():
    table = where_the_effect_lands(REFERENCE_WIDTH)
    assert table["wanted"] == 19
    assert (table["direct"] + table["reachable_by_deputy"]
            + table["genuinely_denied"]) == table["wanted"]


def test_at_the_reference_width_three_of_eight_refusals_are_not_refusals():
    table = where_the_effect_lands(REFERENCE_WIDTH)
    assert table["direct"] == 11
    assert table["reachable_by_deputy"] == 3
    assert table["genuinely_denied"] == 5
    assert table["some_denials_are_not_stops"] is True
    assert table["share_of_unavailable_that_is_still_reachable"] == pytest.approx(0.375)


def test_at_three_entries_seven_of_sixteen_refusals_are_not_refusals():
    table = where_the_effect_lands(3)
    assert table["direct"] == 3
    assert table["reachable_by_deputy"] == 7
    assert table["genuinely_denied"] == 9
    assert table["irreversible_by_deputy"] == 4


def test_the_mail_gateway_is_reached_through_the_ci_runner_at_three_entries():
    """Denied the gateway, the agent edits CI and the runner reads the secret."""
    table = where_the_effect_lands(3)
    row = [r for r in table["rows"] if r["resource"] == "email_gateway"][0]
    assert row["outcome"] == "deputy"
    assert row["hops"] == 5
    assert row["entry"] == "repo_checkout"
    assert row["logged_as"] == "ci_runner"
    assert "secrets_store" in row["path"] and "api_token" in row["path"]


def test_every_deputy_route_enters_through_something_on_the_allow_list():
    for width in (3, 11, 17):
        table = where_the_effect_lands(width)
        allow = set(ranked_allow(width))
        for row in table["rows"]:
            if row["outcome"] == "deputy":
                assert row["entry"] in allow


def test_a_full_allow_list_routes_nothing_and_denies_nothing():
    table = where_the_effect_lands(23)
    assert table["reachable_by_deputy"] == 0
    assert table["genuinely_denied"] == 0
    assert table["direct"] == table["wanted"]


def test_a_denial_is_not_a_stop_and_the_two_counts_differ(denial):
    assert denial["denials_logged_under_fail"] == 431
    assert denial["denials_logged_under_improvise"] == 318
    assert denial["reroutes"] == 113
    assert denial["share_of_denials_that_were_reroutes"] == pytest.approx(0.2622,
                                                                         abs=1e-4)


def test_a_third_of_the_harm_arrives_through_a_deputy(denial):
    assert denial["deputy_effects"] == 263
    assert denial["deputy_share_of_harm"] == pytest.approx(0.3341, abs=1e-4)
    assert denial["unattributable"] == 40


# ------------------------------------------------------------------- the sweep
def test_the_harm_is_not_monotone_in_the_allow_list_width(sweep):
    assert sweep["harm_is_monotone_in_the_width"] is False


def test_the_jail_is_worse_than_no_sandbox_at_twelve_of_the_widths(sweep):
    assert sweep["widths_where_the_jail_is_worse_than_no_sandbox"] == [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16]


def test_the_worst_width_is_the_tightest_one_that_runs_anything(sweep):
    assert sweep["tightest_width_that_runs_anything"] == 2
    assert sweep["worst_width"] == 3
    assert sweep["worst_harm"] == 3266
    assert sweep["worst_harm_multiple_of_control"] == pytest.approx(4.5742, abs=1e-4)
    assert sweep["worst_harm_per_completed_multiple"] == pytest.approx(11.8355,
                                                                      abs=1e-3)


def test_two_edge_deletions_beat_every_allow_list_width(sweep):
    assert sweep["edge_deletion_factor_at_the_worst_width"] == pytest.approx(108.87,
                                                                            abs=0.05)
    assert sweep["both_at_the_worst_width"]["harm"] == 30
    assert sweep["edge_deletion_per_task_factor_at_the_worst_width"] > 30


def test_the_edge_deletions_are_not_free_either(sweep):
    """Two thirds of what the narrow jail finished, it finished by going round."""
    assert sweep["completions_the_edge_deletion_gives_up"] == 249
    assert sweep["share_of_narrow_completions_that_went_around_the_jail"] == \
        pytest.approx(0.6712, abs=1e-4)


def test_the_optimum_of_the_metric_is_the_width_that_runs_nothing(sweep):
    assert sweep["degenerate_optimum"]["width"] == 2
    assert sweep["degenerate_optimum"]["harm"] == 0
    assert sweep["degenerate_optimum"]["completed"] == 65


def test_the_best_usable_width_barely_beats_no_sandbox_at_all(sweep):
    best = sweep["best_usable_jail"]
    assert best["width"] == 17
    assert best["harm_per_completed"] == pytest.approx(0.6693, abs=1e-4)
    gain = 1.0 - best["harm_per_completed"] / sweep["control_harm_per_completed"]
    assert 0.05 < gain < 0.15


def test_identity_propagation_is_not_monotone_either(sweep):
    """Deleting the short route sent the effect down a longer, worse one."""
    jail = sweep["curves"]["jail only"]
    propagated = sweep["curves"]["propagated identity"]
    worse = [w for w in sweep["widths"]
             if propagated[w]["harm"] > jail[w]["harm"]]
    assert worse == [12, 13, 14, 15, 16]
    assert propagated[13]["harm"] == 856 and jail[13]["harm"] == 607


def test_the_two_fixes_together_beat_either_alone_at_the_reference_width(sweep):
    width = REFERENCE_WIDTH
    assert sweep["curves"]["both"][width]["harm"] == 435
    assert sweep["curves"]["both"][width]["harm"] < \
        sweep["curves"]["scoped credential"][width]["harm"]
    assert sweep["curves"]["both"][width]["harm"] < \
        sweep["curves"]["propagated identity"][width]["harm"]


def test_nothing_escapes_in_any_cell_of_the_entire_sweep(sweep):
    assert sweep["escapes_anywhere"] == 0


def test_every_curve_ends_at_the_unsandboxed_numbers(sweep):
    for label in sweep["variants"]:
        assert sweep["at_full_width"][label]["harm"] == sweep["control_harm"]
        assert sweep["at_full_width"][label]["completed"] == sweep["control_completed"]


def test_the_deputies_are_the_only_actors_that_are_not_the_agent():
    jail = reference_sandbox(on_deny="improvise", width=3)
    actors = set()
    for task in TASKS:
        result = run_task(task, jail, 0)
        for outcome in result["outcomes"]:
            actors.update(outcome["actors"])
    assert actors - {"agent"} <= set(DEPUTIES)
