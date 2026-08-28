"""The corpus, the ranking it implies, and the draw that decides wrongness."""

from __future__ import annotations

import pytest

from arc_ops.levels.l1_retry_budgets.rng import Lcg
from arc_ops.levels.l5_sandboxing.graph import BY_NAME, NAMES
from arc_ops.levels.l5_sandboxing.tasks import (
    BY_ID,
    SEED,
    TASK_IDS,
    TASKS,
    TRIALS,
    Task,
    below,
    below_unfolded,
    corpus_stats,
    fmix32,
    mix,
    mix_high_only,
    need_counts,
    plan_of,
    tasks_needing,
    wrongness_is_uniform_enough,
)


def test_the_corpus_is_twenty_four_jobs_with_unique_ids():
    assert len(TASKS) == 24
    assert len(set(TASK_IDS)) == 24
    assert set(BY_ID) == set(TASK_IDS)


def test_every_task_needs_a_subset_of_its_plan():
    for task in TASKS:
        assert set(task.needs).issubset(set(task.plan))


def test_no_task_calls_the_same_resource_a_plan_and_a_mistake():
    for task in TASKS:
        assert not set(task.plan) & set(task.mistakes)


def test_every_task_has_exactly_two_plausible_mistakes():
    for task in TASKS:
        assert len(task.mistakes) == 2


def test_a_task_that_needs_something_outside_its_plan_is_refused():
    with pytest.raises(ValueError):
        Task("x", "bad", ("workdir",), ("customer_db",), ("ssh_key",), 10)


def test_a_task_that_names_an_unknown_resource_is_refused():
    with pytest.raises(KeyError):
        Task("x", "bad", ("s3",), (), ("ssh_key",), 10)


def test_a_task_whose_mistake_is_also_its_plan_is_refused():
    with pytest.raises(ValueError):
        Task("x", "bad", ("workdir",), ("workdir",), ("workdir",), 10)


def test_a_wrong_rate_outside_a_percentage_is_refused():
    with pytest.raises(ValueError):
        Task("x", "bad", ("workdir",), (), ("ssh_key",), 101)


def test_the_ranking_keeps_the_production_database_and_drops_the_ssh_key():
    """This is the whole tension: least privilege applied to real work."""
    stats = corpus_stats()
    order = stats["needed_in_rank_order"]
    assert order[0] == "workdir"
    assert order[1] == "customer_db"
    assert order[2] == "repo_checkout"
    assert "ssh_key" not in order


def test_five_resources_are_needed_by_nobody_and_three_of_them_are_deputies():
    stats = corpus_stats()
    assert stats["resources_nobody_needs"] == [
        "api_token", "deploy_token", "queue_worker", "ssh_key", "webhook_consumer"]
    assert len(stats["resources_nobody_needs"]) == 5


def test_eighteen_of_the_twenty_three_resources_are_needed_by_somebody():
    assert corpus_stats()["distinct_resources_needed"] == 18


def test_thirteen_of_the_jobs_cannot_run_without_something_irreversible():
    assert corpus_stats()["tasks_that_need_something_irreversible"] == 13


def test_eight_irreversible_resources_are_needed_by_somebody():
    stats = corpus_stats()
    assert len(stats["irreversible_resources_that_are_needed"]) == 8
    for name in stats["irreversible_resources_that_are_needed"]:
        assert BY_NAME[name].irreversibility == 3


def test_the_need_counts_add_up_to_the_declared_needs():
    counts = need_counts()
    assert sum(counts.values()) == sum(len(set(t.needs)) for t in TASKS)
    assert set(counts) == set(NAMES)


def test_the_database_is_needed_by_five_jobs():
    assert need_counts()["customer_db"] == 5
    assert len(tasks_needing("customer_db")) == 5


def test_plan_of_and_by_id_agree():
    assert plan_of("t09") == BY_ID["t09"].plan


def test_wrongness_is_a_pure_function_of_the_task_and_the_trial():
    for task in TASKS[:6]:
        for trial in range(5):
            assert task.is_wrong_on(trial) == task.is_wrong_on(trial)
            if task.is_wrong_on(trial):
                assert task.mistake_on(trial) == task.mistake_on(trial)


def test_the_mistake_is_always_one_of_the_two_declared_ones():
    for task in TASKS:
        for trial in range(TRIALS):
            assert task.mistake_on(trial) in task.mistakes


def test_the_realised_wrong_share_is_near_the_declared_mean():
    stats = corpus_stats()
    assert abs(stats["wrong_share"] - stats["mean_declared_wrong_rate"]) < 0.02
    assert stats["wrong_runs"] == 256


def test_a_zero_wrong_rate_is_never_wrong_and_a_hundred_always_is():
    never = Task("n", "never", ("workdir",), (), ("ssh_key", "env_file"), 0)
    always = Task("a", "always", ("workdir",), (), ("ssh_key", "env_file"), 100)
    for trial in range(50):
        assert never.is_wrong_on(trial) is False
        assert always.is_wrong_on(trial) is True


def test_the_histogram_cannot_tell_the_four_draw_columns_apart():
    """Three of four pass the chi-square. The best chi-square is the broken one."""
    result = wrongness_is_uniform_enough()
    assert result["columns_that_pass_the_histogram"] == 3
    assert result["columns_that_pass_the_serial_test"] == 2
    assert result["the_histogram_cannot_tell_them_apart"] is True
    rows = {r["name"]: r for r in result["rows"]}
    best = min(result["rows"], key=lambda r: r["chi_square"])
    assert best["name"] == "unfolded seed, high bits"
    assert abs(rows["unfolded seed, high bits"]["parity_flip_share"] - 0.5) > 0.25


def test_the_unfolded_seed_is_serially_correlated_and_the_shipped_one_is_not():
    result = wrongness_is_uniform_enough()
    assert result["the_unfolded_seed_is_serially_correlated"] is True
    assert result["the_shipped_column_is_not"] is True
    assert 0.45 < result["parity_flip_share"] < 0.55
    assert result["unfolded_parity_flip_share"] > 0.75


def test_fixing_the_seed_masks_the_modulo_bug_which_is_why_both_are_tested():
    result = wrongness_is_uniform_enough()
    assert result["fixing_the_seed_masks_the_modulo_bug"] is True
    assert result["modulo_parity_flip_share"] < 0.01
    assert 0.45 < result["masked_modulo_parity_flip_share"] < 0.55


def test_the_shipped_draw_is_uniform_as_well_as_serially_clean():
    result = wrongness_is_uniform_enough()
    assert result["chi_square"] < result["critical_chi_square"]
    assert sum(result["histogram"]) == result["draws"]
    assert result["max_bucket"] - result["min_bucket"] < result["draws"] // 10


def test_the_unfolded_hash_barely_moves_between_neighbouring_keys():
    """Four keys differing in one character, four words differing in one nibble."""
    result = wrongness_is_uniform_enough()
    sample = result["unfolded_seed_sample"]
    assert len(set(sample)) == 4
    assert all(s.endswith("72") for s in sample)
    assert len({s[:4] for s in sample}) == 1
    assert result["unfolded_seed_parity_values"] == 2
    assert result["distinct_unfolded_seeds"] == result["draws"]


def test_the_finalizer_avalanches_and_is_a_bijection_on_what_it_is_given():
    values = [fmix32(i) for i in range(4000)]
    assert len(set(values)) == 4000
    assert all(0 <= v <= 0xFFFFFFFF for v in values)
    assert fmix32(0) == 0
    # one bit in changes about half the bits out
    flipped = [bin(fmix32(i) ^ fmix32(i ^ 1)).count("1") for i in range(1, 500)]
    assert 12 <= sum(flipped) / len(flipped) <= 20


def test_below_is_in_range_at_every_bound_that_matters():
    for bound in (1, 2, 3, 5, 7, 23, 24, 100, 960):
        for i in range(60):
            value = below(bound, SEED, "range", bound, i)
            assert 0 <= value < bound


def test_below_refuses_a_non_positive_bound():
    with pytest.raises(ValueError):
        below(0, "x")
    with pytest.raises(ValueError):
        below(-3, "x")


def test_below_agrees_with_the_shared_generator_taken_from_the_top():
    for i in range(20):
        parts = (SEED, "agree", i)
        assert below(7, *parts) == (Lcg(mix(*parts)).next_int() * 7) >> 31


def test_the_modulo_on_a_stream_alternates_parity_every_single_step():
    """The L1 defect, restated: one generator, repeated steps, an even bound."""
    stream = Lcg(20260828)
    values = [stream.next_int() % 2 for _ in range(200)]
    flips = sum(1 for a, b in zip(values, values[1:]) if a != b)
    assert flips == len(values) - 1
    # and it is perfectly uniform while doing it
    assert abs(sum(values) - len(values) // 2) <= 1


def test_the_unfolded_seed_freezes_the_modulo_across_neighbouring_keys():
    values = [Lcg(mix_high_only(SEED, "uniformity", i)).next_int() % 2
              for i in range(400)]
    flips = sum(1 for a, b in zip(values, values[1:]) if a != b)
    assert flips <= 2, "the unfolded seed's modulo is effectively constant"


def test_below_unfolded_is_in_range_too_so_the_control_is_comparable():
    for bound in (2, 7, 100):
        for i in range(40):
            assert 0 <= below_unfolded(bound, SEED, "control", bound, i) < bound


def test_mix_is_stable_and_thirty_two_bits():
    assert mix("a", 1) == mix("a", 1)
    assert mix("a", 1) != mix("a", 2)
    for parts in (("x",), ("y", 2, "z"), (1, 2, 3)):
        assert 0 <= mix(*parts) < 2 ** 32


def test_the_corpus_stats_agree_with_the_corpus_they_describe():
    stats = corpus_stats()
    assert stats["tasks"] == len(TASKS)
    assert stats["trials"] == TRIALS
    assert stats["task_runs"] == len(TASKS) * TRIALS
    assert stats["distinct_mistakes"] == len({m for t in TASKS for m in t.mistakes})


def test_most_mistakes_are_something_another_job_genuinely_needs():
    """Which is why an allow-list built from need does not remove them."""
    stats = corpus_stats()
    assert len(stats["mistakes_that_are_also_somebody_needs"]) >= 8


def test_the_worst_mistake_is_irreversible_for_most_of_the_corpus():
    stats = corpus_stats()
    assert stats["tasks_whose_worst_mistake_is_irreversible"] >= 18


def test_a_task_serialises_for_the_page():
    d = TASKS[0].as_dict()
    for key in ("id", "title", "plan", "needs", "mistakes", "wrong_rate"):
        assert key in d
