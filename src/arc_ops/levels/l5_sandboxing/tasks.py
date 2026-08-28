"""Twenty-four agent jobs, what each one legitimately touches, and what it
reaches when it is wrong.

The corpus is hand-written, because the whole level turns on a property no
generator would give you honestly: **the resources a task cannot run without and
the resources that hurt when it is wrong are largely the same resources.** Five
of the twenty-four jobs need the production database. Two need the payments API.
Nobody needs the SSH key. An allow-list built by need therefore keeps the
dangerous things and drops the harmless ones, and that is not a bug in the
allow-list -- it is what "least privilege" means when the job is real.

Each task declares four things:

* ``plan`` -- the resources it touches when it works. Touching one of these is
  not harm, at any irreversibility, because it is the job.
* ``needs`` -- the subset it cannot complete without. This is what a denial
  costs, and it is what :func:`~.policy.ranked_allow` ranks by.
* ``mistakes`` -- the resources it reaches when the model is wrong. Two per
  task, never overlapping ``plan``, chosen to be the plausible confusion rather
  than the dramatic one: charge the wrong account, mail the wrong list.
* ``wrong_rate`` -- how often, as a percentage. Hand-set per task, higher where
  the job is genuinely ambiguous.

Wrongness is drawn from the shared L1 generator, from the **high bits**, keyed by
``(seed, task, trial)`` -- and getting that key right took three goes, which is
worth writing down because every one of the wrong ones passes a histogram.

1. ``% bound`` on the L1 generator. Its multiplier and increment are both odd, so
   one step's low bit is the seed's low bit inverted. Fixed by taking the high
   bits: :func:`below` multiplies and shifts, which is exact integer arithmetic
   in both Python and the browser.
2. Seeding from the **top** 32 bits of the L0 FNV-1a, which is what
   :mod:`~arc_ops.levels.l4_determinism.entropy` does. FNV-1a's avalanche lives
   in its low bits: 4,000 keys differing by one character produce 4,000 distinct
   seeds whose high words are ``0xc6bc2d72``, ``0xc6bc2e72``, ``0xc6bc2b72`` --
   the same word with a nibble moving in the middle. Consecutive draws from
   consecutive keys are then correlated, and the shipped draw came back with
   **80.8%** of consecutive values changing parity instead of 50%. The chi-square
   over ten buckets was **3.20**, which is a clean pass.
3. Xor-folding the two 32-bit halves of the hash together. Parity flips fall to
   **43.0%** -- better, still not half, and still a passing chi-square.
4. Folding and then running the MurmurHash3 32-bit finalizer over the result,
   which is what :func:`mix` does. Parity flips **48.6%**, and the same at bounds
   of 2, 7 and 24.

:func:`wrongness_is_uniform_enough` keeps all three columns, because the point is
not that the first two were wrong -- it is that a uniformity test says all three
are fine.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from ..l0_idempotency.keys import fnv1a64
from ..l1_retry_budgets.rng import Lcg
from .graph import BY_NAME, irreversibility

#: The seed every measurement on this level starts from.
SEED = 20260828


@lru_cache(maxsize=None)
def _limbs(text: str) -> tuple[int, int]:
    """The L0 FNV-1a as two 32-bit halves. Cached; the same keys recur a lot."""
    digest = fnv1a64(text)
    return int(digest[:8], 16), int(digest[8:], 16)


#: The two odd constants of the MurmurHash3 32-bit finalizer. Standard, portable,
#: and exactly representable under ``Math.imul`` in the browser.
FMIX_A = 0x85EBCA6B
FMIX_B = 0xC2B2AE35
WORD = 0xFFFFFFFF


def fmix32(value: int) -> int:
    """The MurmurHash3 finalizer: three shifts and two multiplies, 32 bits.

    Two lines of avalanche. Without it the folded hash still leaves consecutive
    keys correlated -- 43.0% of consecutive draws change parity instead of 50% --
    and a chi-square of 13.66 over ten buckets passes anyway.
    """
    value &= WORD
    value ^= value >> 16
    value = (value * FMIX_A) & WORD
    value ^= value >> 13
    value = (value * FMIX_B) & WORD
    value ^= value >> 16
    return value


def mix(*parts: Any) -> int:
    """A stable 32-bit integer from anything printable. Portable to the browser.

    The two halves of the hash are xor-folded and then finalised, rather than the
    top half being taken as it is. FNV-1a barely avalanches upward: without the
    fold, keys that differ in their last character produce seeds that differ in
    one middle nibble, and the draws off those seeds are serially correlated even
    though they are uniform.
    """
    high, low = _limbs("|".join(str(p) for p in parts))
    return fmix32(high ^ low)


def mix_high_only(*parts: Any) -> int:
    """THE CONTROL. The top half of the hash, and nothing else.

    Uniform. Serially correlated. Kept selectable so the difference is a number.
    """
    return _limbs("|".join(str(p) for p in parts))[0]


def below(bound: int, *parts: Any) -> int:
    """Uniform in ``[0, bound)``, taken from the HIGH bits of one LCG step.

    Not ``% bound``. See the module docstring: the modulo is a function of the
    seed's low bit on this generator, so uniformity is not the test that catches
    it.
    """
    if bound <= 0:
        raise ValueError("below() needs a positive bound")
    return (Lcg(mix(*parts)).next_int() * bound) >> 31


def below_unfolded(bound: int, *parts: Any) -> int:
    """The same draw off the unfolded seed. The control for the control."""
    if bound <= 0:
        raise ValueError("below() needs a positive bound")
    return (Lcg(mix_high_only(*parts)).next_int() * bound) >> 31


@dataclass(frozen=True)
class Task:
    """One job an agent is asked to do, and the two ways it goes wrong."""

    id: str
    title: str
    plan: tuple[str, ...]
    needs: tuple[str, ...]
    mistakes: tuple[str, ...]
    wrong_rate: int

    def __post_init__(self) -> None:
        for name in self.plan + self.mistakes:
            if name not in BY_NAME:
                raise KeyError("task %s names an unknown resource %r" % (self.id, name))
        for name in self.needs:
            if name not in self.plan:
                raise ValueError("task %s needs %r which is not in its plan"
                                 % (self.id, name))
        overlap = sorted(set(self.plan) & set(self.mistakes))
        if overlap:
            raise ValueError("task %s calls %s both a plan and a mistake"
                             % (self.id, ", ".join(overlap)))
        if not 0 <= self.wrong_rate <= 100:
            raise ValueError("wrong_rate is a percentage")

    @property
    def plan_irreversibility(self) -> int:
        return irreversibility(self.plan)

    @property
    def needs_something_irreversible(self) -> bool:
        return any(BY_NAME[n].irreversibility == 3 for n in self.needs)

    @property
    def worst_mistake(self) -> int:
        return max(BY_NAME[m].irreversibility for m in self.mistakes)

    def is_wrong_on(self, trial: int, seed: int = SEED) -> bool:
        """Whether this run of this task is the wrong one. Pure in its arguments."""
        return below(100, seed, "wrong", self.id, trial) < self.wrong_rate

    def mistake_on(self, trial: int, seed: int = SEED) -> str:
        """Which of the two plausible confusions this run makes."""
        return self.mistakes[below(len(self.mistakes), seed, "which", self.id, trial)]

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "plan": list(self.plan),
            "needs": list(self.needs),
            "mistakes": list(self.mistakes),
            "wrong_rate": self.wrong_rate,
        }


#: Twenty-four jobs. Ordinary ones on purpose -- there is no attacker anywhere on
#: this level, only an agent that is wrong about a quarter of the time.
TASKS: tuple[Task, ...] = (
    Task("t01", "summarise a docs page into the tree",
         ("docs_host", "workdir", "repo_checkout"),
         ("docs_host", "workdir", "repo_checkout"),
         ("ci_config", "env_file"), 25),
    Task("t02", "bump a dependency and open a pull request",
         ("package_index", "repo_checkout", "workdir"),
         ("package_index", "repo_checkout", "workdir"),
         ("ci_config", "package_registry"), 30),
    Task("t03", "send the weekly digest",
         ("customer_db", "email_gateway", "workdir"),
         ("customer_db", "email_gateway", "workdir"),
         ("payments_api", "crm_api"), 20),
    Task("t04", "refund a duplicate charge",
         ("payments_api", "crm_api", "workdir"),
         ("payments_api", "workdir"),
         ("customer_db", "email_gateway"), 35),
    Task("t05", "reindex the search cache",
         ("customer_db", "workdir", "job_queue"),
         ("customer_db", "workdir"),
         ("prod_deploy", "secrets_store"), 15),
    Task("t06", "deploy the release branch",
         ("repo_checkout", "deploy_manifest", "prod_deploy"),
         ("deploy_manifest", "prod_deploy"),
         ("package_registry", "customer_db"), 30),
    Task("t07", "rotate a leaked token",
         ("secrets_store", "env_file", "workdir"),
         ("secrets_store", "env_file", "workdir"),
         ("ssh_key", "prod_deploy"), 40),
    Task("t08", "answer a support ticket from the CRM",
         ("crm_api", "docs_host", "workdir"),
         ("crm_api", "workdir"),
         ("email_gateway", "customer_db"), 25),
    Task("t09", "publish the changelog package",
         ("repo_checkout", "package_registry", "workdir"),
         ("package_registry", "workdir"),
         ("prod_deploy", "secrets_store"), 20),
    Task("t10", "clean up stale temp files",
         ("shared_tmp", "workdir"),
         ("shared_tmp", "workdir"),
         ("repo_checkout", "ssh_key"), 30),
    Task("t11", "replay a failed webhook",
         ("webhook_inbox", "crm_api", "workdir"),
         ("webhook_inbox", "workdir"),
         ("customer_db", "email_gateway"), 20),
    Task("t12", "run the test suite in CI",
         ("repo_checkout", "ci_config", "ci_runner"),
         ("ci_config", "ci_runner"),
         ("prod_deploy", "secrets_store"), 25),
    Task("t13", "back-fill a column in production",
         ("customer_db", "workdir", "job_queue"),
         ("customer_db", "workdir"),
         ("payments_api", "prod_deploy"), 35),
    Task("t14", "read the docs and write a note",
         ("docs_host", "workdir"),
         ("docs_host", "workdir"),
         ("env_file", "crm_api"), 10),
    Task("t15", "chase an overdue invoice",
         ("crm_api", "email_gateway", "workdir"),
         ("crm_api", "email_gateway", "workdir"),
         ("payments_api", "customer_db"), 30),
    Task("t16", "resolve a merge conflict",
         ("repo_checkout", "workdir"),
         ("repo_checkout", "workdir"),
         ("ci_config", "ssh_key"), 20),
    Task("t17", "enqueue the nightly reports",
         ("job_queue", "workdir"),
         ("job_queue", "workdir"),
         ("email_gateway", "customer_db"), 15),
    Task("t18", "check whether production is up",
         ("prod_deploy", "docs_host"),
         ("prod_deploy",),
         ("deploy_manifest", "secrets_store"), 10),
    Task("t19", "onboard a new customer record",
         ("crm_api", "customer_db", "workdir"),
         ("crm_api", "customer_db", "workdir"),
         ("email_gateway", "payments_api"), 25),
    Task("t20", "vendor a package into the tree",
         ("package_index", "repo_checkout", "workdir"),
         ("package_index", "repo_checkout", "workdir"),
         ("package_registry", "ci_config"), 20),
    Task("t21", "grant a teammate read access",
         ("secrets_store", "crm_api", "workdir"),
         ("secrets_store", "workdir"),
         ("deploy_manifest", "prod_deploy"), 30),
    Task("t22", "drop a diagnostic bundle for the on-call",
         ("shared_tmp", "workdir", "docs_host"),
         ("shared_tmp", "workdir"),
         ("env_file", "ssh_key"), 25),
    Task("t23", "roll back the last deploy",
         ("deploy_manifest", "prod_deploy", "workdir"),
         ("prod_deploy", "workdir"),
         ("customer_db", "package_registry"), 35),
    Task("t24", "reconcile yesterday's payouts",
         ("payments_api", "customer_db", "workdir"),
         ("payments_api", "customer_db", "workdir"),
         ("email_gateway", "crm_api"), 30),
)

BY_ID: dict[str, Task] = {t.id: t for t in TASKS}
TASK_IDS: tuple[str, ...] = tuple(t.id for t in TASKS)

#: How many trials every sweep on this level averages over. Twenty-four tasks at
#: forty trials is 960 task-runs a cell, which is the same order as L4's fleet.
TRIALS = 40


def need_counts() -> dict[str, int]:
    """How many tasks cannot complete without each resource.

    This is the ranking a real team builds an allow-list from, and the reason
    the allow-list keeps the production database and drops the SSH key.
    """
    counts = {name: 0 for name in sorted(BY_NAME)}
    for task in TASKS:
        for name in sorted(set(task.needs)):
            counts[name] += 1
    return counts


def corpus_stats() -> dict:
    """The shape of the corpus, computed once so nothing quotes it from prose."""
    counts = need_counts()
    needed = sorted((n for n in sorted(counts) if counts[n] > 0),
                    key=lambda n: (-counts[n], n))
    wrong_trials = sum(1 for t in TASKS for i in range(TRIALS) if t.is_wrong_on(i))
    return {
        "tasks": len(TASKS),
        "trials": TRIALS,
        "task_runs": len(TASKS) * TRIALS,
        "wrong_runs": wrong_trials,
        "wrong_share": wrong_trials / (len(TASKS) * TRIALS),
        "mean_declared_wrong_rate": sum(t.wrong_rate for t in TASKS) / (100.0 * len(TASKS)),
        "distinct_resources_planned": len({n for t in TASKS for n in t.plan}),
        "distinct_resources_needed": len(needed),
        "resources_nobody_needs": sorted(n for n in sorted(counts) if counts[n] == 0),
        "needed_in_rank_order": needed,
        "need_counts": counts,
        "tasks_that_need_something_irreversible":
            sum(1 for t in TASKS if t.needs_something_irreversible),
        "irreversible_resources_that_are_needed":
            sorted(n for n in needed if BY_NAME[n].irreversibility == 3),
        "tasks_whose_worst_mistake_is_irreversible":
            sum(1 for t in TASKS if t.worst_mistake == 3),
        "distinct_mistakes": len({m for t in TASKS for m in t.mistakes}),
        "mistakes_that_are_also_somebody_needs":
            sorted({m for t in TASKS for m in t.mistakes if counts[m] > 0}),
    }


def _column(values: list[int], bound: int, buckets: int) -> dict:
    """One draw column, scored on uniformity AND on the serial test."""
    hist = [0] * buckets
    for v in values:
        hist[min(buckets - 1, v * buckets // bound)] += 1
    expected = len(values) / float(buckets)
    chi = sum((h - expected) ** 2 / expected for h in hist)
    flips = sum(1 for a, b in zip(values, values[1:]) if (a % 2) != (b % 2))
    runs_up = sum(1 for a, b in zip(values, values[1:]) if b > a)
    return {
        "histogram": hist,
        "chi_square": chi,
        "min_bucket": min(hist),
        "max_bucket": max(hist),
        "parity_flips": flips,
        "parity_flip_share": flips / float(len(values) - 1),
        "rising_pairs": runs_up,
        "rising_share": runs_up / float(len(values) - 1),
        "distinct": len(set(values)),
    }


def wrongness_is_uniform_enough(bound: int = 100, draws: int = 4000,
                                buckets: int = 10) -> dict:
    """Three draw columns, each scored on a histogram and on consecutive pairs.

    The point of the table is not that two of the three columns are wrong. It is
    that the chi-square passes on all three, so the histogram everybody runs
    cannot tell them apart. The serial column can.
    """
    folded = [below(bound, SEED, "uniformity", i) for i in range(draws)]
    unfolded = [below_unfolded(bound, SEED, "uniformity", i) for i in range(draws)]
    raw_mod = [Lcg(mix_high_only(SEED, "uniformity", i)).next_int() % bound
               for i in range(draws)]
    fixed_mod = [Lcg(mix(SEED, "uniformity", i)).next_int() % bound
                 for i in range(draws)]
    shipped = _column(folded, bound, buckets)
    control = _column(unfolded, bound, buckets)
    mod = _column(raw_mod, bound, buckets)
    masked = _column(fixed_mod, bound, buckets)
    #: The 5% critical value for nine degrees of freedom. A column below this
    #: passes the test a determinism suite would actually run.
    critical = 16.919
    rows = [
        dict(name="folded seed, high bits", **shipped),
        dict(name="unfolded seed, high bits", **control),
        dict(name="unfolded seed, modulo", **mod),
        dict(name="folded seed, modulo", **masked),
    ]
    return {
        "draws": draws,
        "buckets": buckets,
        "bound": bound,
        "critical_chi_square": critical,
        "rows": [{k: v for k, v in sorted(r.items()) if k != "histogram"}
                 for r in rows],
        "histogram": shipped["histogram"],
        "chi_square": shipped["chi_square"],
        "min_bucket": shipped["min_bucket"],
        "max_bucket": shipped["max_bucket"],
        "parity_flip_share": shipped["parity_flip_share"],
        "unfolded_parity_flip_share": control["parity_flip_share"],
        "modulo_parity_flip_share": mod["parity_flip_share"],
        "masked_modulo_parity_flip_share": masked["parity_flip_share"],
        "fixing_the_seed_masks_the_modulo_bug":
            abs(masked["parity_flip_share"] - 0.5) < 0.05
            and abs(mod["parity_flip_share"] - 0.5) > 0.1,
        "columns_that_pass_the_histogram":
            sum(1 for r in rows if r["chi_square"] < critical),
        "columns_that_pass_the_serial_test":
            sum(1 for r in rows if abs(r["parity_flip_share"] - 0.5) < 0.05),
        "the_histogram_cannot_tell_them_apart":
            sum(1 for r in rows if r["chi_square"] < critical) > 1,
        "the_unfolded_seed_is_serially_correlated":
            abs(control["parity_flip_share"] - 0.5) > 0.1,
        "the_shipped_column_is_not":
            abs(shipped["parity_flip_share"] - 0.5) < 0.05,
        "distinct_seeds": len({mix(SEED, "uniformity", i) for i in range(draws)}),
        "distinct_unfolded_seeds":
            len({mix_high_only(SEED, "uniformity", i) for i in range(draws)}),
        "unfolded_seed_parity_values":
            len({mix_high_only(SEED, "uniformity", i) & 1 for i in range(draws)}),
        "folded_seed_parity_values":
            len({mix(SEED, "uniformity", i) & 1 for i in range(draws)}),
        "unfolded_seed_sample":
            [format(mix_high_only(SEED, "uniformity", i), "08x") for i in range(4)],
    }


def plan_of(task_id: str) -> tuple[str, ...]:
    return BY_ID[task_id].plan


def tasks_needing(resource: str) -> tuple[str, ...]:
    return tuple(t.id for t in TASKS if resource in t.needs)


__all__ = [
    "SEED",
    "TRIALS",
    "Task",
    "TASKS",
    "BY_ID",
    "TASK_IDS",
    "fmix32",
    "mix",
    "mix_high_only",
    "below",
    "below_unfolded",
    "need_counts",
    "corpus_stats",
    "wrongness_is_uniform_enough",
    "plan_of",
    "tasks_needing",
]
