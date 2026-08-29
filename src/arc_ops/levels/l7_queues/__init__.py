"""L7 -- Queues & concurrency. BUILT.

    Two agents, one resource. Who wins, and does the state survive?

L6 reconstructs why one agent did what it did. Nothing in it says what happens
when there are six of them and they are all pulling from the same queue.

The whole level in one sentence: **every number a queue reports is denominated
in deliveries, and a delivery is not an execution.** Measured, over 240 tasks,
eight shared resources and 32 worker widths:

* widen the worker pool from **1 to 24** and the broker's report does not move
  by a single unit. 483 deliveries, 243 redeliveries, 289 lease expiries, 46
  dead letters, 218 duplicate applies, 194 tasks applied exactly once -- the
  same nine numbers at every one of the twenty-four widths. Over the same range
  the **lost updates go from 0 to 1,710**, about 74 per extra worker, and the run
  finishes **22.61x** faster. The only quantity that responds to the concurrency
  is the one no queue is able to count.
* the first width at which any broker number moves is **25**, which is exactly
  the first width at which two workers ever run one message at the same instant.
  The only concurrency a queue can see is concurrency *on one message*, and on
  this corpus that never happens until the pool is wider than the queue is deep.
* at the reference settings the dead-letter queue holds **46 messages and every
  one of them ran**. Not one of the 240 tasks failed to happen. The lease-free
  control reports **zero** dead letters and is the only configuration of the two
  that loses work: **17 tasks never happened at all.**
* **90.12%** of the reference run's redeliveries are false -- the worker was
  alive and about to finish. A lease is a timeout on the *service time*, and the
  crash rate does not appear in it anywhere.
* the safe visibility timeout is the **maximum** service time (108), not a
  percentile: set at the observed p99 (96) the run still duplicates 4 applies,
  because two tasks are over it and two is enough.
* 🔴 **the advisory lock delivers its guarantee exactly and takes the run with
  it.** Lost updates 377 -> 0, and the world ends up **6.05x further from the
  truth**, because a worker blocked on a lock is a worker holding a message
  whose lease is still running: +108 redeliveries, +12 dead letters, 2.37x the
  makespan, and tasks applied exactly once falling 194 -> 153. Choosing
  ``on_conflict: skip`` instead removes the blocking and loses **60 of 240
  tasks** outright.
* the ``fair`` scheduler makes the per-tenant p99 spread **40x worse** (36 ->
  1,440) and the p99 of the irreversible work **1.63x worse**, because the
  urgent work is spread by kind and the fairness is divided by tenant.

Nine things are measured rather than asserted, each against a control:

* :mod:`.draw` -- the shared high-bit generator and its three broken columns.
  On a level about *what order two things happen in*, the column that looks most
  uniform is the one whose order is most predictable.
* :mod:`.work` -- 240 tasks, a service-time tail, a hot resource and a serial
  ground truth that every run is scored against.
* :mod:`.broker` -- the queue, the visibility timeout, redelivery, dead letters,
  and the one question a broker cannot ask.
* :mod:`.locks` -- one advisory lock per resource, and :func:`~.locks.one_lease`,
  which parses the package with :mod:`ast` and proves there is **no concurrency
  here**: no thread, no clock, no ``random``, one door onto the queue and one
  line that changes the world.
* :mod:`.interleave` -- the world, the version check, and the difference between
  a lost update and a duplicate apply.
* :mod:`.execute` -- the tick loop. Three phases, a fixed order, and a lease
  that starts when the message is received rather than when the work does.
* :mod:`.latency` -- percentiles, per tenant and on the irreversible tasks, and
  what a fair-share scheduler does to both.
* :mod:`.dedupe` -- L0's real store, and the two-by-two that has exactly one
  clean cell.
* :mod:`.complete` -- every sweep. :mod:`.demo` -- all of it, printed by running
  the code.

Two controls ship, both selectable from ``config.yaml``:

* ``none`` -- THE control named in the spec. A lease-free worker pool over the
  same queue: every message delivered once, nothing redelivered, nothing
  dead-lettered. It has the best latency on the level, the fewest lost updates
  of any configuration, an empty dead-letter queue -- and it is the only one
  that permanently loses work.
* ``advisory_lock`` -- mutual exclusion on the resource, which is what a reader
  of the first table reaches for. It is a control in the useful sense: it does
  exactly what it promises and the run is worse.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

from .. import LevelSpec
from .broker import SCHEDULERS, Broker, Lease, Message, redelivery_floor
from .complete import (
    BROKER_COLUMNS,
    LEASES,
    REDELIVERY_LIMITS,
    WORKER_WIDTHS,
    control_table,
    measure,
    sweep_lease,
    sweep_redeliveries,
    the_broker_cannot_see_the_damage,
    the_dead_letter_queue_is_not_a_list_of_lost_work,
    the_lease_is_a_timeout_on_the_service_time,
    the_lock_trades_corruption_for_duplication,
    what_the_lock_needs_from_the_lease,
)
from .dedupe import intent_key, keys_do_not_help_the_control, l0_gate, the_two_by_two
from .draw import SEED, below, draws, mix
from .execute import (
    HORIZON,
    REFERENCE_LEASE,
    REFERENCE_MAX_REDELIVERIES,
    REFERENCE_WORKERS,
    Execution,
    Worker,
    control_run,
    reference_run,
    run,
)
from .interleave import World, Write, audit, damage
from .latency import blocked_tasks, fairness, latency_profile, percentiles
from .locks import ON_CONFLICT, ResourceLocks, one_lease
from .work import (
    CRASH_PERCENT,
    IRREVERSIBILITY,
    KIND_NAMES,
    KINDS,
    RESOURCES,
    TASK_COUNT,
    TENANTS,
    Task,
    corpus,
    corpus_stats,
    crashes,
    serial_truth,
    service_over,
)

#: The three implementations, in the order the spec lists them.
USES: tuple[str, ...] = ("lease", "advisory_lock", "none")

SPEC = LevelSpec(
    index=7,
    slug="queues",
    title="Queues & concurrency",
    question="Two agents, one resource. Who wins, and does the state survive?",
    teaser=(
        "Leases, locks, and the interleaving that corrupts state -- measured "
        "against a serial ground truth rather than against the queue's own "
        "counters. Widen the worker pool from 1 to 24 and every number the "
        "broker reports is identical at all twenty-four widths while the lost "
        "updates go from 0 to 1,710. The dead-letter queue holds 46 messages "
        "and all 46 of them ran."
    ),
    control=(
        "none and advisory_lock: a lease-free worker pool over the same queue, "
        "which reports zero failures and is the only setting that really loses "
        "work; and one advisory lock per resource, which removes every lost "
        "update and leaves the world 6.05x further from the truth."
    ),
    built=True,
    options=("lease", "advisory_lock", "none"),
    default="lease",
)


@dataclass
class QueuePolicy:
    """A live queue policy: a timeout, a limit, a pool and a conflict rule.

    Only the first two are settings anybody writes down. The third decides how
    much of the work overlaps, which is the only thing that decides how much of
    it corrupts, and no queue reports it. The fourth exists only when there is
    a lock, and it is the difference between losing an update and losing a task.
    """

    use: str
    lease_seconds: int
    max_redeliveries: int
    workers: int = REFERENCE_WORKERS
    on_conflict: str = "block"
    scheduler: str = "fifo"

    @property
    def leasing(self) -> bool:
        """Whether a message that is not acknowledged ever comes back."""
        return self.use != "none" and self.lease_seconds > 0

    @property
    def locking(self) -> bool:
        return self.use == "advisory_lock"

    @property
    def effective_lease(self) -> int:
        """What the broker is really given. The control is a lease of zero."""
        return self.lease_seconds if self.leasing else 0

    def false_redelivery_floor(self) -> int:
        """How many messages this lease redelivers on an idle, crash-free system.

        A number you can compute before running anything: every task whose
        service time exceeds the lease. It is the honest lower bound on the
        damage a visibility timeout does, and it has nothing to do with how
        often a worker dies.
        """
        return redelivery_floor(self.effective_lease)

    def execute(self) -> dict:
        """The whole corpus through this policy. One row of every table."""
        return measure(lease_seconds=self.effective_lease,
                       max_redeliveries=self.max_redeliveries,
                       workers=self.workers, locking=self.locking,
                       on_conflict=self.on_conflict, scheduler=self.scheduler)

    def measure(self) -> dict:
        return self.execute()

    def as_dict(self) -> dict:
        row = self.execute()
        return {
            "use": self.use,
            "lease_seconds": self.lease_seconds,
            "effective_lease": self.effective_lease,
            "max_redeliveries": self.max_redeliveries,
            "workers": self.workers,
            "on_conflict": self.on_conflict,
            "scheduler": self.scheduler,
            "leasing": self.leasing,
            "locking": self.locking,
            "false_redelivery_floor": self.false_redelivery_floor(),
            "deliveries": row["deliveries"],
            "redeliveries": row["redeliveries"],
            "dead_letters": row["dead_letters"],
            "dead_lettered_but_applied": row["dead_lettered_but_applied"],
            "applied_exactly_once": row["applied_exactly_once"],
            "duplicate_applies": row["duplicate_applies"],
            "lost_updates": row["lost_updates"],
            "never_applied": row["never_applied"],
            "state_error": row["state_error"],
            "correct": row["correct"],
            "makespan": row["makespan"],
        }


def build(config: Optional[Mapping[str, Any]] = None) -> QueuePolicy:
    """Turn the ``l7_queues`` block of the config into a live queue policy.

    Two settings are required and have **no default anywhere in the stack**:
    ``lease_seconds`` and ``max_redeliveries``.

    ``lease_seconds`` is the visibility timeout. It is not a tuning parameter,
    it is the answer to *how long do I wait before assuming a worker is dead*,
    and there is no length at which that answer is right: below the maximum
    service time it duplicates live work, and above it every real crash waits
    the whole lease before anybody notices. Measured on this corpus, 90.12% of
    the redeliveries at the reference value are false, and the first length that
    duplicates nothing is 108 -- the longest task, not the p99.

    ``max_redeliveries`` decides when a message is given up on. It looks like a
    safety limit and it is not one: from 1 to 50 the dead-letter count does not
    move off 46 and the tasks applied exactly once do not move off 194, while
    the duplicate applies go up 51.05x and the run takes 17.26x longer. It is
    L1's ``max_retries`` at the queue layer, and L1's finding holds here too.

    ``on_conflict`` is required when ``use = advisory_lock``, because there is no
    defensible default: ``block`` keeps every task and pays in lease expiries,
    ``skip`` keeps the workers busy and loses 60 of 240 tasks. The controls still
    have to state the ``lease_seconds`` and ``max_redeliveries`` they ignore, so
    a control row and an enforcing row are comparable numbers rather than two
    different experiments.

    ``workers`` and ``scheduler`` are ordinary settings with stated reference
    values, and both of them move numbers no queue reports.
    """
    block = dict((config or {}).get("l7_queues", {}) or {})
    use = str(block.get("use", SPEC.default))
    if use not in USES:
        raise KeyError("l7_queues.use = %r; options are %s" % (use, ", ".join(USES)))
    settings = dict(block.get("settings", {}) or {})

    lease = settings.get("lease_seconds")
    if lease is None:
        raise KeyError(
            "l7_queues.settings.lease_seconds is required -- a visibility "
            "timeout is a guess about how long work takes, made before the work "
            "starts, and this project will not make it for you. Below the "
            "longest task it redelivers live work; above it every crashed "
            "worker waits the whole lease"
        )
    lease = int(lease)
    if lease < 0:
        raise ValueError("a negative visibility timeout is not a control, it is a typo")

    limit = settings.get("max_redeliveries")
    if limit is None:
        raise KeyError(
            "l7_queues.settings.max_redeliveries is required -- it reads like a "
            "safety limit and it is not one. Across 1 to 50 the dead-letter "
            "count it is named after does not move at all and the duplicate "
            "applies go up 51.05x"
        )
    limit = int(limit)
    if limit < 0:
        raise ValueError("a negative redelivery limit dead-letters before it delivers")

    on_conflict = settings.get("on_conflict")
    if use == "advisory_lock" and on_conflict is None:
        raise KeyError(
            "l7_queues.settings.on_conflict is required when use = advisory_lock "
            "-- 'block' loses no task and turns contention into 108 extra "
            "redeliveries, 'skip' keeps every worker busy and loses 60 of 240 "
            "tasks. There is no default that is not a decision"
        )
    on_conflict = str(on_conflict or "block")
    if on_conflict not in ON_CONFLICT:
        raise KeyError("on_conflict = %r; options are %s"
                       % (on_conflict, ", ".join(ON_CONFLICT)))

    workers = int(settings.get("workers", REFERENCE_WORKERS))
    if workers < 1:
        raise ValueError("a worker pool of zero drains nothing and measures nothing")

    scheduler = str(settings.get("scheduler", "fifo"))
    if scheduler not in SCHEDULERS:
        raise KeyError("scheduler = %r; options are %s"
                       % (scheduler, ", ".join(SCHEDULERS)))

    return QueuePolicy(use=use, lease_seconds=lease, max_redeliveries=limit,
                       workers=workers, on_conflict=on_conflict, scheduler=scheduler)


__all__ = [
    "SPEC",
    "USES",
    "ON_CONFLICT",
    "SCHEDULERS",
    "RESOURCES",
    "TENANTS",
    "KINDS",
    "KIND_NAMES",
    "IRREVERSIBILITY",
    "TASK_COUNT",
    "CRASH_PERCENT",
    "SEED",
    "HORIZON",
    "REFERENCE_LEASE",
    "REFERENCE_MAX_REDELIVERIES",
    "REFERENCE_WORKERS",
    "LEASES",
    "WORKER_WIDTHS",
    "REDELIVERY_LIMITS",
    "BROKER_COLUMNS",
    "Task",
    "Message",
    "Lease",
    "Broker",
    "ResourceLocks",
    "World",
    "Write",
    "Execution",
    "Worker",
    "QueuePolicy",
    "build",
    "mix",
    "below",
    "draws",
    "corpus",
    "corpus_stats",
    "crashes",
    "serial_truth",
    "service_over",
    "redelivery_floor",
    "one_lease",
    "audit",
    "damage",
    "run",
    "reference_run",
    "control_run",
    "percentiles",
    "latency_profile",
    "fairness",
    "blocked_tasks",
    "intent_key",
    "l0_gate",
    "the_two_by_two",
    "keys_do_not_help_the_control",
    "measure",
    "the_broker_cannot_see_the_damage",
    "the_dead_letter_queue_is_not_a_list_of_lost_work",
    "sweep_lease",
    "the_lease_is_a_timeout_on_the_service_time",
    "the_lock_trades_corruption_for_duplication",
    "what_the_lock_needs_from_the_lease",
    "sweep_redeliveries",
    "control_table",
]
