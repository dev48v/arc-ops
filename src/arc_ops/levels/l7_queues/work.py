"""The work, the shared resources, and the one true answer to compare against.

Two hundred and forty tasks, four tenants, eight shared resources, and a service
time that is not the one anybody plans for. Everything here is drawn from
:func:`~.draw.below` off one seed, so the corpus is a fact rather than a fixture
and any language with 32-bit integer multiply reproduces it exactly.

Three properties of the corpus are load-bearing, and each of them is a real
property of agent work rather than a convenience:

**The service time has a tail.** Eighty per cent of tasks take 4 to 18 ticks.
The other twenty per cent take between three and six times that, because an
agent step that has to read a large document, call a slow tool, or retry once
internally is not the same shape of work as one that does not. A lease is a
constant; the tail is not. That mismatch is the whole level.

**A worker sometimes dies.** :data:`CRASH_PERCENT` of *executions* stop partway
and never write, never acknowledge, and never say so. This is the only reason a
lease exists. The broker cannot distinguish this from the tail above -- both
present as *no acknowledgement by the deadline* -- and there is no setting that
separates them, because the difference is in the future.

**The resources are hot.** Eight resources, and the busiest of them takes a
third of the traffic. Contention is not uniform in any real system and a
uniform corpus would have hidden every result on this level.

Each task is a read-modify-write: read the resource value, add ``delta``, write
it back. That is the smallest shape of work that can be corrupted by an
interleaving, and it is what every "increment the counter", "append to the
list", "update the record" agent step really is.

:func:`serial_truth` runs the corpus one task at a time, in order, with nothing
overlapping. It is the answer the world is supposed to end up at, and every run
in this package is scored against it rather than against its own logs.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

from .draw import SEED, below

#: The eight shared resources. The first one is the hot row every system has.
RESOURCES: tuple[str, ...] = (
    "ledger:main", "ledger:fees", "inbox:acme", "inbox:borealis",
    "index:docs", "index:tickets", "quota:api", "quota:seats",
)

#: How the traffic lands on them. Weights, not probabilities; summed and drawn.
RESOURCE_WEIGHTS: tuple[int, ...] = (30, 14, 12, 11, 10, 9, 8, 6)

#: Four tenants, deliberately unequal in size, because a fair-share scheduler
#: divides by tenant and the work does not.
TENANTS: tuple[str, ...] = ("acme", "borealis", "corvus", "delta")

#: How many of the 240 tasks each tenant owns, in the order above.
TENANT_WEIGHTS: tuple[int, ...] = (52, 20, 16, 12)

#: name -> irreversibility, 0 (a read-through) to 3 (you cannot take it back).
#: The same ladder L3 and L6 use, so a claim about "the steps that matter" means
#: the same thing three levels running.
KINDS: tuple[tuple[str, int], ...] = (
    ("refresh_index", 0),
    ("recount_quota", 0),
    ("append_note", 1),
    ("enqueue_child", 1),
    ("update_record", 2),
    ("close_ticket", 2),
    ("charge_account", 3),
    ("release_seat", 3),
)

KIND_NAMES: tuple[str, ...] = tuple(name for name, _ in KINDS)
IRREVERSIBILITY: dict[str, int] = {name: level for name, level in KINDS}

#: How many tasks the corpus holds.
TASK_COUNT = 240

#: The fast body of the service-time distribution, in ticks.
FAST_MIN, FAST_MAX = 4, 18

#: One task in five is slow, and slow means this multiple of the fast draw.
SLOW_PERCENT = 20
SLOW_MIN_MULTIPLE, SLOW_MAX_MULTIPLE = 3, 6

#: How often an execution dies partway, per cent. Per EXECUTION, not per task,
#: so a redelivered message gets a fresh roll -- which is the honest model and
#: also the reason a lease can help twice on the same message.
CRASH_PERCENT = 6


def _weighted(weights: Sequence[int], *key: object) -> int:
    """Pick an index in proportion to ``weights``. High-bit draw, no modulo."""
    total = sum(weights)
    point = below(total, *key)
    running = 0
    for index, weight in enumerate(weights):
        running += weight
        if point < running:
            return index
    return len(weights) - 1


@dataclass(frozen=True)
class Task:
    """One unit of agent work, and everything about it that is decided up front.

    ``service`` is how long the work takes if nothing interferes. It is not
    what the *message* takes, because a message can be blocked on a lock, and
    it is emphatically not what the broker measures, because the broker
    measures the time since it handed the message over.
    """

    task_id: str
    index: int
    tenant: str
    kind: str
    resource: str
    service: int
    delta: int
    slow: bool

    @property
    def irreversibility(self) -> int:
        return IRREVERSIBILITY[self.kind]

    @property
    def irreversible(self) -> bool:
        """The tasks a person opens the incident review to read about."""
        return self.irreversibility >= 3


@lru_cache(maxsize=None)
def corpus() -> tuple[Task, ...]:
    """The 240 tasks. Cached, because every sweep on this level rebuilds it."""
    tasks: list[Task] = []
    for i in range(TASK_COUNT):
        tenant = TENANTS[_weighted(TENANT_WEIGHTS, SEED, "tenant", i)]
        kind = KIND_NAMES[below(len(KIND_NAMES), SEED, "kind", i, tenant)]
        resource = RESOURCES[_weighted(RESOURCE_WEIGHTS, SEED, "resource", i, kind)]
        fast = FAST_MIN + below(FAST_MAX - FAST_MIN + 1, SEED, "service", i)
        slow = below(100, SEED, "slow", i) < SLOW_PERCENT
        if slow:
            multiple = SLOW_MIN_MULTIPLE + below(
                SLOW_MAX_MULTIPLE - SLOW_MIN_MULTIPLE + 1, SEED, "multiple", i)
            service = fast * multiple
        else:
            service = fast
        delta = 1 + below(40, SEED, "delta", i, resource)
        tasks.append(Task(task_id="t%03d" % i, index=i, tenant=tenant, kind=kind,
                          resource=resource, service=service, delta=delta, slow=slow))
    return tuple(tasks)


@lru_cache(maxsize=None)
def by_id() -> dict[str, Task]:
    """The corpus keyed by task id. Cached; the scheduler asks per dispatch."""
    return {task.task_id: task for task in corpus()}


def crashes(task_id: str, delivery: int) -> bool:
    """Does THIS execution of this message die partway?

    Keyed on the delivery number as well as the task, so a redelivery is a
    fresh roll. A model where the same message always crashes would make the
    lease look useless; a model where it never crashes twice would make it look
    infallible. Neither is true.
    """
    return below(100, SEED, "crash", task_id, delivery) < CRASH_PERCENT


def crash_tick(task: Task, delivery: int) -> int:
    """How far into the work it gets before dying. At least one tick in."""
    if task.service <= 1:
        return 1
    return 1 + below(task.service - 1, SEED, "crash_at", task.task_id, delivery)


@lru_cache(maxsize=None)
def serial_truth() -> dict[str, int]:
    """Run the corpus one task at a time. The answer the world should reach.

    No overlap, no redelivery, no lock, no crash: every task applied exactly
    once, in index order. Everything else in this package is scored against
    this dict and never against a log the run wrote about itself.
    """
    values = {name: 0 for name in RESOURCES}
    for task in corpus():
        values[task.resource] = values[task.resource] + task.delta
    return values


@lru_cache(maxsize=None)
def corpus_stats() -> dict:
    """What is in the corpus, before anything runs."""
    tasks = corpus()
    services = sorted(t.service for t in tasks)
    per_resource: dict[str, int] = {}
    per_tenant: dict[str, int] = {}
    for t in tasks:
        per_resource[t.resource] = per_resource.get(t.resource, 0) + 1
        per_tenant[t.tenant] = per_tenant.get(t.tenant, 0) + 1
    irreversible = [t for t in tasks if t.irreversible]
    slow = [t for t in tasks if t.slow]
    return {
        "tasks": len(tasks),
        "tenants": len(TENANTS),
        "resources": len(RESOURCES),
        "kinds": len(KINDS),
        "total_service_ticks": sum(services),
        "mean_service": sum(services) / float(len(services)),
        "median_service": services[len(services) // 2],
        "min_service": services[0],
        "max_service": services[-1],
        "p90_service": services[int(0.90 * (len(services) - 1))],
        "p99_service": services[int(0.99 * (len(services) - 1))],
        "slow_tasks": len(slow),
        "slow_share": len(slow) / float(len(tasks)),
        "irreversible": len(irreversible),
        "irreversible_share": len(irreversible) / float(len(tasks)),
        "hottest_resource": max(sorted(per_resource), key=lambda k: per_resource[k]),
        "hottest_resource_tasks": max(per_resource.values()),
        "hottest_resource_share": max(per_resource.values()) / float(len(tasks)),
        "tasks_per_resource": {k: per_resource[k] for k in sorted(per_resource)},
        "tasks_per_tenant": {k: per_tenant[k] for k in sorted(per_tenant)},
        "largest_tenant": max(sorted(per_tenant), key=lambda k: per_tenant[k]),
        "largest_tenant_share": max(per_tenant.values()) / float(len(tasks)),
        "expected_total": sum(serial_truth().values()),
    }


def service_over(lease: int) -> int:
    """How many tasks take longer than this lease **with nothing in the way**.

    The floor on false redeliveries: a message whose work cannot finish inside
    the lease will be redelivered even on an idle, uncontended, crash-free
    system. Blocking on a lock only adds to it.
    """
    return sum(1 for t in corpus() if t.service > lease)


__all__ = [
    "RESOURCES",
    "RESOURCE_WEIGHTS",
    "TENANTS",
    "TENANT_WEIGHTS",
    "KINDS",
    "KIND_NAMES",
    "IRREVERSIBILITY",
    "TASK_COUNT",
    "FAST_MIN",
    "FAST_MAX",
    "SLOW_PERCENT",
    "SLOW_MIN_MULTIPLE",
    "SLOW_MAX_MULTIPLE",
    "CRASH_PERCENT",
    "Task",
    "corpus",
    "by_id",
    "crashes",
    "crash_tick",
    "serial_truth",
    "corpus_stats",
    "service_over",
]
