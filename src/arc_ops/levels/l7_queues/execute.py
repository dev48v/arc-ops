"""The run: workers, ticks, and the only place any of this actually happens.

One integer clock, one pass per tick, and a fixed order inside the tick so the
same configuration produces the same interleaving forever:

1. **finish or die.** An execution that reaches its finish tick reads nothing
   more, applies its write and acknowledges. An execution that reaches its
   *death* tick applies nothing, acknowledges nothing and says nothing -- the
   worker restarts and is free again. The advisory lock it held is released,
   because a lock held by a dead session is released by every real database
   that offers one.
2. **expire.** Every lease past its deadline is redelivered or dead-lettered.
   The execution that owned it is **not cancelled**, because in a real system
   there is nobody to cancel it: the worker holding it has no idea the lease
   went.
3. **dispatch.** Blocked workers retry the lock first, then idle workers take a
   message. Taking a message starts the lease whether the worker can start work
   or not, which is the detail that turns contention into redelivery.

That third point is the mechanism behind the level's result, so it is worth
saying plainly: **the visibility timeout starts when the message is received,
not when the work starts.** A worker that receives a message and then waits for
a lock is burning its lease doing nothing.

A crashed execution and a slow execution are the same event as far as the
broker is concerned. :func:`run` knows which is which -- it drew them -- so it
can label every redelivery ``true`` (the owner was dead, the redelivery
rescued the work) or ``false`` (the owner was alive and about to finish, so the
redelivery bought a second execution of work already in flight). Nothing in a
real broker can make that distinction, which is the point of measuring it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from .broker import Broker
from .interleave import World, audit
from .locks import ON_CONFLICT, ResourceLocks
from .work import Task, by_id, corpus, crash_tick, crashes

#: The reference worker pool. Six is enough to contend and small enough to read.
REFERENCE_WORKERS = 6

#: The reference visibility timeout and redelivery limit, both from config.yaml.
REFERENCE_LEASE = 30
REFERENCE_MAX_REDELIVERIES = 5

#: A run that has not finished by here is a bug, not a slow run.
HORIZON = 400000


@dataclass
class Execution:
    """One worker's attempt at one delivery of one task."""

    task: Task
    worker: int
    delivery: int
    started: int
    read_value: int
    read_version: int
    finish_at: int
    dies: bool
    dies_at: int

    @property
    def alive_forever(self) -> bool:
        """Will this execution reach its write? Known in advance, by design."""
        return not self.dies


@dataclass
class Worker:
    """Idle, blocked on a lock while holding a message, or running."""

    index: int
    holding: Optional[tuple[str, int]] = None
    running: Optional[Execution] = None
    blocked_since: int = 0
    busy_ticks: int = 0
    blocked_ticks: int = 0

    @property
    def idle(self) -> bool:
        return self.running is None and self.holding is None


@dataclass
class Trace:
    """Everything the run saw that the broker could not have."""

    starts: int = 0
    deaths: int = 0
    completions: int = 0
    completions_without_a_lease: int = 0
    true_redeliveries: int = 0
    false_redeliveries_running: int = 0
    false_redeliveries_blocked: int = 0
    double_execution_events: int = 0
    peak_concurrent_executions: int = 0
    skips: int = 0
    first_apply: dict[str, int] = field(default_factory=dict)
    last_apply: dict[str, int] = field(default_factory=dict)
    concurrent_task_ids: list[str] = field(default_factory=list)

    @property
    def false_redeliveries(self) -> int:
        return self.false_redeliveries_running + self.false_redeliveries_blocked


def run(*, lease_seconds: int, max_redeliveries: int,
        workers: int = REFERENCE_WORKERS, locking: bool = False,
        on_conflict: str = "block", scheduler: str = "fifo",
        seen: Optional[Callable[[str], bool]] = None,
        horizon: int = HORIZON) -> dict:
    """Run the whole corpus once and return what the queue believed, what the
    world contains, and the subtraction between them.

    ``seen`` is L7's door onto L0: a callable that answers *have I applied this
    intent already?* and, by answering, claims it. :mod:`.dedupe` supplies one
    backed by L0's real store. Passing ``None`` is the default everywhere on
    this level, because it is the default everywhere else too.
    """
    if workers < 1:
        raise ValueError("a worker pool of zero drains nothing")
    if on_conflict not in ON_CONFLICT:
        raise KeyError("on_conflict = %r; options are %s"
                       % (on_conflict, ", ".join(ON_CONFLICT)))

    broker = Broker(lease_seconds=lease_seconds, max_redeliveries=max_redeliveries,
                    scheduler=scheduler)
    broker.submit_all()
    locks = ResourceLocks(enabled=locking)
    world = World()
    pool = [Worker(index=i) for i in range(workers)]
    trace = Trace()
    tasks = by_id()
    live: dict[str, list[Execution]] = {}

    def start(worker: Worker, task_id: str, delivery: int, now: int) -> None:
        task = tasks[task_id]
        value, version = world.read(task.resource)
        dies = crashes(task_id, delivery)
        execution = Execution(
            task=task, worker=worker.index, delivery=delivery, started=now,
            read_value=value, read_version=version, finish_at=now + task.service,
            dies=dies, dies_at=now + crash_tick(task, delivery))
        others = live.setdefault(task_id, [])
        if others:
            trace.double_execution_events += 1
            trace.concurrent_task_ids.append(task_id)
        others.append(execution)
        worker.running = execution
        worker.holding = None
        trace.starts += 1
        running_now = sum(len(live[key]) for key in sorted(live))
        if running_now > trace.peak_concurrent_executions:
            trace.peak_concurrent_executions = running_now

    def retire(worker: Worker, execution: Execution) -> None:
        remaining = [e for e in live.get(execution.task.task_id, [])
                     if e is not execution]
        if remaining:
            live[execution.task.task_id] = remaining
        else:
            live.pop(execution.task.task_id, None)
        locks.release(execution.task.resource, worker.index)
        worker.running = None

    tick = 0
    while tick <= horizon:
        # 1. finish or die
        for worker in pool:
            execution = worker.running
            if execution is None:
                continue
            if execution.dies and tick >= execution.dies_at:
                trace.deaths += 1
                retire(worker, execution)
                continue
            if tick >= execution.finish_at:
                task_id = execution.task.task_id
                suppress = bool(seen and seen(task_id))
                world.write(tick=tick, task_id=task_id,
                            resource=execution.task.resource, worker=worker.index,
                            delivery=execution.delivery,
                            read_value=execution.read_value,
                            read_version=execution.read_version,
                            delta=execution.task.delta, suppress=suppress)
                if not suppress:
                    trace.first_apply.setdefault(task_id, tick)
                    trace.last_apply[task_id] = tick
                trace.completions += 1
                if not broker.ack(task_id):
                    trace.completions_without_a_lease += 1
                retire(worker, execution)

        # 2. expire: label each one by what the broker could not have known
        blocked_on = {w.holding[0] for w in pool if w.holding is not None}
        for message in broker.expire(tick):
            owners = live.get(message.task_id, [])
            if owners and not all(o.dies for o in owners):
                trace.false_redeliveries_running += 1
            elif message.task_id in blocked_on:
                trace.false_redeliveries_blocked += 1
            else:
                trace.true_redeliveries += 1

        # 3. dispatch
        for worker in pool:
            if worker.holding is not None:
                task_id, delivery = worker.holding
                task = tasks[task_id]
                if locks.acquire(task.resource, worker.index):
                    start(worker, task_id, delivery, tick)
                else:
                    worker.blocked_ticks += 1
                    locks.blocked_ticks += 1
                    if on_conflict == "skip":
                        worker.holding = None
                        trace.skips += 1
                        broker.nack(task_id, delivery)
                continue
            if worker.running is not None:
                continue
            message = broker.take(worker.index, tick)
            if message is None:
                continue
            task = tasks[message.task_id]
            if not locking or locks.acquire(task.resource, worker.index):
                start(worker, message.task_id, message.delivery, tick)
            elif on_conflict == "block":
                worker.holding = (message.task_id, message.delivery)
                worker.blocked_since = tick
                worker.blocked_ticks += 1
                locks.blocked_ticks += 1
            else:
                trace.skips += 1
                broker.nack(message.task_id, message.delivery)

        for worker in pool:
            if worker.running is not None:
                worker.busy_ticks += 1

        busy = any(w.running is not None or w.holding is not None for w in pool)
        if broker.empty() and not busy:
            break
        tick += 1

    row = audit(world, [m.task_id for m in broker.dead_letters])
    row["makespan"] = tick
    row["horizon_hit"] = tick > horizon
    row["broker"] = broker.report()
    row["locks"] = locks.report()
    row["starts"] = trace.starts
    row["deaths"] = trace.deaths
    row["completions"] = trace.completions
    row["completions_without_a_lease"] = trace.completions_without_a_lease
    row["true_redeliveries"] = trace.true_redeliveries
    row["false_redeliveries"] = trace.false_redeliveries
    row["false_redeliveries_running"] = trace.false_redeliveries_running
    row["false_redeliveries_blocked"] = trace.false_redeliveries_blocked
    row["double_execution_events"] = trace.double_execution_events
    row["peak_concurrent_executions"] = trace.peak_concurrent_executions
    row["skips"] = trace.skips
    row["blocked_ticks"] = locks.blocked_ticks
    row["busy_ticks"] = sum(w.busy_ticks for w in pool)
    row["utilisation"] = (sum(w.busy_ticks for w in pool)
                          / float(max(1, tick) * len(pool)))
    row["first_apply"] = dict(sorted(trace.first_apply.items()))
    row["redeliveries"] = broker.redeliveries
    row["dead_letters"] = len(broker.dead_letters)
    row["false_redelivery_share"] = (trace.false_redeliveries / float(broker.redeliveries)
                                     if broker.redeliveries else 0.0)
    return row


def reference_run(**overrides: object) -> dict:
    """The configuration every headline on this level is quoted at."""
    kwargs: dict = {
        "lease_seconds": REFERENCE_LEASE,
        "max_redeliveries": REFERENCE_MAX_REDELIVERIES,
        "workers": REFERENCE_WORKERS,
        "locking": False,
        "on_conflict": "block",
        "scheduler": "fifo",
    }
    kwargs.update(overrides)
    return run(**kwargs)  # type: ignore[arg-type]


def control_run(**overrides: object) -> dict:
    """THE control named in the spec: a lease-free worker pool, same queue.

    No visibility timeout, so nothing is ever redelivered and nothing is ever
    dead-lettered. Every message is delivered exactly once and a worker that
    dies takes its task with it. It is the honest floor for every redelivery
    number here, and the only configuration on the level whose *duplicate*
    count is zero by construction.
    """
    kwargs: dict = {
        "lease_seconds": 0,
        "max_redeliveries": REFERENCE_MAX_REDELIVERIES,
        "workers": REFERENCE_WORKERS,
        "locking": False,
        "on_conflict": "block",
        "scheduler": "fifo",
    }
    kwargs.update(overrides)
    return run(**kwargs)  # type: ignore[arg-type]


def tasks_in_index_order() -> tuple[Task, ...]:
    """The corpus, for callers that want it without importing :mod:`.work`."""
    return corpus()


__all__ = [
    "REFERENCE_WORKERS",
    "REFERENCE_LEASE",
    "REFERENCE_MAX_REDELIVERIES",
    "HORIZON",
    "Execution",
    "Worker",
    "Trace",
    "run",
    "reference_run",
    "control_run",
    "tasks_in_index_order",
]
