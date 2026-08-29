"""The world the work touches, the one line that changes it, and what got lost.

Every task on this level is a read-modify-write: read the value, add ``delta``,
write it back. It is the smallest shape of work an interleaving can corrupt, and
it is what "increment the counter", "append to the list" and "update the record"
all are underneath.

:class:`World` gives each resource a value and a **version**. A write carries
the version its read saw. If the stored version has moved on, somebody else's
write landed in between and is about to be overwritten: that is a **lost
update**, and the number of writes it destroys is exactly the version
difference. No sampling, no estimate -- an integer.

Two kinds of wrong end up in the same final number and they are not the same
problem:

* a **lost update** is two *different* tasks on one resource. An idempotency key
  cannot see it, because both intents are genuine and distinct. Only mutual
  exclusion removes it.
* a **duplicate apply** is the *same* task written twice, because the broker
  redelivered a message whose first execution was still running. A lock does
  not remove it -- the two executions are serialised, and both still apply.
  Only an idempotency key removes it.

That is L0's key arriving through L7's door and covering exactly half the
damage, and :mod:`.dedupe` measures the two-by-two.

:meth:`World.write` is the only method in the package that changes a value, and
:func:`~.locks.one_lease` proves there is exactly one call site for it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .work import RESOURCES, corpus, serial_truth


@dataclass(frozen=True)
class Write:
    """One completed read-modify-write, and everything it clobbered."""

    tick: int
    task_id: str
    resource: str
    worker: int
    delivery: int
    read_value: int
    read_version: int
    stored_version: int
    delta: int
    result: int
    suppressed: bool

    @property
    def clobbered(self) -> int:
        """How many other writes this one destroyed. Zero is the good number."""
        if self.suppressed:
            return 0
        return max(0, self.stored_version - self.read_version)


@dataclass
class World:
    """Eight resources, their versions, and an append-only list of writes."""

    values: dict[str, int] = field(default_factory=lambda: {r: 0 for r in RESOURCES})
    versions: dict[str, int] = field(default_factory=lambda: {r: 0 for r in RESOURCES})
    applies: dict[str, int] = field(default_factory=dict)
    suppressed: int = 0
    writes: list[Write] = field(default_factory=list)

    def read(self, resource: str) -> tuple[int, int]:
        """The value and the version, together. Taken at the START of the work."""
        return self.values[resource], self.versions[resource]

    def write(self, *, tick: int, task_id: str, resource: str, worker: int,
              delivery: int, read_value: int, read_version: int, delta: int,
              suppress: bool = False) -> Write:
        """THE line. One call site in the package, and this is what it does.

        ``suppress`` is the idempotency key saying it has seen this intent
        before. The write is recorded and does not land, so a suppressed
        duplicate is still visible in the audit rather than disappearing.
        """
        stored = self.versions[resource]
        record = Write(tick=tick, task_id=task_id, resource=resource, worker=worker,
                       delivery=delivery, read_value=read_value,
                       read_version=read_version, stored_version=stored, delta=delta,
                       result=read_value + delta, suppressed=suppress)
        self.writes.append(record)
        if suppress:
            self.suppressed += 1
            return record
        self.values[resource] = read_value + delta
        self.versions[resource] = stored + 1
        self.applies[task_id] = self.applies.get(task_id, 0) + 1
        return record


def audit(world: World, dead_lettered: Optional[list] = None) -> dict:
    """Score a finished world against the serial answer, and against nothing else.

    Every rate here is denominated in TASKS, because a task nobody ran is a
    task nobody ran whether or not a message for it exists. The broker's own
    numbers live in :meth:`~.broker.Broker.report` and are deliberately kept
    apart from these, so the gap between what the queue believes and what the
    world contains is a subtraction anybody can do.
    """
    truth = serial_truth()
    tasks = corpus()
    dead = set(dead_lettered or ())

    applied_once = [t for t in tasks if world.applies.get(t.task_id, 0) == 1]
    never = [t for t in tasks if world.applies.get(t.task_id, 0) == 0]
    twice = [t for t in tasks if world.applies.get(t.task_id, 0) > 1]

    lost = sum(w.clobbered for w in world.writes)
    lost_by_resource: dict[str, int] = {}
    for w in world.writes:
        if w.clobbered:
            lost_by_resource[w.resource] = lost_by_resource.get(w.resource, 0) + w.clobbered

    error = sum(abs(world.values[r] - truth[r]) for r in RESOURCES)
    corrupted = sorted(r for r in RESOURCES if world.values[r] != truth[r])

    dead_but_applied = sorted(t.task_id for t in tasks
                              if t.task_id in dead and world.applies.get(t.task_id, 0) > 0)
    dead_and_lost = sorted(t.task_id for t in tasks
                           if t.task_id in dead and world.applies.get(t.task_id, 0) == 0)

    irreversible = [t for t in tasks if t.irreversible]
    irreversible_wrong = [t for t in irreversible
                          if world.applies.get(t.task_id, 0) != 1]

    return {
        "tasks": len(tasks),
        "applied_exactly_once": len(applied_once),
        "never_applied": len(never),
        "never_applied_ids": sorted(t.task_id for t in never),
        "applied_more_than_once": len(twice),
        "duplicate_applies": sum(max(0, world.applies.get(t.task_id, 0) - 1)
                                 for t in tasks),
        "suppressed_writes": world.suppressed,
        "writes": len(world.writes),
        "lost_updates": lost,
        "lost_updates_by_resource": {k: lost_by_resource[k]
                                     for k in sorted(lost_by_resource)},
        "worst_resource": (max(sorted(lost_by_resource),
                               key=lambda k: lost_by_resource[k])
                           if lost_by_resource else None),
        "state_error": error,
        "expected_total": sum(truth.values()),
        "observed_total": sum(world.values[r] for r in RESOURCES),
        "resources_corrupted": len(corrupted),
        "corrupted_resources": corrupted,
        "correct": error == 0,
        "exactly_once_rate": len(applied_once) / float(len(tasks)),
        "irreversible": len(irreversible),
        "irreversible_wrong": len(irreversible_wrong),
        "irreversible_wrong_rate": len(irreversible_wrong) / float(len(irreversible)),
        "dead_lettered": len(dead),
        "dead_lettered_but_applied": len(dead_but_applied),
        "dead_lettered_but_applied_ids": dead_but_applied,
        "dead_lettered_and_really_lost": len(dead_and_lost),
        "the_dead_letter_queue_overstates_loss": len(dead_but_applied) > 0,
    }


def damage(row: dict) -> int:
    """One number for how wrong the world is. Writes destroyed plus work lost.

    Deliberately crude and deliberately stated: a lost update and a task that
    never ran are both one unit of *a write that should exist and does not*.
    Duplicate applies are counted separately rather than folded in, because
    whether a second charge is worse than a missing one is a decision about
    the business and not one this package is entitled to make.
    """
    return int(row["lost_updates"]) + int(row["never_applied"])


__all__ = ["Write", "World", "audit", "damage"]
