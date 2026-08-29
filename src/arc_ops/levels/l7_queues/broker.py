"""The queue, the lease, and the question the broker is not able to ask.

A broker on this level does four things, and every one of them is a belief
rather than an observation:

* it hands a message to a worker and starts a **visibility timeout** -- the
  lease. For ``lease_seconds`` ticks no other worker will be given that message.
* when the lease expires with no acknowledgement, it **redelivers**: the message
  goes back on the queue with its delivery count raised by one.
* past ``max_redeliveries`` it stops, and the message goes to the **dead-letter
  queue**.
* it counts all of that, and every counter it keeps is denominated in
  *deliveries*.

The load-bearing sentence of the whole level is this one: **a lease expiring
means the worker did not acknowledge, and there are exactly two reasons for
that -- the worker died, or the worker is still working.** The broker cannot
tell them apart, because the difference between them is in the future. It
therefore cannot avoid redelivering live work; it can only choose how much of
it to redeliver, by choosing a constant.

Two things follow, and both are measured in :mod:`.complete` rather than
asserted here:

* the lease is a **timeout on the service time**, so the share of redeliveries
  that are false is a property of the service-time tail and not of the crash
  rate at all.
* a dead letter is **not a record that the work did not happen**. The broker
  gives up on a message; the execution it gave up on is still running, and will
  still write. :func:`~.complete.the_dead_letter_queue_is_not_a_list_of_lost_work`
  counts how often that is the case.

:class:`Broker` holds no clock. Every method takes ``now``, which is an integer
tick supplied by :mod:`.execute`. That is what makes a level about concurrency
reproducible: nothing here can observe real time, and :func:`~.locks.one_lease`
proves it by parsing the package.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .work import Task, by_id, corpus

#: The two orders a queue can serve. ``fifo`` is arrival order. ``fair`` is
#: round-robin across tenants, which is what every multi-tenant queue reaches
#: for and which divides the service by *tenant* rather than by importance.
SCHEDULERS: tuple[str, ...] = ("fifo", "fair")


@dataclass(frozen=True)
class Message:
    """A task id and how many times it has been handed out. Nothing else.

    The broker knows this much and no more. It does not know how long the work
    takes, whether an earlier delivery is still running, or what the work
    touches -- and each of those three is the answer to a question it is about
    to get wrong.
    """

    task_id: str
    delivery: int


@dataclass
class Lease:
    """One outstanding delivery. Expires at a tick, whatever is happening."""

    task_id: str
    delivery: int
    worker: int
    started: int
    expires: int


@dataclass
class Broker:
    """A queue with visibility timeouts, and a full account of its own beliefs.

    ``lease_seconds`` of ``0`` selects the level's named control: no lease at
    all. A message handed out is gone, whatever happens to it, and nothing is
    ever redelivered. It is the honest floor for every redelivery number here,
    and it is also what a queue looks like when somebody sets the visibility
    timeout to the largest value the system allows and calls it solved.
    """

    lease_seconds: int
    max_redeliveries: int
    scheduler: str = "fifo"
    pending: list[Message] = field(default_factory=list)
    leases: dict[str, Lease] = field(default_factory=dict)
    dead_letters: list[Message] = field(default_factory=list)
    deliveries: int = 0
    redeliveries: int = 0
    expiries: int = 0
    nacks: int = 0
    max_inflight: int = 0
    #: Highest delivery number any message ever reached.
    deepest_delivery: int = 1
    _rotation: int = 0

    @property
    def leasing(self) -> bool:
        """Whether this broker has a visibility timeout at all."""
        return self.lease_seconds > 0

    def submit_all(self) -> None:
        """Load the corpus in index order. One message per task, delivery 1."""
        for task in corpus():
            self.pending.append(Message(task_id=task.task_id, delivery=1))

    def empty(self) -> bool:
        return not self.pending and not self.leases

    # -- the one place a message leaves the queue --------------------------
    def take(self, worker: int, now: int) -> Optional[Message]:
        """Hand out the next message, and start its lease. THE door.

        There is exactly one call site for this in the package, in
        :func:`~.execute.run`, and :func:`~.locks.one_lease` proves it. A second
        way to take work off a queue is how a system ends up with two
        deliveries nobody counted.
        """
        if not self.pending:
            return None
        index = self._choose()
        message = self.pending.pop(index)
        self.deliveries += 1
        if message.delivery > 1:
            self.redeliveries += 1
        if message.delivery > self.deepest_delivery:
            self.deepest_delivery = message.delivery
        if self.leasing:
            self.leases[message.task_id] = Lease(
                task_id=message.task_id, delivery=message.delivery, worker=worker,
                started=now, expires=now + self.lease_seconds)
            if len(self.leases) > self.max_inflight:
                self.max_inflight = len(self.leases)
        return message

    def _choose(self) -> int:
        """Which pending message goes next, under the configured scheduler."""
        if self.scheduler == "fifo" or len(self.pending) == 1:
            return 0
        index_of = by_id()
        tenants = sorted({index_of[m.task_id].tenant for m in self.pending})
        wanted = tenants[self._rotation % len(tenants)]
        self._rotation += 1
        for index, message in enumerate(self.pending):
            if index_of[message.task_id].tenant == wanted:
                return index
        return 0

    def ack(self, task_id: str) -> bool:
        """The worker finished and said so. Returns whether a lease was there.

        ``False`` means the lease had already expired and the message is back
        on the queue -- or already dead-lettered. The worker has no way to find
        that out before it happens, which is why the write it just performed
        cannot be taken back.
        """
        if task_id in self.leases:
            del self.leases[task_id]
            return True
        return False

    def nack(self, task_id: str, delivery: int) -> Optional[Message]:
        """The worker handed the message straight back. ``on_conflict: skip``.

        The delivery count still goes up, because a broker cannot tell a
        deliberate hand-back from a crash -- and that is the whole cost of
        ``skip``: a message bounced enough times on a busy resource reaches
        ``max_redeliveries`` and is dead-lettered without a single worker
        having failed at anything.
        """
        self.leases.pop(task_id, None)
        self.nacks += 1
        if delivery >= self.max_redeliveries + 1:
            message = Message(task_id, delivery)
            self.dead_letters.append(message)
            return None
        message = Message(task_id, delivery + 1)
        self.pending.append(message)
        return message

    def expire(self, now: int) -> list[Message]:
        """Every lease that has run out. Requeued, or dead-lettered.

        Returns the messages that were requeued, in task-id order so the result
        does not depend on a dict.
        """
        if not self.leasing:
            return []
        expired = [self.leases[key] for key in sorted(self.leases)
                   if self.leases[key].expires <= now]
        expired.sort(key=lambda lease: (lease.expires, lease.task_id))
        requeued: list[Message] = []
        for lease in expired:
            del self.leases[lease.task_id]
            self.expiries += 1
            if lease.delivery >= self.max_redeliveries + 1:
                self.dead_letters.append(Message(lease.task_id, lease.delivery))
                continue
            message = Message(lease.task_id, lease.delivery + 1)
            self.pending.append(message)
            requeued.append(message)
        return requeued

    def report(self) -> dict:
        """Everything this broker believes. Compare it with :mod:`.interleave`."""
        return {
            "scheduler": self.scheduler,
            "lease_seconds": self.lease_seconds,
            "max_redeliveries": self.max_redeliveries,
            "leasing": self.leasing,
            "deliveries": self.deliveries,
            "redeliveries": self.redeliveries,
            "expiries": self.expiries,
            "nacks": self.nacks,
            "dead_letters": len(self.dead_letters),
            "dead_lettered_ids": sorted(m.task_id for m in self.dead_letters),
            "deepest_delivery": self.deepest_delivery,
            "max_inflight": self.max_inflight,
            "outstanding_leases": len(self.leases),
            "queue_depth": len(self.pending),
        }


def redelivery_floor(lease_seconds: int, tasks: Optional[tuple[Task, ...]] = None) -> int:
    """How many messages this lease redelivers on an EMPTY, crash-free system.

    A lower bound with nothing else going on: no contention, no worker death,
    one worker per message. Every task whose service time exceeds the lease is
    redelivered, and every one of those redeliveries is false.
    """
    if lease_seconds <= 0:
        return 0
    return sum(1 for t in (tasks or corpus()) if t.service > lease_seconds)


__all__ = ["SCHEDULERS", "Message", "Lease", "Broker", "redelivery_floor"]
