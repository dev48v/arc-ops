"""One budget, N workers, and the same race L0 already fought over a key.

A cap is shared state that every worker reads and every worker writes, so the
moment there is more than one worker the check and the act are two operations
with a gap between them. Eight workers each asking "is there room for two
hundred cents in a thousand-cent budget" all read the same zero and all get the
same yes. Nothing is wrong with any single decision; the sum is wrong.

This is L0 claim race with money instead of an idempotency key, and the harness
is deliberately the same: a :class:`threading.Barrier` forces every worker to
read before any worker writes, so the failure is **deterministic** and the test
suite can assert on the number instead of skipping it as flaky.

Two things go wrong rather than one, and the second is the nastier:

* the budget is **overspent**, because every check passed;
* the budget counter is **wrong afterwards**, because the writes clobbered each
  other. The overspend does not show up on the very dashboard installed to catch
  it, so a naive shared counter fails silently in exactly the way this series
  exists to remove.

Three meters are compared. The atomic one is the fix. The sharded one is the
plausible fix, and it is measured because it is worth knowing what it costs:
dividing the budget by the worker count removes the race by making the budget
unusable, turning a 60% overspend into a 100% under-spend with the identical
work refused.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

#: The three meters, in the order the level presents them.
METERS: tuple[str, ...] = ("check_then_act", "atomic", "sharded")


class CostMeter:
    """Interface. ``reserve`` is the whole surface, and where the race lives."""

    name = "meter"

    def __init__(self, cap: int, workers: int = 1) -> None:
        self.cap = int(cap)
        self.workers = int(workers)
        #: what actually left the building. Incremented under its own lock and
        #: used only for measurement -- the meter never reads it, exactly as L0
        #: keeps its answer key away from its handlers.
        self.committed = 0
        self._truth = threading.Lock()

    def reserve(self, amount: int, worker: int) -> bool:  # pragma: no cover - interface
        raise NotImplementedError

    @property
    def counter(self) -> int:  # pragma: no cover - interface
        """What the meter believes it has spent. Not always the truth."""
        raise NotImplementedError

    def _commit(self, amount: int) -> None:
        with self._truth:
            self.committed += amount


class NaiveCostMeter(CostMeter):
    """THE CONTROL. Read, decide, write -- the shape every first draft has.

    ``interleave_hook`` is the seam the harness holds open. An atomic meter has no
    such seam because its read and its write are one operation, which is the only
    difference between this class and the next one.
    """

    name = "check_then_act"

    def __init__(self, cap: int, workers: int = 1) -> None:
        super().__init__(cap, workers)
        self._spend = 0
        self.interleave_hook: Optional[Callable[[int], None]] = None

    @property
    def counter(self) -> int:
        return self._spend

    def reserve(self, amount: int, worker: int) -> bool:
        current = self._spend  # read
        if self.interleave_hook is not None:
            self.interleave_hook(worker)  # every other worker reads here too
        if current + amount <= self.cap:  # decide
            self._spend = current + amount  # write, clobbering whoever wrote first
            self._commit(amount)
            return True
        return False


class AtomicCostMeter(CostMeter):
    """The fix: reserve inside one critical section. Read and write are one act.

    Same three lines, one mutex, and the sum is exactly right. In a real system
    the mutex is ``UPDATE budget SET spent = spent + ? WHERE spent + ? <= cap``
    and the atomicity comes from the database rather than from Python -- which is
    the same substitution L0 makes between its memory store and its sqlite one.
    """

    name = "atomic"

    def __init__(self, cap: int, workers: int = 1) -> None:
        super().__init__(cap, workers)
        self._spend = 0
        self._lock = threading.Lock()

    @property
    def counter(self) -> int:
        return self._spend

    def reserve(self, amount: int, worker: int) -> bool:
        with self._lock:
            if self._spend + amount > self.cap:
                return False
            self._spend += amount
            self._commit(amount)
            return True


class ShardedCostMeter(CostMeter):
    """The plausible fix: give each worker ``cap // workers`` and share nothing.

    There is genuinely no race -- there is no shared state to race over. What
    there is instead is a budget that cannot fund a call it could easily afford,
    because the money is in somebody else pocket. Measured rather than dismissed,
    because it is the design most teams reach for first.
    """

    name = "sharded"

    def __init__(self, cap: int, workers: int = 1) -> None:
        super().__init__(cap, workers)
        self.share = cap // max(1, workers)
        self._spends = [0] * max(1, workers)

    @property
    def counter(self) -> int:
        return sum(self._spends)

    def reserve(self, amount: int, worker: int) -> bool:
        slot = worker % len(self._spends)
        if self._spends[slot] + amount > self.share:
            return False
        self._spends[slot] += amount
        self._commit(amount)
        return True


METER_CLASSES: dict[str, type[CostMeter]] = {
    "check_then_act": NaiveCostMeter,
    "atomic": AtomicCostMeter,
    "sharded": ShardedCostMeter,
}


@dataclass
class RaceResult:
    """One race. ``committed`` is the truth; ``counter`` is what the meter says."""

    meter: str
    workers: int
    cap: int
    cost_each: int
    admitted: int = 0
    refused: int = 0
    committed: int = 0
    counter: int = 0
    errors: int = 0
    order: list[str] = field(default_factory=list)

    @property
    def overspend(self) -> int:
        return max(0, self.committed - self.cap)

    @property
    def underspend(self) -> int:
        """Budget left unspent while work was being refused. The sharded failure."""
        return max(0, self.cap - self.committed) if self.refused else 0

    @property
    def report_error(self) -> int:
        """Cents the meter own counter is wrong by. The silent half of the bug."""
        return self.committed - self.counter

    @property
    def exact(self) -> bool:
        """No overspend, no wrongly-refused work, and the counter tells the truth."""
        return self.overspend == 0 and self.report_error == 0 and self.underspend < self.cost_each

    def as_dict(self) -> dict[str, Any]:
        return {
            "meter": self.meter,
            "workers": self.workers,
            "cap": self.cap,
            "cost_each": self.cost_each,
            "admitted": self.admitted,
            "refused": self.refused,
            "committed": self.committed,
            "counter": self.counter,
            "overspend": self.overspend,
            "underspend": self.underspend,
            "report_error": self.report_error,
            "exact": self.exact,
            "budget_used": round(self.committed / self.cap, 4) if self.cap else 0.0,
        }


def race_budget(
    meter_name: str = "check_then_act",
    *,
    cap: int = 1000,
    workers: int = 8,
    cost_each: int = 200,
    timeout: float = 5.0,
    force_interleave: bool = True,
) -> RaceResult:
    """Have ``workers`` threads each try to spend ``cost_each`` from one budget.

    With ``force_interleave`` the check-then-act gap is held open until every
    worker has read, which is the worst-case scheduling a real thread pool will
    eventually hand you. The atomic meter is unaffected because it has no gap.
    """
    if meter_name not in METER_CLASSES:
        raise KeyError("meter = %r; options are %s" % (meter_name, ", ".join(METERS)))
    meter = METER_CLASSES[meter_name](cap, workers)
    result = RaceResult(meter=meter.name, workers=workers, cap=cap, cost_each=cost_each)
    lock = threading.Lock()
    start = threading.Barrier(workers, timeout=timeout)
    gap = threading.Barrier(workers, timeout=timeout)

    if force_interleave and hasattr(meter, "interleave_hook"):
        def hook(_worker: int) -> None:
            try:
                gap.wait()
            except threading.BrokenBarrierError:  # pragma: no cover - defensive
                pass

        meter.interleave_hook = hook  # type: ignore[attr-defined]

    def worker(index: int) -> None:
        try:
            start.wait()
            allowed = meter.reserve(cost_each, index)
            with lock:
                if allowed:
                    result.admitted += 1
                    result.order.append("spend-%d" % index)
                else:
                    result.refused += 1
                    result.order.append("refused-%d" % index)
        except Exception:  # pragma: no cover - surfaced through result.errors
            with lock:
                result.errors += 1

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=timeout + 1.0)

    if force_interleave and hasattr(meter, "interleave_hook"):
        meter.interleave_hook = None  # type: ignore[attr-defined]
    result.committed = meter.committed
    result.counter = meter.counter
    return result


def compare_meters(
    *, cap: int = 1000, workers: int = 8, cost_each: int = 200
) -> dict[str, RaceResult]:
    """The identical race against all three meters."""
    return {
        name: race_budget(name, cap=cap, workers=workers, cost_each=cost_each)
        for name in METERS
    }


def sweep_workers(
    *,
    cap: int = 1000,
    cost_each: int = 200,
    counts: tuple[int, ...] = (2, 3, 4, 5, 6, 8, 12, 16),
) -> list[dict[str, Any]]:
    """Turn the worker count up and watch the two failures move in opposite ways.

    The naive overspend grows linearly with the worker count -- it is literally
    ``(N - cap // cost) * cost``. The sharded under-spend appears the moment
    ``cap // N`` drops below one call and then swallows the entire budget. The
    atomic column does not move, which is what a control being load-bearing looks
    like from the other side.
    """
    rows: list[dict[str, Any]] = []
    for n in counts:
        results = compare_meters(cap=cap, workers=n, cost_each=cost_each)
        rows.append({
            "workers": n,
            "share": cap // n,
            "naive_committed": results["check_then_act"].committed,
            "naive_overspend": results["check_then_act"].overspend,
            "naive_report_error": results["check_then_act"].report_error,
            "atomic_committed": results["atomic"].committed,
            "atomic_overspend": results["atomic"].overspend,
            "sharded_committed": results["sharded"].committed,
            "sharded_admitted": results["sharded"].admitted,
            "sharded_underspend": results["sharded"].underspend,
        })
    return rows


def sharding_cliff(
    *, cap: int = 1000, cost_each: int = 200, counts: tuple[int, ...] = (2, 3, 4, 5, 6, 8, 12, 16)
) -> dict[str, Any]:
    """The worker count at which a sharded budget stops being able to fund one call."""
    rows = sweep_workers(cap=cap, cost_each=cost_each, counts=counts)
    dead = [r["workers"] for r in rows if r["sharded_admitted"] == 0]
    return {
        "cap": cap,
        "cost_each": cost_each,
        "cliff_at_workers": dead[0] if dead else 0,
        "predicted_cliff": cap // cost_each + 1,
        "worker_counts_with_a_dead_budget": dead,
        "rows": rows,
    }
