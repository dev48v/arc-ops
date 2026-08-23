"""What a run is made of, priced in whole cents so nothing drifts between languages.

A cap can only stop a run at a boundary the run actually has, so the shape of
the work is not decoration -- it is the thing that decides what a cap can do.
Three nested boundaries exist and they are not interchangeable:

* a **run** is the task the operator asked for. It is the only unit that has a
  value: half a run is worth nothing to whoever asked for it.
* a **step** is one turn of the agent loop: think, call, observe.
* a **call** is one request to a model or a tool. Some calls stream, and a
  streaming call can be stopped between chunks. Some calls cannot.

That last distinction is the whole level in one attribute. ``interruptible``
splits a call into per-chunk billing units; an uninterruptible call is **one**
billing unit however large it is, because once it has started you are paying for
all of it whatever your cap says. And the expensive calls -- a bulk reprice, a
batch export, a long tool job -- are exactly the uninterruptible ones. A cap
checked at the finest granularity money can buy is therefore identical to a much
coarser one precisely where the money is, which is measured in :mod:`.meter`
rather than argued here.

Everything is an integer number of cents. No floats anywhere in the cost path:
the browser port of this file has to agree with it to the last cent, and IEEE
754 addition of tenths does not.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..l1_retry_budgets.rng import Lcg

#: Cost is in cents, always, everywhere on this level. A token is not a unit of
#: money, and converting one into the other is the price book job rather than the
#: cap -- a cap denominated in tokens cannot be compared against an invoice.
CENTS = "cents"


@dataclass(frozen=True)
class Call:
    """One request out of the process, and the smallest thing that costs money.

    ``chunks`` x ``cents_per_chunk`` is the price. ``interruptible`` says whether
    those chunks are separately abandonable: a streamed completion is billed as
    it arrives and can be cut off mid-flight, while a batch tool call bills once
    and cannot. The cap does not get a vote on that; the transport does.
    """

    name: str
    kind: str  # llm | tool
    chunks: int
    cents_per_chunk: int
    interruptible: bool
    #: money this call moves in the world, which is NOT what it costs to run.
    #: Kept separate because a resumed run must not move it twice -- the L0 door.
    effect_cents: int = 0

    def __post_init__(self) -> None:
        if self.chunks < 1:
            raise ValueError("a call bills at least one chunk")
        if self.cents_per_chunk < 0:
            raise ValueError("a negative price is not a price")
        if not self.interruptible and self.chunks != 1:
            raise ValueError(
                "an uninterruptible call has exactly one billing unit -- if it can be "
                "billed in pieces it can be stopped in pieces, and the difference "
                "between those two is what this level measures"
            )

    @property
    def cost(self) -> int:
        return self.chunks * self.cents_per_chunk

    @property
    def units(self) -> tuple[int, ...]:
        """The billing units, in order. THE definition of what a cap can split.

        An interruptible call is ``chunks`` units. An uninterruptible one is a
        single unit worth the whole call, which is why the finest cap in the
        world cannot stop it halfway.
        """
        if self.interruptible:
            return tuple(self.cents_per_chunk for _ in range(self.chunks))
        return (self.cost,)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "chunks": self.chunks,
            "cents_per_chunk": self.cents_per_chunk,
            "interruptible": self.interruptible,
            "cost": self.cost,
            "units": len(self.units),
            "effect_cents": self.effect_cents,
        }


@dataclass(frozen=True)
class Step:
    """One turn of the agent loop. A cap checked here cannot see inside it."""

    name: str
    calls: tuple[Call, ...]

    @property
    def cost(self) -> int:
        return sum(c.cost for c in self.calls)

    @property
    def units(self) -> tuple[int, ...]:
        out: list[int] = []
        for call in self.calls:
            out.extend(call.units)
        return tuple(out)

    @property
    def effect_cents(self) -> int:
        return sum(c.effect_cents for c in self.calls)


@dataclass(frozen=True)
class Run:
    """The task. The only unit with a value attached, and the only one nobody caps."""

    name: str
    steps: tuple[Step, ...]

    @property
    def cost(self) -> int:
        return sum(s.cost for s in self.steps)

    @property
    def units(self) -> tuple[int, ...]:
        out: list[int] = []
        for step in self.steps:
            out.extend(step.units)
        return tuple(out)

    @property
    def prefix(self) -> tuple[int, ...]:
        """Cumulative spend after each billing unit. The timeline a cap watches."""
        out: list[int] = []
        total = 0
        for unit in self.units:
            total += unit
            out.append(total)
        return tuple(out)

    @property
    def n_calls(self) -> int:
        return sum(len(s.calls) for s in self.steps)

    @property
    def effect_cents(self) -> int:
        return sum(s.effect_cents for s in self.steps)

    @property
    def atomic_cost(self) -> int:
        """How much of the bill sits in calls that cannot be interrupted."""
        return sum(c.cost for s in self.steps for c in s.calls if not c.interruptible)

    @property
    def largest_unit(self) -> int:
        """The best any cap can do is ``cap + largest_unit``. Nothing beats it."""
        return max(self.units)

    def step_cost(self, index: int) -> int:
        return self.steps[index].cost

    def cost_through_step(self, index: int) -> int:
        """Spend after ``index`` complete steps. Used by every resume calculation."""
        return sum(s.cost for s in self.steps[:index])

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "steps": len(self.steps),
            "calls": self.n_calls,
            "units": len(self.units),
            "cost": self.cost,
            "effect_cents": self.effect_cents,
            "largest_unit": self.largest_unit,
            "atomic_share": round(self.atomic_cost / self.cost, 4) if self.cost else 0.0,
        }


# ---------------------------------------------------------------------------
# the reference run
# ---------------------------------------------------------------------------
#: A month-end close, which is the shape most of these agents have: cheap
#: planning, a long cheap stream, then one uninterruptible tool call worth more
#: than everything before it put together, then more cheap streaming.
#:
#: Hand-written rather than generated so every number on the level page can be
#: read straight off the table. 741 cents, 8 calls, 72 billing units -- and 400
#: of the 741 sit in a single unit that no cap can split.
REFERENCE_RUN = Run(
    name="month_end_close",
    steps=(
        Step("plan", (Call("plan.llm", "llm", 8, 3, True),)),
        Step("fetch_ledger", (Call("ledger.read", "tool", 1, 5, False),)),
        Step(
            "reconcile",
            (
                Call("reconcile.llm", "llm", 20, 4, True),
                Call("reconcile.post_adjustment", "tool", 1, 12, False, 1500),
            ),
        ),
        Step(
            "reprice_catalogue",
            (
                # THE call this level is about: one unit, 400 cents, no way in.
                Call("catalogue.reprice", "tool", 1, 400, False, 9000),
                Call("reprice.explain", "llm", 10, 6, True),
            ),
        ),
        Step("draft_summary", (Call("summary.llm", "llm", 30, 5, True),)),
        Step("notify", (Call("notify.email", "tool", 1, 10, False, 200),)),
    ),
)


# ---------------------------------------------------------------------------
# the fleet
# ---------------------------------------------------------------------------
def make_run(index: int, *, seed: int = 20260824) -> Run:
    """One reproducible run. Integer draws only, so the browser port agrees exactly.

    The distribution is deliberately heavy-tailed on the tool side, because that
    is what makes a cap a hard problem. If every run cost the same, any cap would
    either pass everything or kill everything and there would be nothing to
    measure.
    """
    rng = Lcg(seed + index * 7919)
    steps: list[Step] = []
    for s in range(3 + rng.next_below(6)):  # 3..8 steps
        calls: list[Call] = []
        for c in range(1 + rng.next_below(3)):  # 1..3 calls
            name = "r%03d.s%d.c%d" % (index, s, c)
            if rng.next_below(100) < 60:
                chunks = 5 + rng.next_below(36)  # 5..40 chunks
                calls.append(Call(name, "llm", chunks, 2 + rng.next_below(5), True))
            else:
                heavy = rng.next_below(100) < 15
                cents = 200 + rng.next_below(301) if heavy else 20 + rng.next_below(80)
                calls.append(Call(name, "tool", 1, cents, False, 100 * (1 + rng.next_below(50))))
        steps.append(Step("r%03d.s%d" % (index, s), tuple(calls)))
    return Run("run-%03d" % index, tuple(steps))


def make_fleet(count: int = 200, *, seed: int = 20260824) -> tuple[Run, ...]:
    """The ``count`` runs every fleet-level measurement on this level is taken over."""
    return tuple(make_run(i, seed=seed) for i in range(count))


def fleet_stats(fleet: tuple[Run, ...]) -> dict[str, Any]:
    """What the workload looks like, so no claim rests on an unstated distribution."""
    costs = sorted(r.cost for r in fleet)
    total = sum(costs)
    return {
        "runs": len(fleet),
        "total_cents": total,
        "mean_cents": total // len(costs),
        "median_cents": costs[len(costs) // 2],
        "min_cents": costs[0],
        "max_cents": costs[-1],
        "p90_cents": costs[(len(costs) * 90) // 100],
        "calls": sum(r.n_calls for r in fleet),
        "units": sum(len(r.units) for r in fleet),
        "atomic_share": round(sum(r.atomic_cost for r in fleet) / total, 4),
        "largest_unit": max(r.largest_unit for r in fleet),
    }
