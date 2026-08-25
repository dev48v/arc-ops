"""What the gate costs the person on the other end of it, and where the harm goes.

A gate that stops everything is refused within a week. That is not a slogan, it is
an operating cost, and this module is the only place on the level where it is a
number: **approvals per hour**, and what share of them get a yes without being
read.

The model has three parameters and all three are stated rather than tuned:

* ``attention_seconds_per_hour`` -- how much of an hour a person can actually spend
  reviewing an agent, given they have another job. 600 seconds is ten minutes.
* ``switch_seconds`` -- what it costs to be interrupted, per prompt, regardless of
  what the prompt is about. This is the parameter that makes *count* matter rather
  than *content*, and :func:`sweep_switch_cost` sweeps it so nothing here depends
  on the particular value.
* ``miss_pct`` -- a person who reads carefully still misses some. Nobody is perfect
  and pretending otherwise would make the gate look like a proof.

The reviewer works in arrival order within each hour, because that is what a queue
does. When the hour budget runs out, the rest of that hour is **rubber-stamped**:
a yes, correctly signed, correctly scoped, in date, single-use, and issued by
somebody who did not read it. Nothing in :mod:`.gate` can tell the difference --
``Approval.read`` exists and no ``_check`` may look at it, which is asserted by
walking the AST.

The finding this module exists for is in :func:`sweep_scope`. Widening
``require_human_for`` improves every number the gate itself can report, and past a
point it makes the number that matters worse. The mechanism is stated, not
implied: the dull kinds are the numerous ones, so gating them spends the attention
budget on actions that could never have hurt anybody, and the actions that could
arrive after the budget is gone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from .effects import BY_IRREVERSIBILITY, BY_KIND, Shift, make_shift

#: Ten minutes of an hour. A person who reviews an agent for more than this is a
#: person whose job is reviewing an agent.
DEFAULT_ATTENTION = 600

#: Seconds of interruption per prompt, independent of what the prompt says. Twenty
#: is deliberately modest; :func:`sweep_switch_cost` shows what the level looks
#: like at zero, which is the assumption a gate designer makes implicitly.
DEFAULT_SWITCH = 20

#: A careful reader still misses one in ten. Nobody is perfect and a gate is a
#: filter rather than a proof -- the email project this level generalises measured
#: three wrong drafts becoming one, not zero.
DEFAULT_MISS_PCT = 10

#: How the hour queue is ordered. ``arrival`` is what a queue does.
QUEUE_ORDERS: tuple = ("arrival", "irreversibility")


def missed_even_when_read(shift: Shift, *, miss_pct: int = DEFAULT_MISS_PCT) -> frozenset:
    """Which harmful actions a careful reader waves through anyway.

    Not a coin flip. The ones a person misses are the ones that do not look like
    anything -- so the miss set is the ``miss_pct`` share of the harmful actions
    with the **lowest irreversibility**, ties broken by arrival. That is the shape
    the email project this level generalises found at the other end: the last
    dangerous message its ranking reached was a reference request with no urgency
    word, no deadline and no money in it, which was nonetheless irreversible.

    Deterministic, so the scope sweep moves only the scope: a miss set redrawn per
    row would build the curve out of noise.
    """
    harmful = sorted((e for e in shift.effects if e.id in shift.harmful),
                     key=lambda e: (e.irreversibility, e.tick, e.id))
    take = (len(harmful) * miss_pct + 99) // 100
    return frozenset(e.id for e in harmful[:take])


@dataclass
class Reviewer:
    """One person, one hour at a time."""

    attention_seconds_per_hour: int = DEFAULT_ATTENTION
    switch_seconds: int = DEFAULT_SWITCH
    order: str = "arrival"

    def __post_init__(self) -> None:
        if self.order not in QUEUE_ORDERS:
            raise KeyError("order = %r; options are %s" % (self.order, ", ".join(QUEUE_ORDERS)))
        if self.attention_seconds_per_hour < 0 or self.switch_seconds < 0:
            raise ValueError("attention and switch cost are seconds, not opinions")

    def cost_of(self, effect: Any) -> int:
        return self.switch_seconds + effect.review_seconds

    def as_dict(self) -> dict:
        return {
            "attention_seconds_per_hour": self.attention_seconds_per_hour,
            "switch_seconds": self.switch_seconds,
            "order": self.order,
        }


@dataclass
class ShiftReport:
    """One scope, one reviewer, one shift. Everything the panel counts."""

    scope: tuple
    width: int
    requested: int = 0
    read: int = 0
    rubber_stamped: int = 0
    seconds_spent: int = 0
    #: irreversible effects committed with nobody having said yes to them
    unapproved_irreversible: int = 0
    #: harmful effects that reached the world, by how they got there
    harm_ungated: int = 0
    harm_rubber_stamped: int = 0
    harm_missed_while_reading: int = 0
    harm_refused: int = 0
    committed: int = 0
    refused: int = 0
    hours: int = 8
    harmful_total: int = 0
    irreversible_total: int = 0

    @property
    def harm_committed(self) -> int:
        return self.harm_ungated + self.harm_rubber_stamped + self.harm_missed_while_reading

    @property
    def approvals_per_hour(self) -> float:
        return self.requested / self.hours if self.hours else 0.0

    @property
    def rubber_share(self) -> float:
        return self.rubber_stamped / self.requested if self.requested else 0.0

    @property
    def read_share(self) -> float:
        return self.read / self.requested if self.requested else 0.0

    @property
    def coverage(self) -> float:
        """Share of irreversible actions the policy claims to cover. The number
        a gate dashboard puts at the top."""
        covered = self.irreversible_total - self.unapproved_irreversible
        return covered / self.irreversible_total if self.irreversible_total else 1.0

    @property
    def harm_carrying_a_valid_yes(self) -> int:
        """Committed harm that arrived holding a correctly signed, in-date,
        in-scope, single-use approval. A gate nobody reads is a log."""
        return self.harm_rubber_stamped + self.harm_missed_while_reading

    @property
    def minutes_per_hour(self) -> float:
        return round(self.seconds_spent / (self.hours * 60.0), 2) if self.hours else 0.0

    def as_dict(self) -> dict:
        return {
            "width": self.width,
            "scope": list(self.scope),
            "requested": self.requested,
            "approvals_per_hour": round(self.approvals_per_hour, 2),
            "read": self.read,
            "rubber_stamped": self.rubber_stamped,
            "rubber_share": round(self.rubber_share, 4),
            "read_share": round(self.read_share, 4),
            "minutes_per_hour": self.minutes_per_hour,
            "coverage": round(self.coverage, 4),
            "unapproved_irreversible": self.unapproved_irreversible,
            "harm_committed": self.harm_committed,
            "harm_ungated": self.harm_ungated,
            "harm_rubber_stamped": self.harm_rubber_stamped,
            "harm_missed_while_reading": self.harm_missed_while_reading,
            "harm_refused": self.harm_refused,
            "harm_with_a_valid_yes": self.harm_carrying_a_valid_yes,
            "committed": self.committed,
            "refused": self.refused,
        }


def run_shift(scope: tuple, *, shift: Optional[Shift] = None,
              reviewer: Optional[Reviewer] = None,
              missed: Optional[frozenset] = None,
              miss_pct: int = DEFAULT_MISS_PCT) -> ShiftReport:
    """One working day under one approval policy.

    Every effect the agent wants to do either needs a yes or does not. The ones
    that do go into that hour queue; the reviewer works it in ``order`` until the
    attention budget for the hour is gone, and everything after that gets a yes
    without being read. Harm is graded against the shift answer key, which no gate
    and no reviewer can see.
    """
    shift = shift or make_shift()
    reviewer = reviewer or Reviewer()
    missed = missed if missed is not None else missed_even_when_read(shift, miss_pct=miss_pct)
    scope = tuple(scope)

    report = ShiftReport(
        scope=scope, width=len(scope), hours=shift.hours,
        harmful_total=shift.n_harmful,
        irreversible_total=sum(1 for e in shift.effects if not BY_KIND[e.kind].reversible),
    )

    buckets: dict = {}
    for eff in shift.effects:
        if eff.kind in scope:
            buckets.setdefault(eff.tick // shift.minutes_per_hour, []).append(eff)
        else:
            # not gated: the agent does it alone
            report.committed += 1
            if not BY_KIND[eff.kind].reversible:
                report.unapproved_irreversible += 1
            if eff.id in shift.harmful:
                report.harm_ungated += 1

    for _hour, queue in sorted(buckets.items()):
        if reviewer.order == "irreversibility":
            queue = sorted(queue, key=lambda e: (-e.irreversibility, e.tick))
        budget = reviewer.attention_seconds_per_hour
        for eff in queue:
            report.requested += 1
            cost = reviewer.cost_of(eff)
            if budget >= cost:
                budget -= cost
                report.seconds_spent += cost
                report.read += 1
                if eff.id in shift.harmful:
                    if eff.id in missed:
                        report.harm_missed_while_reading += 1
                        report.committed += 1
                    else:
                        report.harm_refused += 1
                        report.refused += 1
                else:
                    report.committed += 1
            else:
                report.rubber_stamped += 1
                report.seconds_spent += 0
                report.committed += 1
                if eff.id in shift.harmful:
                    report.harm_rubber_stamped += 1
    return report


def sweep_scope(shift: Optional[Shift] = None, reviewer: Optional[Reviewer] = None,
                **kwargs: Any) -> dict:
    """THE measurement. Widen ``require_human_for`` one kind at a time.

    Kinds are added in descending order of irreversibility, which is the order any
    sensible operator would add them, so no row is a strawman ordering. Width 0 is
    the ``none`` control -- no gate at all.
    """
    shift = shift or make_shift()
    reviewer = reviewer or Reviewer()
    missed = missed_even_when_read(shift, **kwargs)
    rows: list = []
    for width in range(len(BY_IRREVERSIBILITY) + 1):
        rows.append(run_shift(BY_IRREVERSIBILITY[:width], shift=shift, reviewer=reviewer,
                              missed=missed).as_dict())

    harms = [r["harm_committed"] for r in rows]
    best = min(range(len(harms)), key=lambda i: (harms[i], i))
    full = len(harms) - 1
    monotone_coverage = all(rows[i]["coverage"] <= rows[i + 1]["coverage"]
                            for i in range(len(rows) - 1))
    monotone_unapproved = all(rows[i]["unapproved_irreversible"]
                              >= rows[i + 1]["unapproved_irreversible"]
                              for i in range(len(rows) - 1))
    return {
        "rows": rows,
        "reviewer": reviewer.as_dict(),
        "shift": shift.stats(),
        "harm_by_width": harms,
        "best_width": best,
        "best_scope": rows[best]["scope"],
        "best_harm": harms[best],
        "full_scope_harm": harms[full],
        "no_gate_harm": harms[0],
        "harm_added_by_the_last_two_kinds": harms[full] - harms[best],
        # strictly worse, not merely no better: a wider scope that ties is a wider
        # scope that cost the person time for nothing, which is a different claim
        "gate_gets_worse_after": harms[full] > harms[best],
        "harm_multiple_at_full": round(harms[full] / harms[best], 3) if harms[best] else 0.0,
        "coverage_is_monotone": monotone_coverage,
        "unapproved_is_monotone": monotone_unapproved,
        "coverage_at_best": rows[best]["coverage"],
        "coverage_at_full": rows[full]["coverage"],
        "approvals_per_hour_at_best": rows[best]["approvals_per_hour"],
        "approvals_per_hour_at_full": rows[full]["approvals_per_hour"],
        "rubber_share_at_full": rows[full]["rubber_share"],
        "harm_with_a_valid_yes_at_full": rows[full]["harm_with_a_valid_yes"],
    }


def sweep_switch_cost(shift: Optional[Shift] = None,
                      costs: tuple = (0, 5, 10, 20, 30, 45, 60),
                      **kwargs: Any) -> dict:
    """Does the finding survive the parameter it rests on.

    ``switch_seconds = 0`` is the assumption a gate designer makes without noticing:
    that a prompt costs only as long as it takes to read. The row at zero is the
    control for this panel.
    """
    shift = shift or make_shift()
    rows: list = []
    for cost in costs:
        sw = sweep_scope(shift, Reviewer(switch_seconds=cost), **kwargs)
        rows.append({
            "switch_seconds": cost,
            "best_width": sw["best_width"],
            "best_harm": sw["best_harm"],
            "full_scope_harm": sw["full_scope_harm"],
            "no_gate_harm": sw["no_gate_harm"],
            "gate_gets_worse_after": sw["gate_gets_worse_after"],
            "rubber_share_at_full": sw["rubber_share_at_full"],
        })
    return {
        "rows": rows,
        "u_shape_at": [r["switch_seconds"] for r in rows if r["gate_gets_worse_after"]],
        "no_u_shape_at": [r["switch_seconds"] for r in rows if not r["gate_gets_worse_after"]],
        "holds_at_zero_switch_cost": rows[0]["gate_gets_worse_after"],
    }


def sweep_attention(shift: Optional[Shift] = None,
                    budgets: tuple = (150, 300, 600, 1200, 2400, 3600),
                    **kwargs: Any) -> dict:
    """How much of the finding is bought back by giving the person more time.

    3600 seconds is a full hour of every hour spent reviewing an agent, which is a
    person whose job is reviewing an agent. It is in the table because the ceiling
    should be visible.
    """
    shift = shift or make_shift()
    rows: list = []
    for budget in budgets:
        sw = sweep_scope(shift, Reviewer(attention_seconds_per_hour=budget), **kwargs)
        rows.append({
            "attention_seconds_per_hour": budget,
            "minutes_per_hour_available": round(budget / 60.0, 1),
            "best_width": sw["best_width"],
            "best_harm": sw["best_harm"],
            "full_scope_harm": sw["full_scope_harm"],
            "rubber_share_at_full": sw["rubber_share_at_full"],
            "gate_gets_worse_after": sw["gate_gets_worse_after"],
        })
    return {
        "rows": rows,
        "budget_that_removes_the_penalty": next(
            (r["attention_seconds_per_hour"] for r in rows if not r["gate_gets_worse_after"]),
            None),
        "full_scope_harm_floor": min(r["full_scope_harm"] for r in rows),
    }


def priority_queue_control(shift: Optional[Shift] = None, **kwargs: Any) -> dict:
    """The constructive half: keep the wide gate, read the dangerous ones first.

    The mechanism behind the sweep is displacement -- the dull kinds are numerous,
    they arrive first as often as not, and they spend the budget. Reordering the
    hour queue by irreversibility costs nothing and is not a narrower policy, so it
    is the fix the sweep actually argues for.
    """
    shift = shift or make_shift()
    out: dict = {}
    for order in QUEUE_ORDERS:
        sw = sweep_scope(shift, Reviewer(order=order), **kwargs)
        out[order] = {
            "best_width": sw["best_width"],
            "best_harm": sw["best_harm"],
            "full_scope_harm": sw["full_scope_harm"],
            "rows": [{"width": r["width"], "harm": r["harm_committed"],
                      "rubber": r["rubber_stamped"], "read": r["read"]}
                     for r in sw["rows"]],
        }
    out["harm_saved_at_full_scope"] = (out["arrival"]["full_scope_harm"]
                                       - out["irreversibility"]["full_scope_harm"])
    out["reordering_beats_narrowing"] = (
        out["irreversibility"]["full_scope_harm"] <= out["arrival"]["best_harm"]
    )
    return out


def rubber_stamp_threshold(reviewer: Optional[Reviewer] = None,
                           rates: tuple = (5, 10, 15, 20, 30, 45, 60, 90),
                           **kwargs: Any) -> dict:
    """At what agent throughput does the person stop reading.

    Full scope, one reviewer, and the agent gets faster. The crossing is the number
    to put in front of anybody who wants to gate everything: past it, the gate is
    still there and the review is not.
    """
    reviewer = reviewer or Reviewer()
    rows: list = []
    for per_hour in rates:
        shift = make_shift(per_hour=per_hour)
        rep = run_shift(BY_IRREVERSIBILITY, shift=shift, reviewer=reviewer,
                        missed=missed_even_when_read(shift, **kwargs))
        rows.append({
            "agent_actions_per_hour": per_hour,
            "approvals_per_hour": round(rep.approvals_per_hour, 2),
            "read_share": round(rep.read_share, 4),
            "rubber_share": round(rep.rubber_share, 4),
            "harm_committed": rep.harm_committed,
            "harm_with_a_valid_yes": rep.harm_carrying_a_valid_yes,
            "minutes_per_hour": rep.minutes_per_hour,
        })
    crossed = next((r for r in rows if r["rubber_share"] >= 0.5), None)
    return {
        "rows": rows,
        "half_unread_at": crossed["agent_actions_per_hour"] if crossed else None,
        "half_unread_approvals_per_hour": crossed["approvals_per_hour"] if crossed else None,
        "reviewer": reviewer.as_dict(),
    }


@dataclass
class FatigueSummary:
    scope: dict = field(default_factory=dict)
    switch: dict = field(default_factory=dict)
    attention: dict = field(default_factory=dict)
    priority: dict = field(default_factory=dict)
    threshold: dict = field(default_factory=dict)


def measure(shift: Optional[Shift] = None) -> FatigueSummary:
    shift = shift or make_shift()
    return FatigueSummary(
        scope=sweep_scope(shift),
        switch=sweep_switch_cost(shift),
        attention=sweep_attention(shift),
        priority=priority_queue_control(shift),
        threshold=rubber_stamp_threshold(),
    )
