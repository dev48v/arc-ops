"""How long the work waited, who waited longest, and what fair means here.

Every task arrives at tick 0 -- one burst of 240, which is what an agent run
looks like when a plan fans out. So a task's latency is simply the tick its
write landed, and the whole distribution is a property of the scheduler, the
worker count and the lease, with nothing hidden in an arrival process.

Two schedulers are measured, and the second one is the interesting one:

``fifo``
    arrival order. The queue serves the corpus in index order.
``fair``
    round-robin across tenants. What every multi-tenant queue reaches for, and
    what every write-up calls fairness.

The corpus has four tenants holding 240 tasks in a deliberately unequal split.
Round-robin divides the service **by tenant**, so a tenant holding twice the
work gets the same share of the workers as one holding a tenth of it. That is
the definition working exactly as intended, and the question this module asks
is what it does to the tasks that matter -- which are spread by *kind*, not by
tenant, and are therefore not distributed the way the fairness is.

A percentile here is an exact order statistic over a finite list, taken with
``int(q * (n - 1))`` and no interpolation. It is stated because L4's lesson
applies: a summary of a bimodal thing describes almost none of it, and this
distribution is bimodal by construction -- eighty per cent fast body, twenty
per cent tail.
"""

from __future__ import annotations

from typing import Mapping, Sequence

from .execute import (
    REFERENCE_LEASE,
    REFERENCE_MAX_REDELIVERIES,
    REFERENCE_WORKERS,
    run,
)
from .work import by_id, corpus


def percentiles(values: Sequence[int]) -> dict:
    """p50 / p90 / p99 / max / mean over an exact, finite, sorted list."""
    if not values:
        return {"n": 0, "p50": 0, "p90": 0, "p99": 0, "max": 0, "mean": 0.0}
    ordered = sorted(values)
    n = len(ordered)

    def at(q: float) -> int:
        return ordered[int(q * (n - 1))]

    return {
        "n": n,
        "p50": at(0.50),
        "p90": at(0.90),
        "p99": at(0.99),
        "max": ordered[-1],
        "mean": sum(ordered) / float(n),
    }


def latencies(row: Mapping[str, object]) -> dict[str, int]:
    """Per task, the tick its write first landed. Missing means never applied."""
    return dict(row["first_apply"])  # type: ignore[arg-type]


def latency_profile(row: Mapping[str, object]) -> dict:
    """Overall, per tenant, and on the tasks a person would call urgent."""
    landed = latencies(row)
    tasks = corpus()
    overall = percentiles([landed[t.task_id] for t in tasks if t.task_id in landed])
    irreversible = percentiles([landed[t.task_id] for t in tasks
                                if t.irreversible and t.task_id in landed])
    reversible = percentiles([landed[t.task_id] for t in tasks
                              if not t.irreversible and t.task_id in landed])
    per_tenant: dict[str, dict] = {}
    for task in tasks:
        per_tenant.setdefault(task.tenant, {"values": []})
        if task.task_id in landed:
            per_tenant[task.tenant]["values"].append(landed[task.task_id])
    tenant_stats = {name: percentiles(per_tenant[name]["values"])
                    for name in sorted(per_tenant)}
    return {
        "overall": overall,
        "irreversible": irreversible,
        "reversible": reversible,
        "tenants": tenant_stats,
        "never_applied": len(tasks) - len(landed),
        "makespan": row["makespan"],
        "utilisation": row["utilisation"],
    }


def _row(scheduler: str, **overrides: object) -> dict:
    kwargs: dict = {
        "lease_seconds": REFERENCE_LEASE,
        "max_redeliveries": REFERENCE_MAX_REDELIVERIES,
        "workers": REFERENCE_WORKERS,
        "scheduler": scheduler,
    }
    kwargs.update(overrides)
    result = run(**kwargs)  # type: ignore[arg-type]
    profile = latency_profile(result)
    return {
        "scheduler": scheduler,
        "makespan": result["makespan"],
        "utilisation": result["utilisation"],
        "applied_exactly_once": result["applied_exactly_once"],
        "never_applied": result["never_applied"],
        "lost_updates": result["lost_updates"],
        "duplicate_applies": result["duplicate_applies"],
        "redeliveries": result["redeliveries"],
        "dead_letters": result["dead_letters"],
        "p50": profile["overall"]["p50"],
        "p90": profile["overall"]["p90"],
        "p99": profile["overall"]["p99"],
        "max": profile["overall"]["max"],
        "mean": profile["overall"]["mean"],
        "irreversible_p99": profile["irreversible"]["p99"],
        "irreversible_mean": profile["irreversible"]["mean"],
        "tenants": {name: profile["tenants"][name]["p99"]
                    for name in sorted(profile["tenants"])},
        "tenant_means": {name: profile["tenants"][name]["mean"]
                         for name in sorted(profile["tenants"])},
    }


def fairness() -> dict:
    """FIFO against round-robin-by-tenant, everything else held constant.

    Reports the spread of per-tenant p99 -- which is what fair-share exists to
    shrink -- beside the p99 of the irreversible tasks, which is what nobody
    asked it about.
    """
    fifo = _row("fifo")
    fair = _row("fair")
    counts = {}
    for task in corpus():
        counts[task.tenant] = counts.get(task.tenant, 0) + 1
    tenants = sorted(counts)
    largest = max(tenants, key=lambda name: counts[name])
    smallest = min(tenants, key=lambda name: counts[name])

    def spread(rowdata: dict) -> int:
        values = [rowdata["tenants"][name] for name in tenants]
        return max(values) - min(values)

    return {
        "rows": [fifo, fair],
        "tenants": tenants,
        "tenant_counts": {name: counts[name] for name in tenants},
        "largest_tenant": largest,
        "smallest_tenant": smallest,
        "fifo_spread": spread(fifo),
        "fair_spread": spread(fair),
        "fair_narrows_the_tenant_spread": spread(fair) < spread(fifo),
        "fifo_irreversible_p99": fifo["irreversible_p99"],
        "fair_irreversible_p99": fair["irreversible_p99"],
        "fair_helps_the_urgent_work":
            fair["irreversible_p99"] < fifo["irreversible_p99"],
        "irreversible_p99_delta":
            fair["irreversible_p99"] - fifo["irreversible_p99"],
        "fifo_largest_tenant_p99": fifo["tenants"][largest],
        "fair_largest_tenant_p99": fair["tenants"][largest],
        "largest_tenant_pays":
            fair["tenants"][largest] - fifo["tenants"][largest],
        "fifo_smallest_tenant_p99": fifo["tenants"][smallest],
        "fair_smallest_tenant_p99": fair["tenants"][smallest],
        "smallest_tenant_gains":
            fifo["tenants"][smallest] - fair["tenants"][smallest],
        "makespan_delta": fair["makespan"] - fifo["makespan"],
        "lost_update_delta": fair["lost_updates"] - fifo["lost_updates"],
        "and_the_urgent_work_is_spread_by_kind_not_by_tenant": _urgency_by_tenant(),
    }


def _urgency_by_tenant() -> dict[str, int]:
    """How many irreversible tasks each tenant owns. Sorted, and not equal."""
    counts: dict[str, int] = {}
    for task in corpus():
        if task.irreversible:
            counts[task.tenant] = counts.get(task.tenant, 0) + 1
    return {name: counts.get(name, 0) for name in sorted({t.tenant for t in corpus()})}


def blocked_tasks(row: Mapping[str, object]) -> dict:
    """Which tasks never landed, and what they were. The loss, itemised."""
    index = by_id()
    missing = [index[task_id] for task_id in row["never_applied_ids"]]  # type: ignore[index]
    return {
        "n": len(missing),
        "ids": sorted(t.task_id for t in missing),
        "irreversible": sum(1 for t in missing if t.irreversible),
        "slow": sum(1 for t in missing if t.slow),
        "tenants": {name: sum(1 for t in missing if t.tenant == name)
                    for name in sorted({t.tenant for t in missing})},
        "resources": {name: sum(1 for t in missing if t.resource == name)
                      for name in sorted({t.resource for t in missing})},
        "mean_service": (sum(t.service for t in missing) / float(len(missing))
                         if missing else 0.0),
    }


__all__ = [
    "percentiles",
    "latencies",
    "latency_profile",
    "fairness",
    "blocked_tasks",
]
