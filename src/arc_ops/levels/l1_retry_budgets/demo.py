"""Run every L1 measurement and print the table. ``python -m arc_ops.levels.l1_retry_budgets.demo``

Nothing in here is narrated. Each block runs the real code and prints what came
back, so a number on the level page, a number in the README and a number in the
test suite are the same number or the build is wrong.
"""

from __future__ import annotations

from typing import Any

from .backoff import BACKOFFS, compare_backoffs
from .breaker import half_open_trace, sweep_healthy_error_rate, sweep_thresholds
from .budget import NoBudget, RetryCountOnly, TokenBucketBudget, total_outage_retries
from .classify import class_table, interaction_matrix, score_all
from .storm import CapacityPlan, compare_configs, sweep_max_retries

SPARE = 60  # spare capacity a healthy dependency has for a retry wave


def measure_storm(**kwargs: Any) -> dict[str, Any]:
    return {name: r.as_dict() for name, r in compare_configs(**kwargs).items()}


def measure_ceilings(offered_per_tick: float = 100.0, max_retries: int = 3) -> list[dict[str, Any]]:
    """Identical per-call limit, three fleet-wide ceilings."""
    rows = []
    for budget in (
        NoBudget(),
        RetryCountOnly(max_retries=max_retries),
        TokenBucketBudget(ratio=0.1),
        TokenBucketBudget(ratio=0.25),
    ):
        ceiling = budget.ceiling(offered_per_tick, max_retries)
        label = budget.name
        if hasattr(budget, "ratio"):
            label += " ratio=%s" % budget.ratio
        rows.append(
            {
                "budget": label,
                "max_retries": max_retries,
                "ceiling": ceiling,
                "multiple_of_normal": ceiling / offered_per_tick,
            }
        )
    return rows


def measure_total_outage(calls: int = 1000, max_retries: int = 3) -> dict[str, Any]:
    """No success, ever. The count keeps going; the budget runs dry."""
    return {
        "count_only": total_outage_retries(RetryCountOnly(max_retries), calls, max_retries),
        "token_bucket": total_outage_retries(
            TokenBucketBudget(ratio=0.1, min_tokens=10.0), calls, max_retries
        ),
    }


def main() -> int:  # pragma: no cover - console output
    print("Arc Ops  -  L1 Retry budgets  -  every number below is computed, not quoted\n")

    plan = CapacityPlan()
    storms = compare_configs()
    control = storms["no_budget"]
    print(
        "1. A %d-tick capacity dip (%d -> %d per tick) under steady load of 100 intents/tick."
        % (plan.duration, plan.normal, plan.degraded)
    )
    print(
        "   The dip alone can only fail %d requests. Everything past that is the retries."
        % control.unavoidable_failures
    )
    print(
        "   %-21s %5s %6s %6s %8s %8s %6s %7s %8s"
        % ("config", "ampl", "peak", "xnorm", "failures", "after", "dmg x", "collat.", "recov lag")
    )
    for name, r in storms.items():
        d = r.as_dict()
        print(
            "   %-21s %5.2f %6d %6.2f %8d %8d %6.2f %7d %8s"
            % (
                name,
                d["amplification"],
                d["peak_offered"],
                d["peak_amplification"],
                d["total_failures"],
                d["failures_after_cause_cleared"],
                d["damage_multiple"],
                d["collateral_retried"],
                d["recovery_lag"],
            )
        )
    print(
        "   collat. = intents that FIRST arrived at or after tick %d, when the dependency"
        % plan.end
    )
    print("             was already healthy, and were failed anyway")
    print("   and the other direction, which is the honest half:")
    print("   %-21s %8s %8s %9s" % ("config", "lost", "denied", "ceiling"))
    for name, r in storms.items():
        d = r.as_dict()
        print("   %-21s %8d %8d %9.0f" % (name, d["lost"], d["retries_denied"], d["ceiling"]))
    print("   failing ticks after the cause cleared: %s"
          % {n: r.failing_ticks_after_cause_cleared for n, r in storms.items()})

    print("\n   the per-call limit, swept, with no budget and then with one:")
    print("   %-10s %8s %8s %10s   %8s %8s %10s" % (
        "max_retries", "ampl", "lost", "recov lag", "ampl", "lost", "recov lag"))
    with_budget = {r.config: r for r in sweep_max_retries(budget_ratio=0.1)}
    for r in sweep_max_retries():
        b = with_budget[r.config + " + budget"]
        print(
            "   %-10s %8.2f %8d %10s   %8.2f %8d %10s"
            % (
                r.config.split("=")[1],
                r.amplification, r.lost, r.recovery_lag,
                b.amplification, b.lost, b.recovery_lag,
            )
        )

    print("\n2. A budget is not a count. Same max_retries in every row.")
    for row in measure_ceilings():
        print(
            "   %-24s max_retries=%d  ceiling %8.1f  = %5.2fx normal load"
            % (row["budget"], row["max_retries"], row["ceiling"], row["multiple_of_normal"])
        )
    print("   and against a dependency that never succeeds at all, 1000 calls:")
    for name, d in measure_total_outage().items():
        print(
            "   %-24s retries allowed %6d of the %6d the per-call limit permits"
            % (name, d["retries_allowed"], d["per_call_limit_would_allow"])
        )

    print("\n3. 200 clients fail at the same instant. Where do the retries land?")
    print(
        "   %-26s %6s %6s %11s %7s %8s %10s"
        % ("schedule", "peak", "slots", "collisions", "spread", "sync rds", "overflow")
    )
    for name, h in compare_backoffs().items():
        d = h.as_dict()
        print(
            "   %-26s %6d %6d %11d %7d %8d %10d"
            % (name, d["peak"], d["occupied"], d["collisions"], d["spread"],
               d["synchronised_rounds"], h.overflow(SPARE))
        )
    print("   overflow = retries arriving above %d spare capacity, i.e. re-failures" % SPARE)
    for name, h in compare_backoffs().items():
        print("     %-26s absorbed by %d spare: %s (peak %d)"
              % (name, SPARE, h.absorbed_by(SPARE), h.peak))

    print("\n4. What a circuit breaker costs when the dependency is NOT down")
    print(
        "   %-9s %6s %8s %8s %8s %8s %7s %7s %6s"
        % ("thresh", "false", "h.shed", "p.trips", "p.shed", "saved", "cost", "detect", "recov")
    )
    for s in sweep_thresholds():
        d = s.as_dict()
        print(
            "   %-9d %6d %8d %8d %8d %8d %7d %7s %6s"
            % (
                d["threshold"],
                s.healthy.trips,
                s.healthy.shed_successes,
                s.partial.trips,
                s.partial.shed_successes,
                d["saved"],
                d["cost"],
                d["detect_lag"],
                d["recover_lag"],
            )
        )
    print("   false = trips while the dependency was healthy (2% errors)")
    print("   and where a HEALTHY dependency starts tripping a threshold-3 breaker:")
    for rate, trips, thrown in sweep_healthy_error_rate():
        print("     background error rate %4.0f%%  ->  %2d trips, %4d answers thrown away"
              % (rate * 100, trips, thrown))
    print("   p.shed = answers that existed and were thrown away while it was 30% broken")
    print("   saved = attempts a fully-down dependency never had to reject")
    print("   the half-open probe, tick by tick (dependency heals at tick 12):")
    for row in half_open_trace():
        if 9 <= int(row["tick"]) <= 18:
            print(
                "     t%-3d %-8s %-10s sent=%-6s %-8s -> %s"
                % (
                    row["tick"],
                    row["dependency"],
                    row["state_before"],
                    row["sent"],
                    row["outcome"],
                    row["state_after"],
                )
            )

    print("\n5. Retry only what is retryable -- and the L0 door")
    print(
        "   %-32s %5s %8s %7s %9s %6s %10s"
        % ("policy", "key", "attempts", "wasted", "recovered", "dup", "overcharge")
    )
    for sc in score_all():
        d = sc.as_dict()
        print(
            "   %-32s %5s %8d %7d %9d %6d %10d   uncertain %d"
            % (d["policy"], "yes" if d["guarded"] else "no", d["attempts"],
               d["wasted_retries"], d["recovered"], d["duplicate_effects"],
               d["overcharge_cents"], d["client_uncertain"])
        )
    kinds: dict[str, int] = {}
    for row in class_table():
        kinds[str(row["class"])] = kinds.get(str(row["class"]), 0) + 1
    print("   workload: %s" % kinds)
    print("   the two-by-two -- neither mechanism covers the other failure:")
    for label, row in interaction_matrix().items():
        print("     %-9s wasted %2d   duplicates %2d   overcharge %6d"
              % (label, row["wasted_retries"], row["duplicate_effects"], row["overcharge_cents"]))

    print("\n   the control is no_budget: the same loop, same backoff, same max_retries,")
    print("   with the budget removed. Backoff windows for retry 1..3 = %s"
          % [BACKOFFS["exponential"].window(a) for a in (1, 2, 3)])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
