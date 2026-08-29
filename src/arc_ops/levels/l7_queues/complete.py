"""Every sweep on this level, and the subtraction each one exists to make.

The shape of every function here is the same: run the corpus under one setting,
ask the broker what it thinks happened, ask :mod:`.interleave` what actually
happened, and print both. Nothing in this module argues; the argument is the gap
between two columns.

Five sweeps, and each one has an uncomfortable answer:

:func:`the_broker_cannot_see_the_damage`
    the worker pool, 1 to 32. Every number the broker reports is **identical**
    across the first twenty-four of them.
:func:`the_dead_letter_queue_is_not_a_list_of_lost_work`
    the reference settings against the lease-free control. One of them has a
    dead-letter queue and loses nothing; the other has an empty dead-letter
    queue and is the only configuration that loses work.
:func:`sweep_lease`
    the visibility timeout from 0 to 360. Where the safe value is, and why it is
    not a percentile.
:func:`the_lock_trades_corruption_for_duplication`
    the advisory lock, which delivers its guarantee exactly and takes the run
    with it.
:func:`sweep_redeliveries`
    the redelivery limit, which is L1's ``max_retries`` wearing a different
    name and behaves the same way: it is not a safety control.
"""

from __future__ import annotations

from functools import lru_cache

from .execute import (
    REFERENCE_LEASE,
    REFERENCE_MAX_REDELIVERIES,
    REFERENCE_WORKERS,
    control_run,
    reference_run,
    run,
)
from .interleave import damage
from .latency import latency_profile
from .work import corpus, corpus_stats, service_over

#: The worker widths the concurrency sweep walks.
WORKER_WIDTHS: tuple[int, ...] = tuple(range(1, 33))

#: The visibility timeouts the lease sweep walks. 0 is the lease-free control.
LEASES: tuple[int, ...] = (0, 3, 5, 8, 12, 18, 24, 30, 45, 60, 90, 96, 108, 120,
                           192, 360)

#: The redelivery limits. 0 means "dead-letter on the first expiry".
REDELIVERY_LIMITS: tuple[int, ...] = (0, 1, 2, 3, 5, 8, 12, 20, 50)

#: What the broker reports about itself, and nothing else. These are the
#: columns a queue dashboard has.
BROKER_COLUMNS: tuple[str, ...] = (
    "deliveries", "redeliveries", "expiries", "dead_letters", "deepest_delivery")


def _row(result: dict) -> dict:
    """One comparable row: what the queue believes, then what the world holds."""
    profile = latency_profile(result)
    broker = result["broker"]
    return {
        "deliveries": broker["deliveries"],
        "redeliveries": broker["redeliveries"],
        "expiries": broker["expiries"],
        "dead_letters": broker["dead_letters"],
        "deepest_delivery": broker["deepest_delivery"],
        "max_inflight": broker["max_inflight"],
        "true_redeliveries": result["true_redeliveries"],
        "false_redeliveries": result["false_redeliveries"],
        "false_redelivery_share": result["false_redelivery_share"],
        "applied_exactly_once": result["applied_exactly_once"],
        "duplicate_applies": result["duplicate_applies"],
        "lost_updates": result["lost_updates"],
        "never_applied": result["never_applied"],
        "double_execution_events": result["double_execution_events"],
        "dead_lettered_but_applied": result["dead_lettered_but_applied"],
        "state_error": result["state_error"],
        "resources_corrupted": result["resources_corrupted"],
        "correct": result["correct"],
        "damage": damage(result),
        "makespan": result["makespan"],
        "utilisation": result["utilisation"],
        "blocked_ticks": result["blocked_ticks"],
        "skips": result["skips"],
        "p50": profile["overall"]["p50"],
        "p99": profile["overall"]["p99"],
        "irreversible_p99": profile["irreversible"]["p99"],
        "irreversible_wrong": result["irreversible_wrong"],
    }


def measure(*, lease_seconds: int, max_redeliveries: int,
            workers: int = REFERENCE_WORKERS, locking: bool = False,
            on_conflict: str = "block", scheduler: str = "fifo") -> dict:
    """One configuration, both halves of the story. What a policy row is."""
    return _row(run(lease_seconds=lease_seconds, max_redeliveries=max_redeliveries,
                    workers=workers, locking=locking, on_conflict=on_conflict,
                    scheduler=scheduler))


# --------------------------------------------------------------------------
# 1. THE HEADLINE
# --------------------------------------------------------------------------
@lru_cache(maxsize=None)
def the_broker_cannot_see_the_damage() -> dict:
    """Widen the worker pool and watch the queue's report not move.

    The corpus, the lease and the redelivery limit are all held constant. The
    only thing that changes is how many workers drain the queue -- which is the
    only thing that decides how much of the work overlaps, and therefore the
    only thing that decides how much of it corrupts.

    The broker's five columns are identical across a run of widths at the start
    of the sweep. Over the same widths the lost updates go from zero to over a
    thousand. There is no setting of any queue that reports this, because the
    quantity is not about messages.
    """
    rows = []
    for width in WORKER_WIDTHS:
        row = measure(lease_seconds=REFERENCE_LEASE,
                      max_redeliveries=REFERENCE_MAX_REDELIVERIES, workers=width)
        row["workers"] = width
        rows.append(row)

    def signature(row: dict) -> tuple:
        return tuple(row[c] for c in BROKER_COLUMNS) + (
            row["applied_exactly_once"], row["duplicate_applies"],
            row["false_redeliveries"], row["true_redeliveries"])

    first = signature(rows[0])
    identical = 0
    for row in rows:
        if signature(row) != first:
            break
        identical += 1
    block = rows[:identical]
    lost = [row["lost_updates"] for row in block]
    deltas = [b - a for a, b in zip(lost, lost[1:])]
    return {
        "rows": rows,
        "widths": len(rows),
        "broker_columns": list(BROKER_COLUMNS),
        "identical_widths": identical,
        "first_width_where_the_broker_moves": (rows[identical]["workers"]
                                               if identical < len(rows) else None),
        "broker_signature": list(first),
        "lost_at_one_worker": rows[0]["lost_updates"],
        "lost_at_the_last_identical_width": block[-1]["lost_updates"],
        "lost_at_the_widest": rows[-1]["lost_updates"],
        "mean_lost_updates_per_extra_worker": (sum(deltas) / float(len(deltas))
                                               if deltas else 0.0),
        "makespan_at_one_worker": rows[0]["makespan"],
        "makespan_at_the_last_identical_width": block[-1]["makespan"],
        "speedup": rows[0]["makespan"] / float(block[-1]["makespan"]),
        "exactly_once_is_flat_everywhere":
            len({row["applied_exactly_once"] for row in rows}) == 1,
        "exactly_once_value": rows[0]["applied_exactly_once"],
        "double_executions_in_the_identical_block":
            sum(row["double_execution_events"] for row in block),
        "first_width_with_a_double_execution":
            next((row["workers"] for row in rows
                  if row["double_execution_events"] > 0), None),
        "one_worker_is_the_only_correct_width":
            rows[0]["lost_updates"] == 0 and all(r["lost_updates"] > 0 for r in rows[1:]),
        "and_one_worker_has_the_worst_state_error":
            rows[0]["state_error"] == max(row["state_error"] for row in rows),
        "state_error_at_one_worker": rows[0]["state_error"],
        "lowest_state_error": min(row["state_error"] for row in rows),
        "lowest_state_error_width": min(rows, key=lambda r: r["state_error"])["workers"],
        "lowest_state_error_lost_updates":
            min(rows, key=lambda r: r["state_error"])["lost_updates"],
    }


# --------------------------------------------------------------------------
# 2. THE DEAD-LETTER QUEUE
# --------------------------------------------------------------------------
@lru_cache(maxsize=None)
def the_dead_letter_queue_is_not_a_list_of_lost_work() -> dict:
    """The reference run and the lease-free control, side by side.

    One of them has a dead-letter queue and loses nothing. The other has an
    empty dead-letter queue and is the only one of the two that loses work.
    """
    reference = reference_run()
    control = control_run()
    return {
        "reference": {
            "dead_letters": reference["dead_letters"],
            "dead_lettered_but_applied": reference["dead_lettered_but_applied"],
            "dead_lettered_and_really_lost": reference["dead_lettered_and_really_lost"],
            "never_applied": reference["never_applied"],
            "duplicate_applies": reference["duplicate_applies"],
            "lost_updates": reference["lost_updates"],
            "applied_exactly_once": reference["applied_exactly_once"],
            "redeliveries": reference["redeliveries"],
            "false_redeliveries": reference["false_redeliveries"],
            "true_redeliveries": reference["true_redeliveries"],
            "false_redelivery_share": reference["false_redelivery_share"],
            "completions_without_a_lease": reference["completions_without_a_lease"],
            "max_inflight": reference["broker"]["max_inflight"],
            "deaths": reference["deaths"],
            "makespan": reference["makespan"],
        },
        "control": {
            "dead_letters": control["dead_letters"],
            "dead_lettered_but_applied": control["dead_lettered_but_applied"],
            "never_applied": control["never_applied"],
            "never_applied_ids": control["never_applied_ids"],
            "duplicate_applies": control["duplicate_applies"],
            "lost_updates": control["lost_updates"],
            "applied_exactly_once": control["applied_exactly_once"],
            "redeliveries": control["redeliveries"],
            "deaths": control["deaths"],
            "makespan": control["makespan"],
        },
        "dead_lettered_ids": reference["broker"]["dead_lettered_ids"],
        "slower_than_the_lease": sorted(t.task_id for t in corpus()
                                        if t.service > REFERENCE_LEASE),
        "the_dead_letter_queue_is_exactly_the_slow_tasks": (
            reference["broker"]["dead_lettered_ids"]
            == sorted(t.task_id for t in corpus() if t.service > REFERENCE_LEASE)),
        "tasks_slower_than_the_lease": service_over(REFERENCE_LEASE),
        "every_dead_letter_ran": (reference["dead_lettered_but_applied"]
                                  == reference["dead_letters"]),
        "the_reference_loses_nothing": reference["never_applied"] == 0,
        "the_control_reports_no_failures": control["dead_letters"] == 0,
        "the_control_is_the_one_that_loses_work": control["never_applied"] > 0,
        "workers": REFERENCE_WORKERS,
        "worker_count_beaten_by_inflight":
            reference["broker"]["max_inflight"] > REFERENCE_WORKERS,
        "acks_that_arrived_after_the_lease_had_gone":
            reference["completions_without_a_lease"],
    }


# --------------------------------------------------------------------------
# 3. THE LEASE
# --------------------------------------------------------------------------
@lru_cache(maxsize=None)
def sweep_lease(workers: int = REFERENCE_WORKERS, locking: bool = False,
                on_conflict: str = "block") -> dict:
    """Every visibility timeout, and what each one costs on both sides."""
    rows = []
    for lease in LEASES:
        row = measure(lease_seconds=lease,
                      max_redeliveries=REFERENCE_MAX_REDELIVERIES, workers=workers,
                      locking=locking, on_conflict=on_conflict)
        row["lease_seconds"] = lease
        row["service_over_the_lease"] = service_over(lease) if lease else 0
        rows.append(row)
    stats = corpus_stats()
    leased = [r for r in rows if r["lease_seconds"] > 0]
    clean = [r for r in leased if r["duplicate_applies"] == 0 and r["never_applied"] == 0]
    at_p99 = [r for r in leased if r["lease_seconds"] == stats["p99_service"]]
    at_max = [r for r in leased if r["lease_seconds"] == stats["max_service"]]
    return {
        "rows": rows,
        "workers": workers,
        "locking": locking,
        "leases": list(LEASES),
        "p99_service": stats["p99_service"],
        "max_service": stats["max_service"],
        "mean_service": stats["mean_service"],
        "first_clean_lease": clean[0]["lease_seconds"] if clean else None,
        "duplicates_at_the_p99": at_p99[0]["duplicate_applies"] if at_p99 else None,
        "exactly_once_at_the_p99": at_p99[0]["applied_exactly_once"] if at_p99 else None,
        "duplicates_at_the_max": at_max[0]["duplicate_applies"] if at_max else None,
        "the_safe_lease_is_the_maximum_not_a_percentile":
            bool(at_p99 and at_max and at_p99[0]["duplicate_applies"] > 0
                 and at_max[0]["duplicate_applies"] == 0),
        "tasks_over_the_p99": service_over(stats["p99_service"]),
        "broker_numbers_improve_monotonically": all(
            leased[i]["redeliveries"] <= leased[i - 1]["redeliveries"]
            for i in range(1, len(leased))),
        "lost_updates_are_not_fixed_by_any_lease":
            min(r["lost_updates"] for r in leased) > 0,
        "lowest_lost_updates": min(r["lost_updates"] for r in leased),
        "control_lost_updates": rows[0]["lost_updates"],
        "best_makespan_lease": min(leased, key=lambda r: r["makespan"])["lease_seconds"],
        "best_makespan": min(r["makespan"] for r in leased),
        "makespan_at_the_longest_lease": leased[-1]["makespan"],
        "a_longer_lease_costs_the_recovery": (leased[-1]["makespan"]
                                              > min(r["makespan"] for r in leased)),
    }


@lru_cache(maxsize=None)
def the_lease_is_a_timeout_on_the_service_time() -> dict:
    """The floor on false redeliveries, computed without running anything.

    On an empty, crash-free, uncontended system every task whose service time
    exceeds the lease is still redelivered. That number is a property of the
    corpus alone, and it is what the measured false-redelivery count is
    compared against.
    """
    rows = []
    for lease in LEASES:
        if lease == 0:
            continue
        floor = service_over(lease)
        row = measure(lease_seconds=lease,
                      max_redeliveries=REFERENCE_MAX_REDELIVERIES)
        rows.append({
            "lease_seconds": lease,
            "tasks_slower_than_the_lease": floor,
            "false_redeliveries": row["false_redeliveries"],
            "true_redeliveries": row["true_redeliveries"],
            "redeliveries": row["redeliveries"],
            "false_share": row["false_redelivery_share"],
            "at_least_the_floor": row["false_redeliveries"] >= floor,
        })
    return {
        "rows": rows,
        "crash_percent_is_not_in_any_of_this": True,
        "every_row_clears_the_floor": all(r["at_least_the_floor"] for r in rows),
        "first_lease_with_no_slow_tasks": next(
            (r["lease_seconds"] for r in rows if r["tasks_slower_than_the_lease"] == 0),
            None),
        "worst_false_share": max(r["false_share"] for r in rows),
        "false_share_at_the_reference": next(
            r["false_share"] for r in rows if r["lease_seconds"] == REFERENCE_LEASE),
    }


# --------------------------------------------------------------------------
# 4. THE LOCK
# --------------------------------------------------------------------------
@lru_cache(maxsize=None)
def the_lock_trades_corruption_for_duplication() -> dict:
    """Three ways to run the reference settings, and none of them is right.

    No lock leaves the lost updates. The lock with ``block`` removes every one
    of them and pays for it in lease expiries, because a blocked worker is a
    worker holding a message it is not working on. The lock with ``skip``
    removes the blocking and loses the work outright.
    """
    plain = measure(lease_seconds=REFERENCE_LEASE,
                    max_redeliveries=REFERENCE_MAX_REDELIVERIES)
    block = measure(lease_seconds=REFERENCE_LEASE,
                    max_redeliveries=REFERENCE_MAX_REDELIVERIES,
                    locking=True, on_conflict="block")
    skip = measure(lease_seconds=REFERENCE_LEASE,
                   max_redeliveries=REFERENCE_MAX_REDELIVERIES,
                   locking=True, on_conflict="skip")
    for row, name in ((plain, "none"), (block, "advisory + block"),
                      (skip, "advisory + skip")):
        row["lock"] = name
    rows = [plain, block, skip]
    return {
        "rows": rows,
        "lost_updates_without_the_lock": plain["lost_updates"],
        "lost_updates_with_the_lock": block["lost_updates"],
        "the_guarantee_holds_exactly": block["lost_updates"] == 0,
        "state_error_without": plain["state_error"],
        "state_error_with": block["state_error"],
        "state_error_multiple": (block["state_error"] / float(plain["state_error"])
                                 if plain["state_error"] else 0.0),
        "duplicates_without": plain["duplicate_applies"],
        "duplicates_with": block["duplicate_applies"],
        "extra_redeliveries": block["redeliveries"] - plain["redeliveries"],
        "extra_dead_letters": block["dead_letters"] - plain["dead_letters"],
        "makespan_multiple": block["makespan"] / float(plain["makespan"]),
        "blocked_ticks": block["blocked_ticks"],
        "exactly_once_without": plain["applied_exactly_once"],
        "exactly_once_with": block["applied_exactly_once"],
        "the_lock_lowers_exactly_once":
            block["applied_exactly_once"] < plain["applied_exactly_once"],
        "skip_loses_tasks_outright": skip["never_applied"],
        "skip_skips": skip["skips"],
        "skip_dead_letters": skip["dead_letters"],
        "skip_duplicates": skip["duplicate_applies"],
        "no_configuration_here_is_correct": not any(r["correct"] for r in rows),
    }


@lru_cache(maxsize=None)
def what_the_lock_needs_from_the_lease() -> dict:
    """The lock IS safe -- at a lease long enough to cover blocking as well.

    The honest answer to the section above, and the reason it is not a fix you
    can ship on its own: the visibility timeout that makes the lock clean has
    to exceed the service time **plus however long the worker waits for the
    lock**, and the second term is a property of the contention rather than of
    the work. It is not a number anybody can look up.
    """
    rows = []
    for lease in (12, 30, 60, 108, 120, 192, 300, 480, 720, 1200):
        row = measure(lease_seconds=lease,
                      max_redeliveries=REFERENCE_MAX_REDELIVERIES,
                      locking=True, on_conflict="block")
        row["lease_seconds"] = lease
        rows.append(row)
    clean = [r for r in rows if r["duplicate_applies"] == 0 and r["never_applied"] == 0]
    plain = sweep_lease()
    plain_clean = plain["first_clean_lease"]
    return {
        "rows": rows,
        "first_clean_lease_with_the_lock": clean[0]["lease_seconds"] if clean else None,
        "first_clean_lease_without_the_lock": plain_clean,
        "the_lock_needs_a_longer_lease": bool(
            clean and plain_clean and clean[0]["lease_seconds"] > plain_clean),
        "multiple": (clean[0]["lease_seconds"] / float(plain_clean)
                     if clean and plain_clean else 0.0),
        "max_service": corpus_stats()["max_service"],
        "makespan_when_clean": clean[0]["makespan"] if clean else None,
        "best_makespan_without_the_lock": plain["best_makespan"],
        "what_correctness_costs_in_makespan":
            (clean[0]["makespan"] / float(plain["best_makespan"])
             if clean and plain["best_makespan"] else 0.0),
    }


# --------------------------------------------------------------------------
# 5. THE REDELIVERY LIMIT
# --------------------------------------------------------------------------
@lru_cache(maxsize=None)
def sweep_redeliveries() -> dict:
    """The redelivery limit, which does not limit the thing it is named after.

    L1 found the per-call retry limit saturates and turns out never to have
    been a safety control. This is the same knob at the queue layer, and it
    behaves worse: the dead-letter count it exists to bound does not move at
    all, while the damage scales with it.
    """
    rows = []
    for limit in REDELIVERY_LIMITS:
        row = measure(lease_seconds=REFERENCE_LEASE, max_redeliveries=limit)
        row["max_redeliveries"] = limit
        rows.append(row)
    retrying = [r for r in rows if r["max_redeliveries"] >= 1]
    return {
        "rows": rows,
        "limits": list(REDELIVERY_LIMITS),
        "dead_letters_are_flat": len({r["dead_letters"] for r in retrying}) == 1,
        "dead_letter_value": retrying[0]["dead_letters"],
        "exactly_once_is_flat_from":
            next((r["max_redeliveries"] for r in retrying
                  if all(x["applied_exactly_once"] == r["applied_exactly_once"]
                         for x in retrying if x["max_redeliveries"] >= r["max_redeliveries"])),
                 None),
        "exactly_once_value": retrying[-1]["applied_exactly_once"],
        "duplicates_at_one": retrying[0]["duplicate_applies"],
        "duplicates_at_the_top": retrying[-1]["duplicate_applies"],
        "duplicate_multiple": (retrying[-1]["duplicate_applies"]
                               / float(retrying[0]["duplicate_applies"])),
        "lost_updates_at_one": retrying[0]["lost_updates"],
        "lost_updates_at_the_top": retrying[-1]["lost_updates"],
        "makespan_multiple": retrying[-1]["makespan"] / float(retrying[0]["makespan"]),
        "turning_it_off_loses_work": rows[0]["never_applied"],
        "turning_it_off_still_dead_letters": rows[0]["dead_letters"],
        "and_most_of_those_had_run": rows[0]["dead_lettered_but_applied"],
    }


# --------------------------------------------------------------------------
# 6. THE CONTROLS
# --------------------------------------------------------------------------
@lru_cache(maxsize=None)
def control_table() -> dict:
    """The reference against both controls, in one table.

    ``none`` is the spec's named control: a lease-free worker pool over the
    same queue. ``lease`` is the shipped default. ``advisory_lock`` is the
    version with mutual exclusion, which is the one people reach for after
    reading a table like this one.
    """
    rows = []
    for use, kwargs in (
        ("none", {"lease_seconds": 0}),
        ("lease", {"lease_seconds": REFERENCE_LEASE}),
        ("advisory_lock", {"lease_seconds": REFERENCE_LEASE, "locking": True}),
    ):
        row = measure(max_redeliveries=REFERENCE_MAX_REDELIVERIES, **kwargs)  # type: ignore[arg-type]
        row["use"] = use
        rows.append(row)
    return {
        "rows": rows,
        "tasks": len(corpus()),
        "expected_total": corpus_stats()["expected_total"],
        "none_never_applied": rows[0]["never_applied"],
        "none_duplicates": rows[0]["duplicate_applies"],
        "none_lost_updates": rows[0]["lost_updates"],
        "lease_never_applied": rows[1]["never_applied"],
        "lease_duplicates": rows[1]["duplicate_applies"],
        "lock_lost_updates": rows[2]["lost_updates"],
        "not_one_of_them_is_correct": not any(r["correct"] for r in rows),
        "the_control_is_the_fastest": (rows[0]["makespan"]
                                       == min(r["makespan"] for r in rows)),
    }


__all__ = [
    "WORKER_WIDTHS",
    "LEASES",
    "REDELIVERY_LIMITS",
    "BROKER_COLUMNS",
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
