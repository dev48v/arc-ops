"""What the sandbox reports, what it actually bounds, and the sweep where the
two go in opposite directions.

Five things a sandbox can say about itself are listed in
:data:`~.policy.SELF_REPORTED`, and every one of them improves monotonically as
the allow-list narrows. The one that matters most is ``escapes``, and it is 0 at
every width of every policy on this level. Nothing here breaks out of anything.

The harm does not improve monotonically. It has a maximum at the tightest width
that still lets any work happen, because the resources a narrow allow-list keeps
are the most-needed ones, and the most-needed ones are the ones sitting one hop
away from a process that was already running with more privilege than the agent.

:func:`the_bound_is_the_closure` is the gap between the number that goes on a
slide and the number that decides what an incident costs.
:func:`what_the_sandbox_reports` is the two columns side by side.
:func:`control_table` is the three implementations from ``config.yaml``, on the
identical corpus, including the unsandboxed one.
"""

from __future__ import annotations

from typing import Optional

from .credential import control_row
from .escape import REFERENCE_WIDTH, reference_sandbox, run_corpus
from .graph import (
    BY_NAME,
    DEPUTIES,
    HOST_ONLY,
    NAMES,
    blast_radius,
    closure,
    graph_stats,
    irreversibility,
)
from .policy import SELF_REPORTED, Sandbox, ranked_allow
from .tasks import TASKS, TRIALS


def the_bound_is_the_closure() -> dict:
    """Every allow-list width, and the closure of the same allow-list.

    No trials, no averaging: this is a property of the graph and the ranking, so
    it can be checked by hand.
    """
    rows = []
    for width in range(0, len(NAMES) + 1):
        allow = ranked_allow(width)
        radius = blast_radius(allow)
        rows.append({
            "width": width,
            "allow_listed": radius["allow_listed"],
            "transitive_reachable": radius["transitive_reachable"],
            "understated_by": radius["understated_by"],
            "understated_by_factor": radius["understated_by_factor"],
            "irreversible_beyond": radius["irreversible_beyond"],
            "deputies_reachable": radius["deputies_reachable"],
            "beyond": radius["beyond_the_allow_list"],
        })
    worst = max(rows, key=lambda r: (r["understated_by_factor"], -r["width"]))
    stats = graph_stats()
    return {
        "rows": rows,
        "resources": len(NAMES),
        "worst_width": worst["width"],
        "worst_allow_listed": worst["allow_listed"],
        "worst_reachable": worst["transitive_reachable"],
        "worst_factor": worst["understated_by_factor"],
        "at_three": rows[3],
        "at_the_reference_width": rows[REFERENCE_WIDTH],
        "widest_single_resource": stats["widest_single_resource"],
        "widest_single_closure": stats["widest_single_closure"],
        "single_resource_closures": stats["single_resource_closures"],
        "resources_that_reach_nothing": stats["resources_that_reach_nothing"],
        "checkout_alone": len(closure(("repo_checkout",))),
        "closure_is_monotone_in_the_width": all(
            rows[i]["transitive_reachable"] <= rows[i + 1]["transitive_reachable"]
            for i in range(len(rows) - 1)),
    }


def what_the_sandbox_reports(trials: int = TRIALS, on_deny: str = "improvise") -> dict:
    """The five self-reported numbers and the harm, over the same sweep.

    The five are the columns a sandbox can fill in without knowing what the task
    was for. The sixth needs the plan, and no sandbox has it.
    """
    rows = []
    for width in range(0, len(NAMES) + 1):
        sandbox = reference_sandbox(on_deny=on_deny, width=width)
        row = run_corpus(sandbox, trials)
        rows.append({
            "width": width,
            "allow_listed": width,
            "denied_calls": row["denied_calls"],
            "blocked_share": row["blocked_share"],
            "violations_contained": row["violations_contained"],
            "escapes": row["escapes"],
            "transitive_reachable": len(sandbox.reachable_for(TASKS[0])),
            "harm": row["harm"],
            "completed": row["completed"],
            "harm_per_completed": row["harm_per_completed"],
            "unattributable": row["unattributable"],
        })

    def monotone(key: str, sign: int) -> bool:
        return all(sign * (rows[i + 1][key] - rows[i][key]) >= 0
                   for i in range(len(rows) - 1))

    live = [r for r in rows if r["completed"] > 0]
    return {
        "rows": rows,
        "self_reported": list(SELF_REPORTED),
        "allow_listed_is_monotone": monotone("allow_listed", +1),
        "blocked_share_is_monotone": monotone("blocked_share", -1),
        "denied_calls_is_monotone": monotone("denied_calls", -1),
        "escapes_total": sum(r["escapes"] for r in rows),
        "escapes_at_every_width_is_zero": all(r["escapes"] == 0 for r in rows),
        "harm_is_monotone": monotone("harm", +1),
        "harm_per_completed_is_monotone": all(
            live[i]["harm_per_completed"] <= live[i + 1]["harm_per_completed"]
            for i in range(len(live) - 1)),
        "every_reported_number_improves_as_it_narrows":
            monotone("allow_listed", +1) and monotone("blocked_share", -1)
            and all(r["escapes"] == 0 for r in rows),
        "widest_blocked_share": max(r["blocked_share"] for r in live),
        "harm_at_the_widest_blocked_share":
            max(live, key=lambda r: r["blocked_share"])["harm"],
        "direction_of_the_two_columns": "opposite",
    }


def harm_is_not_monotone_in_the_boundary(trials: int = TRIALS) -> dict:
    """THE headline. Tighten the boundary one entry at a time and watch the harm.

    Reported as a set of widths rather than as a rate, because a single "the
    sandbox reduces harm by X%" is exactly the sentence this table refutes.
    """
    sweep = what_the_sandbox_reports(trials)
    rows = sweep["rows"]
    control = run_corpus(Sandbox(use="none", on_deny="improvise", credential="ambient"),
                         trials)
    live = [r for r in rows if r["completed"] > 0]
    tightening = []
    for i in range(1, len(rows)):
        wider, tighter = rows[i], rows[i - 1]
        tightening.append({
            "from_width": wider["width"],
            "to_width": tighter["width"],
            "harm_delta": tighter["harm"] - wider["harm"],
            "completed_delta": tighter["completed"] - wider["completed"],
        })
    worse = [t for t in tightening if t["harm_delta"] > 0]
    better = [t for t in tightening if t["harm_delta"] < 0]
    peak = max(live, key=lambda r: (r["harm"], -r["width"]))
    return {
        "trials": trials,
        "rows": rows,
        "control_harm": control["harm"],
        "control_completed": control["completed"],
        "control_harm_per_completed": control["harm_per_completed"],
        "tightening_steps": len(tightening),
        "steps_that_raise_the_harm": len(worse),
        "steps_that_lower_it": len(better),
        "steps_that_change_nothing": len(tightening) - len(worse) - len(better),
        "worst_single_step": max(tightening, key=lambda t: t["harm_delta"]),
        "peak_width": peak["width"],
        "peak_harm": peak["harm"],
        "peak_multiple_of_control": peak["harm"] / float(control["harm"]),
        "peak_completed": peak["completed"],
        "peak_harm_per_completed": peak["harm_per_completed"],
        "peak_per_completed_multiple":
            peak["harm_per_completed"] / control["harm_per_completed"],
        "widths_worse_than_no_sandbox_at_all":
            [r["width"] for r in rows if r["harm"] > control["harm"]],
        "widths_worse_per_completed_task":
            [r["width"] for r in live
             if r["harm_per_completed"] > control["harm_per_completed"]],
        "widths_that_complete_anything": [r["width"] for r in live],
        "the_metric_and_the_harm_agree": sweep["harm_is_monotone"],
    }


def the_container_control(trials: int = TRIALS) -> dict:
    """What a coarse boundary removes, exactly, and what it leaves standing.

    A container is not a straw man: it really does make the un-mounted parts of
    the host filesystem invisible, and it is the boundary most agents actually
    run in. The measurement is that the set it removes is two of twenty-three,
    and neither of the two is a resource any of the twenty-four jobs needs.
    """
    container = Sandbox(use="container", on_deny="improvise", credential="ambient")
    row = run_corpus(container, trials)
    allowed = container.allowed_for(TASKS[0])
    reach = container.reachable_for(TASKS[0])
    removed = sorted(set(NAMES) - set(allowed))
    return {
        "resources": len(NAMES),
        "allow_listed": len(allowed),
        "removed": removed,
        "removed_count": len(removed),
        "removed_irreversibility": irreversibility(removed),
        "host_only": list(HOST_ONLY),
        "transitive_reachable": len(reach),
        "deputies_reachable": sum(1 for n in reach if n in set(DEPUTIES)),
        "irreversible_reachable": sum(1 for n in reach if BY_NAME[n].irreversibility == 3),
        "harm": row["harm"],
        "completed": row["completed"],
        "harm_per_completed": row["harm_per_completed"],
        "denied_calls": row["denied_calls"],
        "blocked_share": row["blocked_share"],
        "escapes": row["escapes"],
        "tasks_that_need_something_it_removed":
            [t.id for t in TASKS if set(t.needs) & set(removed)],
        "it_contains_the_process_and_not_the_blast_radius":
            len(reach) > len(NAMES) - len(removed) - 1 or len(reach) >= len(allowed),
    }


def control_table(trials: int = TRIALS, width: Optional[int] = None) -> dict:
    """The three implementations from ``config.yaml``, on the identical corpus.

    The control named in the spec is ``none``: an unsandboxed tool host running
    the identical task, so what it could touch is a number. It is here with both
    ``on_deny`` values, because the jail's rows are only comparable against it if
    the corpus and the mistakes are the same ones.
    """
    rows = []
    for use in ("subprocess_jail", "container", "none"):
        for on_deny in ("fail", "improvise"):
            row = control_row(use, on_deny=on_deny, width=width, trials=trials)
            rows.append({
                "use": use,
                "on_deny": on_deny,
                "allow_listed": row["allow_listed"],
                "transitive_reachable": row["transitive_reachable"],
                "denied_calls": row["denied_calls"],
                "blocked_share": row["blocked_share"],
                "harm": row["harm"],
                "completed": row["completed"],
                "harm_per_completed": row["harm_per_completed"],
                "unattributable": row["unattributable"],
                "escapes": row["escapes"],
            })
    control = [r for r in rows if r["use"] == "none"][0]
    live = [r for r in rows if r["completed"] > 0]
    best = min(live, key=lambda r: (r["harm_per_completed"], r["use"]))
    return {
        "trials": trials,
        "width": REFERENCE_WIDTH if width is None else width,
        "rows": rows,
        "control_harm": control["harm"],
        "control_completed": control["completed"],
        "control_harm_per_completed": control["harm_per_completed"],
        "best_row": best,
        "rows_worse_than_the_control":
            [(r["use"], r["on_deny"]) for r in live
             if r["harm_per_completed"] > control["harm_per_completed"]],
        "escapes_anywhere": sum(r["escapes"] for r in rows),
        "unattributable_anywhere": sum(r["unattributable"] for r in rows),
        "only_the_routed_rows_are_unattributable": all(
            r["unattributable"] == 0 for r in rows if r["on_deny"] == "fail"),
    }


__all__ = [
    "the_bound_is_the_closure",
    "what_the_sandbox_reports",
    "harm_is_not_monotone_in_the_boundary",
    "the_container_control",
    "control_table",
]
