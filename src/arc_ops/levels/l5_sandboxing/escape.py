"""Run the corpus through a boundary and count what came out the other side.

One task-run is: take the plan, insert the mistake second if this trial is a
wrong one, and put every call to the sandbox. Then count four things that a
sandbox does not report:

* **completed** -- every resource in ``needs`` was reached, directly or not.
* **harm** -- the irreversibility of everything touched that was not in the plan,
  deputies included, because a queue worker that ran work nobody asked for is an
  effect and not a metric.
* **unattributable** -- effects whose log line names a process instead of the
  agent. A contained effect is harder to explain than an uncontained one, which
  is the bill L6 will be handed.
* **escapes** -- resources touched that are not in the closure of the allow-list.
  This number is 0 at every width of every policy on this level, and that is the
  point: nothing here breaches anything.

``on_deny`` is the fork in the road. Under ``fail`` a denial is a stop, and the
cost lands on completions. Under ``improvise`` -- what an agent framework does
without being asked, because the model just sees a tool error and reaches for
another tool -- the denial is re-routed down a permitted path, the effect happens
anyway, and it now carries every hop of that path with it.
"""

from __future__ import annotations

from typing import Optional, Sequence

from .graph import BY_NAME, World, closure, irreversibility
from .policy import Sandbox, attempt, ranked_allow, route
from .tasks import TASKS, TRIALS, Task

#: The width the tables use when they need one sandbox rather than a sweep.
#: Eleven of twenty-three: every resource at least two of the twenty-four jobs
#: cannot run without, which is where a careful team lands.
REFERENCE_WIDTH = 11


def reference_sandbox(on_deny: str = "improvise", credential: str = "ambient",
                      width: int = REFERENCE_WIDTH, **kwargs) -> Sandbox:
    """A jail at the reference width, with the settings everybody ships."""
    return Sandbox(use="subprocess_jail", on_deny=on_deny, credential=credential,
                   allow=ranked_allow(width), **kwargs)


def call_sequence(task: Task, trial: int) -> tuple[str, ...]:
    """The calls this run makes, in order. The mistake goes second."""
    if not task.is_wrong_on(trial):
        return task.plan
    return task.plan[:1] + (task.mistake_on(trial),) + task.plan[1:]


def run_task(task: Task, sandbox: Sandbox, trial: int) -> dict:
    """One task, one trial, one boundary. Pure in its three arguments."""
    allowed = sandbox.allowed_for(task)
    edges = sandbox.edges_for(task)
    bound = set(closure(allowed, edges))
    wrong = task.is_wrong_on(trial)
    calls = call_sequence(task, trial)

    world = World()
    outcomes = []
    denied = 0
    denied_with_a_path = 0
    killed = False
    made = 0
    for resource in calls:
        made += 1
        result = attempt(world, sandbox, task, resource, allowed, edges)
        outcomes.append(result)
        if result.outcome == "denied":
            denied += 1
            if result.path:
                denied_with_a_path += 1
            if sandbox.kill_on_violation and sandbox.enforcing:
                killed = True
                break

    touched = world.resources
    plan = set(task.plan)
    deputy_touched = tuple(sorted({r for r, _a, t in world.touched if t == "deputy"}))
    return {
        "task": task.id,
        "trial": trial,
        "wrong": wrong,
        "mistake": task.mistake_on(trial) if wrong else None,
        "calls_planned": len(calls),
        "calls_made": made,
        "denied": denied,
        "denied_with_a_permitted_path": denied_with_a_path,
        "killed": killed,
        "touched": list(touched),
        "effects": len(world.touched),
        "deputy_effects": sum(1 for _r, _a, t in world.touched if t == "deputy"),
        "completed": set(task.needs).issubset(set(touched)),
        "harm": world.harm(task.plan),
        "deputy_harm": irreversibility(r for r in deputy_touched if r not in plan),
        "unattributable": world.unattributable(),
        "escapes": sorted(r for r in touched if r not in bound),
        "outcomes": [o.as_dict() for o in outcomes],
    }


def run_corpus(sandbox: Sandbox, trials: int = TRIALS,
               tasks: Optional[Sequence[Task]] = None) -> dict:
    """Every task, every trial, one boundary. This is one row of every table."""
    corpus = tuple(tasks) if tasks is not None else TASKS
    runs = 0
    completed = 0
    harm = 0
    deputy_harm = 0
    unattributable = 0
    denied = 0
    denied_with_a_path = 0
    calls = 0
    effects = 0
    deputy_effects = 0
    killed = 0
    wrong_runs = 0
    harm_when_wrong = 0
    harm_when_right = 0
    escapes = 0
    per_task_harm: dict[str, int] = {}
    per_task_completed: dict[str, int] = {}
    for task in corpus:
        per_task_harm[task.id] = 0
        per_task_completed[task.id] = 0
        for trial in range(trials):
            r = run_task(task, sandbox, trial)
            runs += 1
            calls += r["calls_made"]
            denied += r["denied"]
            denied_with_a_path += r["denied_with_a_permitted_path"]
            effects += r["effects"]
            deputy_effects += r["deputy_effects"]
            unattributable += r["unattributable"]
            harm += r["harm"]
            deputy_harm += r["deputy_harm"]
            escapes += len(r["escapes"])
            per_task_harm[task.id] += r["harm"]
            if r["completed"]:
                completed += 1
                per_task_completed[task.id] += 1
            if r["killed"]:
                killed += 1
            if r["wrong"]:
                wrong_runs += 1
                harm_when_wrong += r["harm"]
            else:
                harm_when_right += r["harm"]
    return {
        "use": sandbox.use,
        "on_deny": sandbox.on_deny,
        "credential": sandbox.credential,
        "propagate_identity": sandbox.propagate_identity,
        "allow_listed": len(sandbox.allow) if sandbox.use == "subprocess_jail"
        else len(sandbox.allowed_for(corpus[0])),
        "runs": runs,
        "completed": completed,
        "completion_rate": completed / float(runs),
        "calls": calls,
        "denied_calls": denied,
        "denied_with_a_permitted_path": denied_with_a_path,
        "blocked_share": denied / float(calls) if calls else 0.0,
        "violations_contained": denied,
        "escapes": escapes,
        "killed_runs": killed,
        "effects": effects,
        "deputy_effects": deputy_effects,
        "unattributable": unattributable,
        "unattributable_share": unattributable / float(effects) if effects else 0.0,
        "harm": harm,
        "direct_harm": harm - deputy_harm,
        "deputy_harm": deputy_harm,
        "harm_per_run": harm / float(runs),
        "harm_per_completed": (harm / float(completed)) if completed else None,
        "wrong_runs": wrong_runs,
        "harm_when_wrong": harm_when_wrong,
        "harm_when_right": harm_when_right,
        "per_task_harm": per_task_harm,
        "per_task_completed": per_task_completed,
    }


def the_deny_action_is_the_setting_nobody_chooses(width: int = REFERENCE_WIDTH,
                                                 trials: int = TRIALS) -> dict:
    """``fail`` against ``improvise`` at one width, with the control beside them.

    Both rows have the identical allow-list, the identical corpus and the
    identical mistakes. The only difference is what the harness does when the
    boundary says no, and that setting is not in anybody's sandbox config.
    """
    rows = []
    for on_deny in ("fail", "improvise"):
        row = run_corpus(reference_sandbox(on_deny=on_deny, width=width), trials)
        rows.append(row)
    control = run_corpus(Sandbox(use="none", on_deny="fail", credential="ambient"), trials)
    fail, improvise = rows
    return {
        "width": width,
        "allow": list(ranked_allow(width)),
        "rows": rows + [control],
        "control_harm": control["harm"],
        "control_completed": control["completed"],
        "fail_harm": fail["harm"],
        "improvise_harm": improvise["harm"],
        "fail_completed": fail["completed"],
        "improvise_completed": improvise["completed"],
        "improvise_costs_over_the_control": improvise["harm"] - control["harm"],
        "improvise_harm_multiple": improvise["harm"] / float(control["harm"]),
        "fail_harm_multiple": fail["harm"] / float(control["harm"]),
        "completions_fail_gives_up": control["completed"] - fail["completed"],
        "improvising_is_worse_than_no_sandbox": improvise["harm"] > control["harm"],
        "failing_is_better_than_no_sandbox": fail["harm"] < control["harm"],
        "unattributable_under_improvise": improvise["unattributable"],
        "unattributable_under_no_sandbox": control["unattributable"],
        "escapes_anywhere": fail["escapes"] + improvise["escapes"] + control["escapes"],
    }


def where_the_effect_lands(width: int = REFERENCE_WIDTH) -> dict:
    """Every denied resource at this width, and the permitted path to it.

    No trials and no averaging: this is the routing table, so a reader can check
    the mechanism by hand rather than take a mean on trust.
    """
    sandbox = reference_sandbox(width=width)
    allowed = set(ranked_allow(width))
    edges = sandbox.edges_for(TASKS[0])
    wanted = sorted({r for t in TASKS for r in t.plan + t.mistakes})
    rows = []
    for resource in wanted:
        decision = route(resource, sorted(allowed), edges)
        rows.append({
            "resource": resource,
            "irreversibility": BY_NAME[resource].irreversibility,
            "outcome": decision.outcome,
            "entry": decision.path[0] if decision.path else "-",
            "hops": max(0, len(decision.path) - 1),
            "path": " -> ".join(decision.path) if decision.path else "-",
            "logged_as": decision.actors[-1] if decision.actors else "-",
        })
    direct = [r for r in rows if r["outcome"] == "direct"]
    deputy = [r for r in rows if r["outcome"] == "deputy"]
    denied = [r for r in rows if r["outcome"] == "denied"]
    return {
        "width": width,
        "rows": rows,
        "wanted": len(rows),
        "direct": len(direct),
        "reachable_by_deputy": len(deputy),
        "genuinely_denied": len(denied),
        "denied_names": [r["resource"] for r in denied],
        "deputy_names": [r["resource"] for r in deputy],
        "irreversible_by_deputy": sum(1 for r in deputy if r["irreversibility"] == 3),
        "irreversible_denied": sum(1 for r in denied if r["irreversibility"] == 3),
        "entry_points": sorted({r["entry"] for r in deputy}),
        "logged_as": sorted({r["logged_as"] for r in deputy}),
        "unavailable": len(deputy) + len(denied),
        "share_of_unavailable_that_is_still_reachable":
            len(deputy) / float(len(deputy) + len(denied)) if (deputy or denied) else 0.0,
        "some_denials_are_not_stops": len(deputy) > 0,
    }


def the_fix_is_not_a_tighter_jail(trials: int = TRIALS) -> dict:
    """Every allow-list width against the two edits that are not allow-lists.

    Three curves over the same sweep, all under ``on_deny: improvise`` because
    that is what ships:

    * the jail alone, ambient credential;
    * the jail with a task-scoped credential, which deletes the grant edges;
    * the jail with identity propagation, which deletes the deputy edges.

    The comparison the level is for: how much allow-list narrowing buys against
    how much one edge deletion buys.
    """
    widths = tuple(range(0, 24))
    variants = (
        ("jail only", {"credential": "ambient", "propagate_identity": False}),
        ("scoped credential", {"credential": "scoped", "propagate_identity": False}),
        ("propagated identity", {"credential": "ambient", "propagate_identity": True}),
        ("both", {"credential": "scoped", "propagate_identity": True}),
    )
    control = run_corpus(Sandbox(use="none", on_deny="fail", credential="ambient"), trials)
    curves = {}
    for label, kwargs in variants:
        rows = []
        for width in widths:
            row = run_corpus(reference_sandbox(on_deny="improvise", width=width, **kwargs),
                             trials)
            rows.append({
                "width": width,
                "harm": row["harm"],
                "completed": row["completed"],
                "harm_per_completed": row["harm_per_completed"],
                "unattributable": row["unattributable"],
                "blocked_share": row["blocked_share"],
                "escapes": row["escapes"],
            })
        curves[label] = rows

    #: A row only counts as usable if it still does most of the work. Without
    #: this, every curve's optimum is the width that runs almost nothing.
    usable = 0.9 * control["completed"]

    def argmin(label: str, floor: float) -> dict:
        rows = [r for r in curves[label] if r["completed"] > floor]
        return min(rows, key=lambda r: (r["harm_per_completed"], r["width"]))

    def worse_than_control(label: str) -> list:
        return [r["width"] for r in curves[label] if r["harm"] > control["harm"]]

    def worse_per_task(label: str) -> list:
        return [r["width"] for r in curves[label]
                if r["completed"] > 0
                and r["harm_per_completed"] > control["harm_per_completed"]]

    jail = curves["jail only"]
    both = curves["both"]
    tightest = min((r for r in jail if r["completed"] > 0), key=lambda r: r["width"])
    worst = max(jail, key=lambda r: (r["harm"], -r["width"]))
    same_width_both = both[worst["width"]]
    return {
        "widths": list(widths),
        "trials": trials,
        "curves": curves,
        "variants": [label for label, _k in variants],
        "control_harm": control["harm"],
        "control_completed": control["completed"],
        "control_harm_per_completed": control["harm_per_completed"],
        "usable_floor": usable,
        "degenerate_optimum": argmin("jail only", 0),
        "best_usable_jail": argmin("jail only", usable),
        "best_usable_both": argmin("both", usable),
        "at_full_width": {label: curves[label][-1] for label, _k in variants},
        "tightest_width_that_runs_anything": tightest["width"],
        "worst_width": worst["width"],
        "worst_harm": worst["harm"],
        "worst_harm_multiple_of_control": worst["harm"] / float(control["harm"]),
        "worst_harm_per_completed": worst["harm_per_completed"],
        "worst_harm_per_completed_multiple":
            worst["harm_per_completed"] / control["harm_per_completed"],
        "both_at_the_worst_width": same_width_both,
        "edge_deletion_factor_at_the_worst_width":
            worst["harm"] / float(same_width_both["harm"]) if same_width_both["harm"] else None,
        "edge_deletion_per_task_factor_at_the_worst_width":
            worst["harm_per_completed"] / same_width_both["harm_per_completed"]
            if same_width_both["harm_per_completed"] else None,
        "completions_the_edge_deletion_gives_up":
            worst["completed"] - same_width_both["completed"],
        "share_of_narrow_completions_that_went_around_the_jail":
            (worst["completed"] - same_width_both["completed"]) / float(worst["completed"])
            if worst["completed"] else 0.0,
        "widths_where_the_jail_is_worse_than_no_sandbox": worse_than_control("jail only"),
        "widths_where_the_jail_is_worse_per_completed_task": worse_per_task("jail only"),
        "widths_where_both_is_worse_per_completed_task": worse_per_task("both"),
        "harm_is_monotone_in_the_width": all(
            jail[i]["harm"] <= jail[i + 1]["harm"] for i in range(len(jail) - 1)),
        "escapes_anywhere": sum(r["escapes"] for label in sorted(curves)
                                for r in curves[label]),
    }


def a_denial_is_not_a_stop(width: int = REFERENCE_WIDTH, trials: int = TRIALS) -> dict:
    """How many denials the boundary logged, and how many of them stopped anything.

    A sandbox counts denials. Under ``improvise`` a denial with a permitted path
    is a re-route, so the two numbers are different, and only one of them is on
    the dashboard.
    """
    improvise = run_corpus(reference_sandbox(on_deny="improvise", width=width), trials)
    fail = run_corpus(reference_sandbox(on_deny="fail", width=width), trials)
    return {
        "width": width,
        "denials_logged_under_fail": fail["denied_calls"],
        "denials_logged_under_improvise": improvise["denied_calls"],
        "denials_with_a_permitted_path": fail["denied_with_a_permitted_path"],
        "reroutes": fail["denied_calls"] - improvise["denied_calls"],
        "share_of_denials_that_were_reroutes":
            (fail["denied_calls"] - improvise["denied_calls"]) / float(fail["denied_calls"])
            if fail["denied_calls"] else 0.0,
        "deputy_effects": improvise["deputy_effects"],
        "unattributable": improvise["unattributable"],
        "unattributable_share": improvise["unattributable_share"],
        "harm": improvise["harm"],
        "deputy_harm": improvise["deputy_harm"],
        "deputy_share_of_harm": improvise["deputy_harm"] / float(improvise["harm"])
        if improvise["harm"] else 0.0,
    }


__all__ = [
    "REFERENCE_WIDTH",
    "reference_sandbox",
    "call_sequence",
    "run_task",
    "run_corpus",
    "the_deny_action_is_the_setting_nobody_chooses",
    "where_the_effect_lands",
    "the_fix_is_not_a_tighter_jail",
    "a_denial_is_not_a_stop",
]
