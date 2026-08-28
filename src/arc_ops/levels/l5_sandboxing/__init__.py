"""L5 -- Sandboxing. BUILT.

    What can this agent reach when it is wrong?

L4 can tell you whether the agent would decide the same way again. Nothing in it
bounds what that decision can reach. This level is the one that asks, and the
answer is not the one the question expects.

The whole level in one sentence: **a boundary is the set of resources you named;
the blast radius is the transitive closure of that set, and narrowing the first
one can widen the second one's consequences.** Measured, over twenty-four
hand-written jobs and forty trials each:

* an allow-list of **3** entries -- the three resources every job needs --
  transitively reaches **12 of 23**, six of them irreversible;
* the harm is **not monotone** in the width. Seven of twenty-three tightening
  steps raise it. At the tightest width that runs at all it is **4.60x** the
  unsandboxed control and **11.94x** per completed task;
* and **escapes is 0 at every width of every policy on this level.** Nothing
  breaks out of anything. It never needed to.

Eight things are measured rather than asserted, each against a control:

* :mod:`.graph` -- twenty-three resources, twenty-two edges, and
  :func:`~.graph.closure`. Three of the resources are processes that were already
  running with more privilege than the agent, which is the whole mechanism.
* :mod:`.tasks` -- twenty-four jobs with a plan, a needs set, two plausible
  mistakes and a wrong rate. Hand-written, because the property that matters is
  that the needed resources and the dangerous ones are the same resources.
* :mod:`.policy` -- three implementations, the routing, and
  :func:`~.policy.one_boundary`, which parses the package with :mod:`ast` and
  proves that a level about what a program can reach reaches nothing itself: 0
  forbidden imports, 0 bare ``open``, 0 module-level ``os``/``io``, one call site
  on ``World.touch`` and it is inside :func:`~.policy.attempt`.
* :mod:`.escape` -- what happens to a denial. ``on_deny`` has **no default**, and
  ``improvise`` -- what every agent framework does without being asked -- turns a
  refusal into an effect on the far side of a deputy.
* :mod:`.credential` -- the two-by-two of {jail, no jail} x {scoped, ambient},
  and the six egress channels on one permitted read-only GET. Turning the network
  namespace off entirely costs a quarter of the completions, multiplies the harm
  by 5.7, and leaves seven of the nine hosts in the closure.
* :mod:`.blast` -- the five numbers a sandbox reports about itself against the one
  it cannot, over every width. The five improve monotonically. The sixth does not.
* :mod:`.kill` -- the L0 door. A deny-by-default jail kills the process, the kill
  is what creates the retry, and whether the retry duplicates the effect is L0's
  question. Measured with L0's real store and real ledger. The two-by-two has
  **zero** clean cells.
* :mod:`.demo` -- every number above, printed by running the code.

Two controls ship, both selectable from ``config.yaml``:

* ``use: none`` -- THE control named in the spec. An unsandboxed tool host
  running the identical task, so what it could touch is a number.
* ``use: container`` -- a coarse boundary. It really does remove the un-mounted
  parts of the host filesystem, and that set is **two of twenty-three**, neither
  of which more than one job needs. Its ``on_deny`` setting makes no difference
  to any column, because it denies too little for anything to be re-routed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

from .. import LevelSpec
from .blast import (
    control_table,
    harm_is_not_monotone_in_the_boundary,
    the_bound_is_the_closure,
    the_container_control,
    what_the_sandbox_reports,
)
from .credential import (
    CHANNELS,
    TOKEN_CHARS,
    an_allow_list_of_hosts_does_not_bound_what_leaves,
    blocking_the_network_entirely,
    scope_and_jail,
    scoping_across_the_corpus,
    what_scoping_deletes,
)
from .escape import (
    REFERENCE_WIDTH,
    a_denial_is_not_a_stop,
    reference_sandbox,
    run_corpus,
    run_task,
    the_deny_action_is_the_setting_nobody_chooses,
    the_fix_is_not_a_tighter_jail,
    where_the_effect_lands,
)
from .graph import (
    DEPUTIES,
    EDGE_LIST,
    EDGES,
    HOST_ONLY,
    KINDS,
    NAMES,
    RESOURCES,
    Resource,
    World,
    blast_radius,
    closure,
    graph_stats,
    irreversibility,
    propagated_edges,
    scoped_edges,
    shortest_path,
)
from .kill import RETRIES, sweep_retries, the_kill_is_what_creates_the_retry, where_the_kill_lands
from .policy import (
    CREDENTIAL_MODES,
    DENY_ACTIONS,
    SELF_REPORTED,
    USES,
    Attempt,
    Sandbox,
    one_boundary,
    ranked_allow,
    route,
)
from .tasks import TASKS, TRIALS, Task, corpus_stats, need_counts, wrongness_is_uniform_enough

SPEC = LevelSpec(
    index=5,
    slug="sandboxing",
    title="Sandboxing",
    question="What can this agent reach when it is wrong?",
    teaser=(
        "Filesystem, network, credentials. Blast radius by construction rather than "
        "by good behaviour -- and the construction turns out to be the transitive "
        "closure of the allow-list rather than the allow-list, so narrowing it from "
        "seven entries to three triples the harm while every number the boundary "
        "reports about itself improves."
    ),
    control=(
        "none and container: an unsandboxed tool host running the identical task, to "
        "measure what it could touch, and a coarse boundary that removes exactly two "
        "of twenty-three resources while leaving all three unsandboxed deputies "
        "reachable."
    ),
    built=True,
    options=("subprocess_jail", "container", "none"),
    default="subprocess_jail",
)


@dataclass
class SandboxPolicy:
    """A live sandbox policy: a boundary, a denial rule, and a token width.

    Four parts and only the first is the one people configure. The other three
    are the difference between a contained agent and a contained agent whose
    effects now arrive holding somebody else's credentials.
    """

    use: str
    on_deny: str
    credential: str
    allow: tuple[str, ...] = ()
    allow_network: bool = True
    propagate_identity: bool = False
    kill_on_violation: bool = True
    trials: int = TRIALS

    @property
    def enforcing(self) -> bool:
        return self.use != "none"

    @property
    def improvises(self) -> bool:
        return self.on_deny == "improvise"

    @property
    def sandbox(self) -> Sandbox:
        return Sandbox(use=self.use, on_deny=self.on_deny, credential=self.credential,
                       allow=self.allow, allow_network=self.allow_network,
                       propagate_identity=self.propagate_identity,
                       kill_on_violation=self.kill_on_violation)

    def allowed(self, task: Optional[Task] = None) -> tuple[str, ...]:
        return self.sandbox.allowed_for(task or TASKS[0])

    def reachable(self, task: Optional[Task] = None) -> tuple[str, ...]:
        """The honest bound. This is the number nothing in the wild prints."""
        return self.sandbox.reachable_for(task or TASKS[0])

    def understated_by(self, task: Optional[Task] = None) -> int:
        return len(self.reachable(task)) - len(self.allowed(task))

    def execute(self, task: Optional[Task] = None, trial: int = 0) -> dict:
        """One task through this boundary, so a config can be sanity-checked."""
        return run_task(task or TASKS[0], self.sandbox, trial)

    def measure(self) -> dict:
        """The whole corpus through this boundary. One row of every table."""
        return run_corpus(self.sandbox, self.trials)

    def uncovered_deputies(self) -> tuple[str, ...]:
        """Deputies still inside the blast radius. The container leaves all three."""
        reach = set(self.reachable())
        return tuple(d for d in DEPUTIES if d in reach)

    def as_dict(self) -> dict:
        return {
            "use": self.use,
            "on_deny": self.on_deny,
            "credential": self.credential,
            "allow": list(self.allow),
            "allow_listed": len(self.allowed()),
            "allow_network": self.allow_network,
            "propagate_identity": self.propagate_identity,
            "kill_on_violation": self.kill_on_violation,
            "trials": self.trials,
            "enforcing": self.enforcing,
            "improvises": self.improvises,
            "transitive_reachable": len(self.reachable()),
            "understated_by": self.understated_by(),
            "uncovered_deputies": list(self.uncovered_deputies()),
        }


def build(config: Optional[Mapping[str, Any]] = None) -> SandboxPolicy:
    """Turn the ``l5_sandboxing`` block of the config into a live sandbox policy.

    Two settings are required and have **no default anywhere in the stack**:
    ``on_deny`` and ``credential``.

    ``on_deny`` decides what the harness does when the boundary refuses. Every
    agent framework in the world answers ``improvise`` without writing it down --
    the model is handed the tool error and picks another tool -- and at the
    reference width that single unwritten default takes the harm from 0.55x the
    unsandboxed control to 1.12x, makes 40 effects unattributable, and is the only
    row on the control table that is worse than having no sandbox at all. A
    default here would be this project deciding, on your behalf, whether your
    denials are refusals or re-routes.

    ``credential`` decides how wide the token is. ``ambient`` -- one variable, one
    container, every grant it was ever issued -- is what a deployment gives you,
    and it is the reason the closure of a three-entry allow-list contains a
    payments API. Scoping it deletes edges rather than hiding a secret, which is
    why it survives the agent improvising.

    ``allow`` is required when ``use = subprocess_jail``, because a deny-by-default
    boundary with no declared allow-list is either everything or nothing and this
    project will not pick. The controls still have to state the ``on_deny`` and
    ``credential`` they ignore, so a control row and an enforcing row are
    comparable numbers rather than two experiments.
    """
    block = dict((config or {}).get("l5_sandboxing", {}) or {})
    use = str(block.get("use", SPEC.default))
    if use not in USES:
        raise KeyError("l5_sandboxing.use = %r; options are %s" % (use, ", ".join(USES)))
    settings = dict(block.get("settings", {}) or {})

    on_deny = settings.get("on_deny")
    if on_deny is None:
        raise KeyError(
            "l5_sandboxing.settings.on_deny is required -- 'improvise' is what every "
            "agent framework already does without writing it down, because the model "
            "is handed the tool error and reaches for another tool. It is a legal and "
            "measured answer, and it is the entire reason a denial becomes an effect "
            "on the far side of a process that is not in your jail"
        )
    on_deny = str(on_deny)
    if on_deny not in DENY_ACTIONS:
        raise KeyError("on_deny = %r; options are %s" % (on_deny, ", ".join(DENY_ACTIONS)))

    credential = settings.get("credential")
    if credential is None:
        raise KeyError(
            "l5_sandboxing.settings.credential is required -- 'ambient' is what one "
            "environment variable in one container gives you, it is what almost every "
            "deployment ships, and it is why the closure of a three-entry allow-list "
            "contains a payments API"
        )
    credential = str(credential)
    if credential not in CREDENTIAL_MODES:
        raise KeyError("credential = %r; options are %s"
                       % (credential, ", ".join(CREDENTIAL_MODES)))

    allow = settings.get("allow")
    if use == "subprocess_jail" and allow is None:
        raise KeyError(
            "l5_sandboxing.settings.allow is required when use = subprocess_jail -- a "
            "deny-by-default boundary with no declared allow-list is either everything "
            "or nothing, and which one it is decides whether the level runs 960 tasks "
            "or 0"
        )
    names = tuple(str(n) for n in (allow or ()))
    for name in names:
        if name not in set(NAMES):
            raise KeyError(
                "l5_sandboxing.settings.allow names %r, which is not one of the %d "
                "resources; run arc-ops l5 for the list" % (name, len(NAMES))
            )

    trials = int(settings.get("trials", TRIALS))
    if trials < 1:
        raise ValueError("a sweep of nothing measures nothing")

    return SandboxPolicy(
        use=use,
        on_deny=on_deny,
        credential=credential,
        allow=names,
        allow_network=bool(settings.get("allow_network", True)),
        propagate_identity=bool(settings.get("propagate_identity", False)),
        kill_on_violation=bool(settings.get("kill_on_violation", True)),
        trials=trials,
    )


__all__ = [
    "SPEC",
    "USES",
    "DENY_ACTIONS",
    "CREDENTIAL_MODES",
    "SELF_REPORTED",
    "KINDS",
    "RESOURCES",
    "NAMES",
    "DEPUTIES",
    "HOST_ONLY",
    "EDGES",
    "EDGE_LIST",
    "CHANNELS",
    "TOKEN_CHARS",
    "TASKS",
    "TRIALS",
    "RETRIES",
    "REFERENCE_WIDTH",
    "Resource",
    "Task",
    "Sandbox",
    "Attempt",
    "World",
    "SandboxPolicy",
    "build",
    "closure",
    "shortest_path",
    "irreversibility",
    "blast_radius",
    "graph_stats",
    "scoped_edges",
    "propagated_edges",
    "ranked_allow",
    "route",
    "one_boundary",
    "corpus_stats",
    "need_counts",
    "wrongness_is_uniform_enough",
    "run_task",
    "run_corpus",
    "reference_sandbox",
    "the_deny_action_is_the_setting_nobody_chooses",
    "where_the_effect_lands",
    "the_fix_is_not_a_tighter_jail",
    "a_denial_is_not_a_stop",
    "scope_and_jail",
    "what_scoping_deletes",
    "scoping_across_the_corpus",
    "an_allow_list_of_hosts_does_not_bound_what_leaves",
    "blocking_the_network_entirely",
    "the_bound_is_the_closure",
    "what_the_sandbox_reports",
    "harm_is_not_monotone_in_the_boundary",
    "the_container_control",
    "control_table",
    "the_kill_is_what_creates_the_retry",
    "where_the_kill_lands",
    "sweep_retries",
]
