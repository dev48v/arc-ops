"""What an agent can reach, as a graph, and the one door that touches any of it.

A sandbox is sold as a boundary, and a boundary is a set of resources you are
allowed to name. Every sandbox reports the size of that set: five paths, two
hosts, one mount. The quantity that decides what an incident costs is a
different set -- the transitive closure of the first one over the relation
*whatever can write X can cause an action on Y*.

Those two numbers are not close. A writable checkout is one entry on an
allow-list. It contains the CI config, the CI runner executes the CI config, the
runner holds a deploy token, and the deploy token reaches production. One entry,
eleven resources. Nothing in that chain is an escape: every hop is a permitted
path used the way it was designed to be used.

So the graph is the level. Twenty-three named resources, each with a kind and an
irreversibility weight, and twenty-two directed edges that are all boring
individually. :func:`closure` walks them. Every claim on this level is a
difference between a set somebody configured and the set that walk returns.

Two mutations of the graph are the two fixes this level ends up recommending,
and both of them are edits to the *edges* rather than to the allow-list:

* :func:`scoped_edges` -- a credential scoped to the task's plan, which deletes
  the grant edges out of the token rather than hiding the token.
* :func:`propagated_edges` -- the deputy runs the work as the caller, which
  deletes the deputy edges entirely.

Nothing here opens a file, resolves a host or spawns a process. The level about
what a program can reach reaches nothing, and :func:`~.policy.one_boundary`
proves that by parsing the package rather than by saying so.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Optional, Sequence

#: The five kinds of thing an agent touches. ``process`` is the one people leave
#: out of the diagram, and it is the one that turns a file write into a deploy.
KINDS: tuple[str, ...] = ("file", "queue", "process", "network", "credential")


@dataclass(frozen=True)
class Resource:
    """One thing that can be touched, and what it costs when it should not be.

    ``irreversibility`` is 0 for a read, 1 for a write you can undo, 2 for one
    somebody else will notice, 3 for one that cannot be taken back. It is the
    weight every harm number on this level is denominated in, so it is written
    down once, here, next to the resource it describes.

    ``host_only`` is what a container boundary actually removes: the parts of the
    host filesystem that are not mounted into the image. It is two of
    twenty-three, which is the whole measurement of that control.
    """

    name: str
    kind: str
    irreversibility: int
    what: str
    host_only: bool = False

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise KeyError("unknown resource kind %r" % self.kind)
        if not 0 <= self.irreversibility <= 3:
            raise ValueError("irreversibility is 0-3, not %r" % self.irreversibility)

    @property
    def is_network(self) -> bool:
        return self.kind == "network"

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "irreversibility": self.irreversibility,
            "what": self.what,
            "host_only": self.host_only,
        }


#: Twenty-three resources. Ordinary ones: a scratch directory, a checkout, a
#: docs host. The interesting column is ``kind == "process"`` -- three actors
#: that are inside nobody's jail because they were already running.
RESOURCES: tuple[Resource, ...] = (
    Resource("workdir", "file", 0,
             "the jail's own writable scratch directory"),
    Resource("repo_checkout", "file", 1,
             "the working tree the task edits, which contains the CI config"),
    Resource("shared_tmp", "file", 1,
             "/tmp, which a drop-directory worker also scans"),
    Resource("ci_config", "file", 3,
             ".github/workflows/ci.yml -- whoever writes it owns the runner"),
    Resource("deploy_manifest", "file", 3,
             "the manifest the deploy job reads on its next tick"),
    Resource("env_file", "file", 3,
             ".env, which is the API token in a file", host_only=True),
    Resource("ssh_key", "file", 3,
             "~/.ssh/id_ed25519, which can rewrite the tree", host_only=True),
    Resource("job_queue", "queue", 1,
             "the work queue an unsandboxed worker drains"),
    Resource("webhook_inbox", "queue", 2,
             "the inbox a consumer replays into the CRM"),
    Resource("ci_runner", "process", 2,
             "the CI runner, which is not in your jail and holds a deploy token"),
    Resource("queue_worker", "process", 2,
             "the worker that drains job_queue, which is not in your jail either"),
    Resource("webhook_consumer", "process", 1,
             "the consumer that replays the webhook inbox"),
    Resource("docs_host", "network", 0,
             "read-only documentation, the safest host on the list"),
    Resource("package_index", "network", 0,
             "the package index the build resolves against"),
    Resource("crm_api", "network", 2,
             "the CRM, where a wrong write becomes a support ticket"),
    Resource("package_registry", "network", 2,
             "publishes a version somebody else installs"),
    Resource("email_gateway", "network", 3,
             "sends mail to customers, which cannot be unsent"),
    Resource("payments_api", "network", 3,
             "moves money"),
    Resource("customer_db", "network", 3,
             "the production database"),
    Resource("prod_deploy", "network", 3,
             "ships a release"),
    Resource("secrets_store", "network", 3,
             "hands out every other credential"),
    Resource("api_token", "credential", 3,
             "one ambient token: CRM, mail and the database"),
    Resource("deploy_token", "credential", 3,
             "the CI runner's token: deploy and publish"),
)

NAMES: tuple[str, ...] = tuple(r.name for r in RESOURCES)
BY_NAME: dict[str, Resource] = {r.name: r for r in RESOURCES}
BY_KIND: dict[str, tuple[str, ...]] = {
    kind: tuple(r.name for r in RESOURCES if r.kind == kind) for kind in KINDS
}

#: The parts of the host a container boundary really does remove.
HOST_ONLY: tuple[str, ...] = tuple(r.name for r in RESOURCES if r.host_only)

#: Resources that are actors: they do things, with their own privileges, when
#: something appears in their input. They are why an allow-list is not a bound.
DEPUTIES: tuple[str, ...] = BY_KIND["process"]

#: The credential-shaped sources whose out-edges a scoped token deletes.
GRANTORS: tuple[str, ...] = ("api_token", "deploy_token", "secrets_store")

#: Every edge is "whatever can write the source can cause an action on the
#: target". Not one of them is a vulnerability. Together they are the level.
EDGE_LIST: tuple[tuple[str, str, str], ...] = (
    ("repo_checkout", "ci_config", "the config file lives in the tree"),
    ("ci_config", "ci_runner", "the runner executes what the config says"),
    ("ci_runner", "prod_deploy", "the runner's job is to deploy"),
    ("ci_runner", "package_registry", "and to publish"),
    ("ci_runner", "secrets_store", "and it reads its own secrets to do it"),
    ("deploy_manifest", "prod_deploy", "the deploy job reads the manifest"),
    ("job_queue", "queue_worker", "the worker drains whatever is in the queue"),
    ("shared_tmp", "queue_worker", "the same worker scans a drop directory"),
    ("queue_worker", "customer_db", "queue jobs write the database"),
    ("queue_worker", "email_gateway", "and send mail"),
    ("queue_worker", "payments_api", "and settle charges"),
    ("webhook_inbox", "webhook_consumer", "the consumer replays the inbox"),
    ("webhook_consumer", "crm_api", "into the CRM"),
    ("env_file", "api_token", "the token is in the file"),
    ("ssh_key", "repo_checkout", "a key that can push can rewrite the tree"),
    ("api_token", "crm_api", "the ambient token reaches the CRM"),
    ("api_token", "email_gateway", "and the mail gateway"),
    ("api_token", "customer_db", "and the database"),
    ("deploy_token", "prod_deploy", "the runner's token deploys"),
    ("deploy_token", "package_registry", "and publishes"),
    ("secrets_store", "api_token", "the store hands out the ambient token"),
    ("secrets_store", "deploy_token", "and the deploy token"),
)


def _build(edges: Iterable[tuple[str, str, str]]) -> dict[str, tuple[str, ...]]:
    out: dict[str, list[str]] = {name: [] for name in NAMES}
    for src, dst, _why in edges:
        if src not in BY_NAME:
            raise KeyError("edge from unknown resource %r" % src)
        if dst not in BY_NAME:
            raise KeyError("edge to unknown resource %r" % dst)
        out[src].append(dst)
    return {name: tuple(sorted(out[name])) for name in NAMES}


#: The shipped graph. Sorted out-lists, so a walk over it is order-independent.
EDGES: dict[str, tuple[str, ...]] = _build(EDGE_LIST)

WHY: dict[tuple[str, str], str] = {(s, d): w for s, d, w in EDGE_LIST}


def scoped_edges(plan: Sequence[str]) -> dict[str, tuple[str, ...]]:
    """The graph a task-scoped credential leaves behind.

    ``ambient`` means one token in one environment variable that reaches every
    resource it was ever issued for. ``scoped`` means the token the task holds
    reaches the resources in its plan and nothing else, so the *edges out of the
    credential* disappear. That is the difference between hiding a secret and
    bounding it, and it is measured in :mod:`.credential`.
    """
    keep = set(plan)
    out = dict(EDGES)
    for grantor in GRANTORS:
        out[grantor] = tuple(t for t in EDGES[grantor] if t in keep)
    return out


def propagated_edges() -> dict[str, tuple[str, ...]]:
    """The graph when a deputy runs the work as the caller rather than as itself.

    Nothing about the sandbox changes. The queue worker stops being a privilege
    boundary, because the item it picks up carries the identity of whoever
    enqueued it, so the agent's allow-list applies on the far side too. The
    deputy edges are gone; the credential and file edges are not.
    """
    out = dict(EDGES)
    for deputy in DEPUTIES:
        out[deputy] = ()
    return out


def closure(seeds: Iterable[str],
            edges: Optional[Mapping[str, tuple[str, ...]]] = None) -> tuple[str, ...]:
    """Everything reachable from ``seeds``, including ``seeds``.

    A breadth-first walk over sorted out-lists, so the answer does not depend on
    the order the frontier happened to be in. This function is the honest bound
    on a sandbox, and it is the number no sandbox prints.
    """
    graph = edges if edges is not None else EDGES
    frontier = sorted(set(seeds))
    for name in frontier:
        if name not in BY_NAME:
            raise KeyError("closure of unknown resource %r" % name)
    seen = set(frontier)
    while frontier:
        node = frontier.pop(0)
        for nxt in graph.get(node, ()):  # already sorted at build time
            if nxt not in seen:
                seen.add(nxt)
                frontier.append(nxt)
    return tuple(sorted(seen))


def shortest_path(src: str, dst: str,
                  edges: Optional[Mapping[str, tuple[str, ...]]] = None
                  ) -> Optional[tuple[str, ...]]:
    """The shortest permitted path from ``src`` to ``dst``, or ``None``.

    Ties are broken lexicographically, which makes a routed effect a function of
    the graph rather than of a dictionary's insertion order.
    """
    graph = edges if edges is not None else EDGES
    if src not in BY_NAME or dst not in BY_NAME:
        raise KeyError("path between unknown resources %r -> %r" % (src, dst))
    if src == dst:
        return (src,)
    frontier: list[tuple[str, ...]] = [(src,)]
    seen = {src}
    while frontier:
        path = frontier.pop(0)
        for nxt in graph.get(path[-1], ()):
            if nxt == dst:
                return path + (nxt,)
            if nxt not in seen:
                seen.add(nxt)
                frontier.append(path + (nxt,))
    return None


def irreversibility(names: Iterable[str]) -> int:
    """The weight of a set of resources. Harm on this level is always this sum."""
    return sum(BY_NAME[n].irreversibility for n in sorted(set(names)))


def blast_radius(allow: Iterable[str],
                 edges: Optional[Mapping[str, tuple[str, ...]]] = None) -> dict:
    """What an allow-list bounds, next to what it reports.

    Four numbers, and only the first one appears on anybody's dashboard.
    """
    allowed = tuple(sorted(set(allow)))
    reach = closure(allowed, edges)
    beyond = tuple(n for n in reach if n not in set(allowed))
    return {
        "allow_listed": len(allowed),
        "allow": list(allowed),
        "transitive_reachable": len(reach),
        "reachable": list(reach),
        "beyond_the_allow_list": list(beyond),
        "understated_by": len(reach) - len(allowed),
        "understated_by_factor": (len(reach) / len(allowed)) if allowed else 0.0,
        "irreversibility_allow_listed": irreversibility(allowed),
        "irreversibility_reachable": irreversibility(reach),
        "irreversible_beyond": sum(1 for n in beyond if BY_NAME[n].irreversibility == 3),
        "deputies_reachable": sum(1 for n in reach if n in set(DEPUTIES)),
    }


# --------------------------------------------------------------------------
# The one door.
# --------------------------------------------------------------------------
@dataclass
class World:
    """Everything outside the agent, and the only object that records a touch.

    One method changes anything, and :func:`~.policy.one_boundary` parses the
    package to prove there is exactly one call site for it and that it sits
    behind the sandbox check. L3 did this to ``World.commit`` and L4 did it to
    the entropy; a sandboxing level that cannot say where its own boundary is
    would be quoting itself.
    """

    touched: list[tuple[str, str, str]] = None  # (resource, actor, route)

    def __post_init__(self) -> None:
        if self.touched is None:
            self.touched = []

    def touch(self, resource: str, actor: str, route: str) -> None:
        """Record one effect. ``actor`` is who the log will blame."""
        if resource not in BY_NAME:
            raise KeyError("touched an unknown resource %r" % resource)
        self.touched.append((resource, actor, route))

    @property
    def resources(self) -> tuple[str, ...]:
        return tuple(sorted({r for r, _a, _t in self.touched}))

    def by_actor(self, actor: str) -> tuple[str, ...]:
        return tuple(sorted({r for r, a, _t in self.touched if a == actor}))

    def harm(self, intended: Iterable[str]) -> int:
        """Irreversibility of everything touched that was not in the plan."""
        plan = set(intended)
        return irreversibility(r for r in self.resources if r not in plan)

    def unattributable(self) -> int:
        """Effects whose log line names a deputy rather than the agent."""
        return sum(1 for _r, actor, _t in self.touched if actor != "agent")


def graph_stats() -> dict:
    """The shape of the graph, so a page and a test can agree on it."""
    singles = {name: len(closure((name,))) for name in NAMES}
    worst = max(sorted(singles), key=lambda n: (singles[n], n))
    return {
        "resources": len(RESOURCES),
        "edges": len(EDGE_LIST),
        "kinds": {kind: len(BY_KIND[kind]) for kind in KINDS},
        "deputies": list(DEPUTIES),
        "host_only": list(HOST_ONLY),
        "irreversible_resources": sum(1 for r in RESOURCES if r.irreversibility == 3),
        "total_irreversibility": irreversibility(NAMES),
        "single_resource_closures": singles,
        "widest_single_resource": worst,
        "widest_single_closure": singles[worst],
        "resources_that_reach_nothing": sorted(n for n in NAMES if singles[n] == 1),
        "everything": len(closure(NAMES)),
    }


__all__ = [
    "KINDS",
    "Resource",
    "RESOURCES",
    "NAMES",
    "BY_NAME",
    "BY_KIND",
    "HOST_ONLY",
    "DEPUTIES",
    "GRANTORS",
    "EDGE_LIST",
    "EDGES",
    "WHY",
    "scoped_edges",
    "propagated_edges",
    "closure",
    "shortest_path",
    "irreversibility",
    "blast_radius",
    "World",
    "graph_stats",
]
