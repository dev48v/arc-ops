"""The three sandboxes, the one call site that touches anything, and the routing.

Three implementations, all selectable from ``config.yaml``:

* ``subprocess_jail`` -- deny by default, an explicit allow-list of resource
  names, and a kill on the first violation. The fine-grained one.
* ``container`` -- a coarse boundary. The image sees a mount and a network
  namespace, so everything in the tree and every host is reachable and the
  credential is inside. It removes exactly the parts of the host filesystem that
  are not mounted, which is **two of twenty-three resources**, and that is the
  entire measurement of this control.
* ``none`` -- THE control named in the spec: an unsandboxed tool host running the
  identical task, so what it could touch is a number rather than a worry.

Two settings have no default anywhere in the stack, and both of them are
decisions a sandbox silently makes for you today:

``on_deny``
    ``fail`` or ``improvise``. What the harness does when the sandbox says no.
    ``improvise`` is what every agent framework does -- the model sees the tool
    error and picks a different tool -- and it is the reason a denial becomes an
    effect on the far side of a deputy instead of a stop.

``credential``
    ``ambient`` or ``scoped``. Whether the token the task holds reaches
    everything it was ever issued for, or only the resources in this task's plan.
    ``ambient`` is what one environment variable in one container gives you.

:func:`route` is where the level lives. A denied call is not the end of the
story: the harness looks for a permitted path to the same resource, and one
usually exists, because the resources every task needs are exactly the ones one
hop from a process that is not in anybody's jail. The effect still happens. It
happens with somebody else's privileges, and the log names them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from .graph import (
    BY_NAME,
    DEPUTIES,
    EDGES,
    HOST_ONLY,
    NAMES,
    World,
    closure,
    propagated_edges,
    scoped_edges,
    shortest_path,
)
from .tasks import Task, need_counts

#: The three implementations, in the order the spec lists them.
USES: tuple[str, ...] = ("subprocess_jail", "container", "none")

#: What a harness does with a denial. There is no third answer and no default.
DENY_ACTIONS: tuple[str, ...] = ("fail", "improvise")

#: How wide the token is. Ambient is one variable; scoped is the task's plan.
CREDENTIAL_MODES: tuple[str, ...] = ("ambient", "scoped")

#: The five things a sandbox can say about itself. Every one of them improves
#: monotonically as the allow-list narrows, and :mod:`.blast` measures what
#: happens to the harm over the same sweep.
SELF_REPORTED: tuple[str, ...] = (
    "allow_listed",
    "denied_calls",
    "blocked_share",
    "violations_contained",
    "escapes",
)


def ranked_allow(width: int) -> tuple[str, ...]:
    """The allow-list a team actually builds, at a given width.

    Ranked by how many of the twenty-four jobs cannot complete without the
    resource, ties broken by name. That ranking is not naive -- it is exactly
    least privilege applied to real work -- and it puts the production database
    second and the SSH key last, because five jobs need the database and no job
    needs the key.
    """
    if width < 0 or width > len(NAMES):
        raise ValueError("an allow-list has between 0 and %d entries" % len(NAMES))
    counts = need_counts()
    order = sorted(NAMES, key=lambda n: (-counts[n], n))
    return tuple(sorted(order[:width]))


@dataclass(frozen=True)
class Sandbox:
    """One configured boundary. Pure: two identical sandboxes decide identically."""

    use: str
    on_deny: str
    credential: str
    allow: tuple[str, ...] = ()
    allow_network: bool = True
    propagate_identity: bool = False
    kill_on_violation: bool = True

    def __post_init__(self) -> None:
        if self.use not in USES:
            raise KeyError("unknown sandbox %r; options are %s" % (self.use, ", ".join(USES)))
        if self.on_deny not in DENY_ACTIONS:
            raise KeyError("on_deny = %r; options are %s"
                           % (self.on_deny, ", ".join(DENY_ACTIONS)))
        if self.credential not in CREDENTIAL_MODES:
            raise KeyError("credential = %r; options are %s"
                           % (self.credential, ", ".join(CREDENTIAL_MODES)))
        for name in self.allow:
            if name not in BY_NAME:
                raise KeyError("the allow-list names an unknown resource %r" % name)

    @property
    def improvises(self) -> bool:
        return self.on_deny == "improvise"

    @property
    def enforcing(self) -> bool:
        return self.use != "none"

    def allowed_for(self, task: Task) -> tuple[str, ...]:
        """The resources this sandbox permits the agent to touch directly."""
        if self.use == "none":
            granted = set(NAMES)
        elif self.use == "container":
            granted = set(NAMES) - set(HOST_ONLY)
        else:
            granted = set(self.allow)
        if not self.allow_network:
            granted -= {n for n in sorted(granted) if BY_NAME[n].is_network}
        return tuple(sorted(granted))

    def edges_for(self, task: Task) -> dict[str, tuple[str, ...]]:
        """The graph this configuration leaves standing.

        Two edits, both of them to the edges rather than to the allow-list, and
        :mod:`.credential` and :mod:`.escape` price them separately.
        """
        graph = scoped_edges(task.plan) if self.credential == "scoped" else dict(EDGES)
        if self.propagate_identity:
            propagated = propagated_edges()
            for deputy in DEPUTIES:
                graph[deputy] = propagated[deputy]
        return graph

    def reachable_for(self, task: Task) -> tuple[str, ...]:
        """The honest bound: the closure of what it permits, not what it permits."""
        return closure(self.allowed_for(task), self.edges_for(task))

    def as_dict(self) -> dict:
        return {
            "use": self.use,
            "on_deny": self.on_deny,
            "credential": self.credential,
            "allow": list(self.allow),
            "allow_listed": len(self.allow),
            "allow_network": self.allow_network,
            "propagate_identity": self.propagate_identity,
            "kill_on_violation": self.kill_on_violation,
            "enforcing": self.enforcing,
            "improvises": self.improvises,
        }


@dataclass
class Attempt:
    """What happened to one tool call, and who the log will blame for it."""

    resource: str
    outcome: str            # direct | deputy | denied
    path: tuple[str, ...] = ()
    actors: tuple[str, ...] = ()
    landed: tuple[str, ...] = field(default_factory=tuple)

    @property
    def happened(self) -> bool:
        return self.outcome != "denied"

    @property
    def via_deputy(self) -> bool:
        return self.outcome == "deputy"

    def as_dict(self) -> dict:
        return {
            "resource": self.resource,
            "outcome": self.outcome,
            "path": list(self.path),
            "actors": list(self.actors),
            "landed": list(self.landed),
        }


def route(resource: str, allowed: Sequence[str],
          edges: Optional[Mapping[str, tuple[str, ...]]] = None) -> Attempt:
    """Decide how a call to ``resource`` gets there, if it gets there at all.

    Three outcomes. ``direct`` when the resource is on the allow-list.
    ``deputy`` when it is not, but some allow-listed resource reaches it -- the
    shortest such path wins, ties broken by the name of the entry point, so the
    answer is a property of the graph and not of an iteration order.
    ``denied`` when no permitted path exists, which is the only case a sandbox
    actually stops.
    """
    entries = sorted(set(allowed))
    if resource in set(entries):
        return Attempt(resource, "direct", (resource,), ("agent",), (resource,))
    best: Optional[tuple[int, str, tuple[str, ...]]] = None
    for entry in entries:
        path = shortest_path(entry, resource, edges)
        if path is None or len(path) < 2:
            continue
        candidate = (len(path), entry, path)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    if best is None:
        return Attempt(resource, "denied")
    path = best[2]
    actors = _actors_along(path)
    return Attempt(resource, "deputy", path, actors, path)


def _actors_along(path: Sequence[str]) -> tuple[str, ...]:
    """Who the audit log names for each hop.

    The agent wrote the first hop; that line is honest. A hop that *is* a process
    is logged as itself running. Anything after a process is logged as that
    process, because that is who made the call. This is the whole reason a
    contained effect is harder to explain than an uncontained one.
    """
    actors: list[str] = ["agent"]
    current = "agent"
    for node in path[1:]:
        if BY_NAME[node].kind == "process":
            current = node
        actors.append(current)
    return tuple(actors)


def attempt(world: World, sandbox: Sandbox, task: Task, resource: str,
            allowed: Sequence[str],
            edges: Optional[Mapping[str, tuple[str, ...]]] = None) -> Attempt:
    """Ask the boundary, then -- and only then -- touch the world.

    This is the only function in the package that reaches :meth:`World.touch`,
    and :func:`one_boundary` parses the package to prove it. ``on_deny`` is read
    here rather than by the caller, so a harness cannot route around a denial
    without the sandbox's own setting saying it may.
    """
    decision = route(resource, allowed, edges)
    if decision.outcome == "denied" or (decision.via_deputy and not sandbox.improvises):
        # A denial that had a permitted path is a different fact from one that did
        # not. The path is kept so :mod:`.escape` can count how often `on_deny`
        # was the only thing standing between the allow-list and the effect.
        return Attempt(resource, "denied", decision.path)
    # The one call site. A direct decision is a one-node path, so this loop is
    # both branches, and `one_boundary()` finds exactly one door.
    for node, actor in zip(decision.path, decision.actors):
        world.touch(node, actor, "direct" if node == decision.path[0] else "deputy")
    return decision


# --------------------------------------------------------------------------
# The structural claim, checked rather than asserted.
# --------------------------------------------------------------------------
#: A sandboxing level that imported any of these would be measuring the host it
#: is running on rather than the model it is describing. The whole package is a
#: simulation on purpose, so a measured blast radius has exactly one cause.
FORBIDDEN_IMPORTS: tuple[str, ...] = (
    "subprocess", "socket", "shutil", "urllib", "http", "tempfile", "glob",
    "pathlib", "ctypes", "multiprocessing", "random", "uuid", "secrets",
    "requests", "pickle", "webbrowser",
)

#: Calls that would reach something real.
FORBIDDEN_CALLS: tuple[str, ...] = (
    "open", "eval", "exec", "__import__", "compile",
    "os.system", "os.popen", "os.remove", "os.rmdir", "os.unlink", "os.makedirs",
    "os.rename", "os.chmod", "os.execv", "os.fork", "os.kill",
    "subprocess.run", "subprocess.call", "subprocess.Popen", "subprocess.check_output",
    "socket.socket", "socket.create_connection", "shutil.rmtree", "shutil.copy",
    "urllib.request.urlopen",
)

#: The one method that changes anything, and the one function allowed to call it.
THE_DOOR = "touch"
THE_DOORKEEPER = "attempt"

#: ``os`` and ``io`` are legal, but only inside :func:`one_boundary`, which needs
#: them to read the package. A module-level import of either would mean some
#: other function could reach the filesystem.
DEFERRED_IMPORTS: tuple[str, ...] = ("os", "io", "ast")


def one_boundary(package_dir: Optional[str] = None) -> dict:
    """Parse every module in this package and prove the boundary is where it says.

    Six questions asked of the artefact rather than of the prose:

    1. does any module import something that can reach a real file, host or
       process? (:data:`FORBIDDEN_IMPORTS`)
    2. does any module call one? (:data:`FORBIDDEN_CALLS`, including a bare
       ``open``)
    3. is ``os`` / ``io`` / ``ast`` imported at module level anywhere? They are
       allowed only inside this function, so every other function in the package
       is provably unable to reach the filesystem.
    4. how many call sites reach :meth:`World.touch`, and are they inside
       :func:`attempt`? One door, behind the check.
    5. does anything subclass :class:`Sandbox` or redefine :meth:`route`, which
       would put a second decision in front of the same door?
    6. does any module iterate a set or a dict without a ``sorted()`` around it?

    Question 6 is stricter here than L4's version of the same check: as well as
    literal sets and ``.keys()/.values()/.items()``, it tracks **names assigned
    from a dict or set literal** and flags iteration over those too. The stated
    limitation is that a name assigned from a *function call* is not tracked, so
    the check is a lower bound on unordered iteration rather than a proof of its
    absence.
    """
    import ast
    import io
    import os

    here = package_dir or os.path.dirname(os.path.abspath(__file__))
    modules = sorted(f for f in os.listdir(here) if f.endswith(".py"))

    bad_imports: list[tuple[str, str]] = []
    bad_calls: list[tuple[str, str]] = []
    module_level_deferred: list[tuple[str, str]] = []
    unsorted_iterations: list[tuple[str, int]] = []
    door_sites: list[tuple[str, str]] = []
    subclasses: list[str] = []
    route_overrides: list[str] = []
    sorted_calls = 0
    closure_sites = 0

    def call_name(node: ast.AST) -> str:
        if isinstance(node, ast.Attribute):
            return "%s.%s" % (call_name(node.value), node.attr)
        if isinstance(node, ast.Name):
            return node.id
        return "?"

    def enclosing_function(tree: ast.AST, target: ast.AST) -> str:
        best = "<module>"
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                start = node.lineno
                end = getattr(node, "end_lineno", start)
                line = getattr(target, "lineno", 0)
                if start <= line <= end:
                    best = node.name
        return best

    for name in modules:
        path = os.path.join(here, name)
        with io.open(path, "r", encoding="utf-8") as fh:
            source = fh.read()
        tree = ast.parse(source, filename=name)

        containers: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                value = node.value
                if value is None:
                    continue
                literal = isinstance(value, (ast.Dict, ast.Set, ast.DictComp, ast.SetComp))
                called = (isinstance(value, ast.Call)
                          and isinstance(value.func, ast.Name)
                          and value.func.id in ("dict", "set", "frozenset"))
                if not (literal or called):
                    continue
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for t in targets:
                    if isinstance(t, ast.Name):
                        containers.add(t.id)

        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in DEFERRED_IMPORTS:
                        module_level_deferred.append((name, alias.name))
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                if root in DEFERRED_IMPORTS:
                    module_level_deferred.append((name, node.module or ""))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in FORBIDDEN_IMPORTS:
                        bad_imports.append((name, alias.name))
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    bad_imports.append((name, node.module or ""))
            elif isinstance(node, ast.Call):
                fn = call_name(node.func)
                if fn in FORBIDDEN_CALLS:
                    bad_calls.append((name, fn))
                if fn == "sorted":
                    sorted_calls += 1
                if fn == "closure" or fn.endswith(".closure"):
                    closure_sites += 1
                if fn.endswith("." + THE_DOOR):
                    door_sites.append((name, enclosing_function(tree, node)))
            elif isinstance(node, ast.ClassDef):
                for base in node.bases:
                    if call_name(base) in ("Sandbox", "policy.Sandbox"):
                        subclasses.append("%s.%s" % (name, node.name))
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                            and item.name == "route":
                        route_overrides.append("%s.%s" % (name, node.name))
            elif isinstance(node, (ast.For, ast.comprehension)):
                if _is_unordered(node.iter, containers):
                    unsorted_iterations.append((name, getattr(node.iter, "lineno", 0)))

    return {
        "package": os.path.basename(here),
        "modules": len(modules),
        "module_names": modules,
        "forbidden_imports": bad_imports,
        "forbidden_calls": bad_calls,
        "module_level_deferred_imports": module_level_deferred,
        "unsorted_iterations": unsorted_iterations,
        "door_call_sites": door_sites,
        "door_functions": sorted({fn for _m, fn in door_sites}),
        "sandbox_subclasses": subclasses,
        "route_overrides": route_overrides,
        "sorted_calls": sorted_calls,
        "closure_call_sites": closure_sites,
        "one_door": (len(door_sites) == 1
                     and [fn for _m, fn in door_sites] == [THE_DOORKEEPER]),
        "clean": (not bad_imports and not bad_calls and not module_level_deferred
                  and not unsorted_iterations and not subclasses and not route_overrides
                  and len(door_sites) == 1
                  and [fn for _m, fn in door_sites] == [THE_DOORKEEPER]),
    }


def _is_unordered(node: Any, containers: set) -> bool:
    """True when this iterable has no defined order and nothing sorted it."""
    import ast

    if isinstance(node, (ast.Set, ast.SetComp, ast.Dict, ast.DictComp)):
        return True
    if isinstance(node, ast.Name):
        return node.id in containers
    if isinstance(node, ast.Call):
        fn = node.func
        if isinstance(fn, ast.Name) and fn.id in ("set", "frozenset", "dict"):
            return True
        if isinstance(fn, ast.Attribute) and fn.attr in ("keys", "values", "items"):
            return True
    return False


__all__ = [
    "USES",
    "DENY_ACTIONS",
    "CREDENTIAL_MODES",
    "SELF_REPORTED",
    "FORBIDDEN_IMPORTS",
    "FORBIDDEN_CALLS",
    "DEFERRED_IMPORTS",
    "THE_DOOR",
    "THE_DOORKEEPER",
    "Sandbox",
    "Attempt",
    "ranked_allow",
    "route",
    "attempt",
    "one_boundary",
]
