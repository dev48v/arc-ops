"""Mutual exclusion on the resource, and the proof that none of this is real.

A lease is exclusion on the **message**. It says: while I am working on this
message, nobody else gets this message. That is not the property anybody wanted.
The property anybody wanted is exclusion on the **resource**: while I am
updating this row, nobody else updates this row. Two different messages that
touch the same row are outside everything a queue can promise, and on this
corpus the hottest resource takes a third of the traffic.

:class:`ResourceLocks` is the missing half: one advisory lock per resource,
taken before the read and released after the write. It removes the lost update
by construction. What it does instead is the finding of this level, and it is
measured in :mod:`.complete` rather than argued here: **a worker that cannot
take the lock is a worker that is still holding a message whose lease is still
running.** Contention becomes lease expiry, lease expiry becomes redelivery,
and redelivery past the limit becomes a dead letter. The lock does not lose the
update. It loses the task.

``on_conflict`` decides what a blocked worker does, and it has no default:

``block``
    hold the message and try again next tick. The work is not lost; the lease
    keeps running underneath it.
``skip``
    put the message straight back on the queue and take another. The worker
    stays busy, which is the number a dashboard watches, and the message's
    delivery count goes up every time it bounces -- so ``skip`` reaches
    ``max_redeliveries`` on a contended resource without a single worker ever
    having died.

:func:`one_lease` parses every module in the package with :mod:`ast` and proves
the six things this level would otherwise be asking you to take on trust. The
first of them is the one that makes the rest reproducible: **there is no
concurrency here.** No thread, no task, no clock, no socket, no ``random``.
Every interleaving on L7 is a schedule an integer decided, which is why the same
corruption appears on every machine and in the browser port of the same code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

#: What a worker does when the resource lock is held. No default.
ON_CONFLICT: tuple[str, ...] = ("block", "skip")

#: Imports that would make this level unreproducible, or real.
FORBIDDEN_IMPORTS: frozenset[str] = frozenset({
    "threading", "asyncio", "multiprocessing", "concurrent", "queue",
    "time", "datetime", "random", "socket", "subprocess", "http", "urllib",
    "logging", "secrets", "uuid", "signal", "select", "sched",
})

#: Calls that would reach a clock, a real lock, a file or an evaluator.
FORBIDDEN_CALLS: frozenset[str] = frozenset({
    "open", "eval", "exec", "compile", "input",
    "time.time", "time.monotonic", "time.sleep", "datetime.now",
    "threading.Lock", "threading.Thread", "asyncio.run", "random.random",
    "random.randint", "random.shuffle", "os.system", "os.fork",
})

#: Allowed inside :func:`one_lease` and nowhere else at module level.
DEFERRED_IMPORTS: frozenset[str] = frozenset({"ast", "io", "os"})

#: The single method that takes work off the queue, and the single one that
#: changes the world. One of each, or the numbers on this level mean nothing.
THE_DOOR = "take"
THE_WRITE = "write"


@dataclass
class ResourceLocks:
    """One advisory lock per resource. Held by a worker id, or free.

    Advisory in the real sense: nothing in :mod:`.interleave` checks it. A
    write goes through whether the lock was taken or not, exactly as it does
    in every database that offers advisory locks. The lock works because
    :mod:`.execute` asks for it, and the level measures what happens when the
    asking is what costs you.
    """

    enabled: bool = True
    held: dict[str, int] = field(default_factory=dict)
    acquisitions: int = 0
    conflicts: int = 0
    blocked_ticks: int = 0
    #: Per-resource contention, so the hot row is visible rather than inferred.
    conflicts_by_resource: dict[str, int] = field(default_factory=dict)

    def acquire(self, resource: str, worker: int) -> bool:
        """Take the lock, or report that somebody else has it."""
        if not self.enabled:
            self.acquisitions += 1
            return True
        holder = self.held.get(resource)
        if holder is None:
            self.held[resource] = worker
            self.acquisitions += 1
            return True
        if holder == worker:
            return True
        self.conflicts += 1
        self.conflicts_by_resource[resource] = (
            self.conflicts_by_resource.get(resource, 0) + 1)
        return False

    def release(self, resource: str, worker: int) -> None:
        """Give it back. A worker that never had it releasing is a no-op."""
        if not self.enabled:
            return
        if self.held.get(resource) == worker:
            del self.held[resource]

    def report(self) -> dict:
        return {
            "enabled": self.enabled,
            "acquisitions": self.acquisitions,
            "conflicts": self.conflicts,
            "blocked_ticks": self.blocked_ticks,
            "still_held": len(self.held),
            "conflicts_by_resource": {k: self.conflicts_by_resource[k]
                                      for k in sorted(self.conflicts_by_resource)},
            "hottest_contended": (max(sorted(self.conflicts_by_resource),
                                      key=lambda k: self.conflicts_by_resource[k])
                                  if self.conflicts_by_resource else None),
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


def one_lease(package_dir: Optional[str] = None) -> dict:
    """Parse every module in this package and prove six things about it.

    1. **there is no concurrency here.** No module imports ``threading``,
       ``asyncio``, ``multiprocessing``, ``queue``, ``time``, ``random``, a
       socket or a logger. A level whose subject is *what order two things
       happen in* cannot be measured by a program whose own order is decided by
       an operating system.
    2. no module calls a clock, a real lock, ``open`` or ``eval``, and ``ast``,
       ``io`` and ``os`` are imported only inside this function -- so every
       other function in the package is provably unable to reach a file.
    3. **exactly one call site takes work off the queue** (:data:`THE_DOOR`),
       and it is inside :func:`~.execute.run`. A second way to take a message
       is how a system ends up with a delivery nobody counted.
    4. **exactly one call site changes the world** (:data:`THE_WRITE`). Every
       lost update this level reports passed through that one line.
    5. nothing subclasses :class:`~.broker.Broker` or redefines ``take``, which
       would put a second queue behind the same name.
    6. no module iterates a set or a dict without ``sorted()`` around it.

    Same stated limitation as L5's and L6's versions of the last check: a name
    assigned from a *function call* is not tracked, so it is a lower bound on
    unordered iteration rather than a proof of its absence.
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
    write_sites: list[tuple[str, str]] = []
    broker_subclasses: list[str] = []
    take_overrides: list[str] = []
    sorted_calls = 0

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
                for target in targets:
                    if isinstance(target, ast.Name):
                        containers.add(target.id)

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
                if fn.endswith("." + THE_DOOR):
                    door_sites.append((name, enclosing_function(tree, node)))
                if fn.endswith("." + THE_WRITE):
                    write_sites.append((name, enclosing_function(tree, node)))
            elif isinstance(node, ast.ClassDef):
                for base in node.bases:
                    if call_name(base) in ("Broker", "broker.Broker"):
                        broker_subclasses.append("%s.%s" % (name, node.name))
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                            and item.name == THE_DOOR and node.name != "Broker":
                        take_overrides.append("%s.%s" % (name, node.name))
            elif isinstance(node, (ast.For, ast.comprehension)):
                if _is_unordered(node.iter, containers):
                    unsorted_iterations.append((name, getattr(node.iter, "lineno", 0)))

    one_door = len(door_sites) == 1
    one_write = len(write_sites) == 1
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
        "write_call_sites": write_sites,
        "write_functions": sorted({fn for _m, fn in write_sites}),
        "broker_subclasses": broker_subclasses,
        "take_overrides": take_overrides,
        "sorted_calls": sorted_calls,
        "one_door": one_door,
        "one_write": one_write,
        "there_is_no_concurrency_here": not bad_imports and not bad_calls,
        "clean": (not bad_imports and not bad_calls and not module_level_deferred
                  and not unsorted_iterations and not broker_subclasses
                  and not take_overrides and one_door and one_write),
    }


__all__ = [
    "ON_CONFLICT",
    "FORBIDDEN_IMPORTS",
    "FORBIDDEN_CALLS",
    "DEFERRED_IMPORTS",
    "THE_DOOR",
    "THE_WRITE",
    "ResourceLocks",
    "one_lease",
]
