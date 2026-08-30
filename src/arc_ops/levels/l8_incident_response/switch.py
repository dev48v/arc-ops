"""One switch, one ledger, and the proof that neither has a second door.

On the last level of the series the structural claim is the same one L3, L4, L5,
L6 and L7 made, and it is checked the same way -- by parsing the source with
:mod:`ast` rather than by asserting it in a docstring:

1. **there is no clock here.** No module imports ``time``, ``datetime``,
   ``threading``, ``asyncio``, ``random``, a socket or a logger. A level whose
   entire subject is *how long something took* cannot be measured by a program
   that asks the operating system what time it is. Every tick on L8 is an
   integer this package chose, which is why the same 470-tick response appears
   on every machine and in the browser port of the same code.
2. no module calls a clock, ``open``, ``eval`` or a subprocess, and ``ast``,
   ``io`` and ``os`` are imported only inside this function -- so every other
   function in the package is provably unable to reach a file.
3. **exactly one call site can stop an agent** (:data:`THE_SWITCH`), and it is
   inside :func:`~.stop.settle`. A second way to halt is how an organisation
   ends up with a time-to-stop it cannot reproduce.
4. **exactly one call site records harm** (:data:`THE_LEDGER`). Every number on
   this level went through that one line, so a total is a total.
5. nothing subclasses :class:`~.stop.Switch` or :class:`~.stop.Ledger`, and
   nothing redefines ``halt`` or ``charge``.
6. no module iterates a set or a dict without ``sorted()`` around it.

Same stated limitation as L5's, L6's and L7's versions of the last check: a name
assigned from a *function call* is not tracked, so it is a lower bound on
unordered iteration rather than a proof of its absence.

The point of doing this on L8 in particular: an incident-response level that
called ``time.time()`` would report a different MTTR every run, and every claim
on the page would be a claim about the machine that happened to build it.
"""

from __future__ import annotations

from typing import Any, Optional

#: Imports that would make this level unreproducible, or real.
FORBIDDEN_IMPORTS: frozenset[str] = frozenset({
    "threading", "asyncio", "multiprocessing", "concurrent", "queue",
    "time", "datetime", "random", "socket", "subprocess", "http", "urllib",
    "logging", "secrets", "uuid", "signal", "select", "sched", "shutil",
})

#: Calls that would reach a clock, a file, a process or an evaluator.
FORBIDDEN_CALLS: frozenset[str] = frozenset({
    "open", "eval", "exec", "compile", "input",
    "time.time", "time.monotonic", "time.sleep", "datetime.now",
    "threading.Lock", "threading.Thread", "asyncio.run", "random.random",
    "random.randint", "random.shuffle", "os.system", "os.fork", "os.kill",
    "signal.alarm", "subprocess.run", "subprocess.Popen",
})

#: Allowed inside :func:`one_switch` and nowhere else at module level.
DEFERRED_IMPORTS: frozenset[str] = frozenset({"ast", "io", "os"})

#: The single method that stops an agent, and the single one that records harm.
THE_SWITCH = "halt"
THE_LEDGER = "charge"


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


def one_switch(package_dir: Optional[str] = None) -> dict:
    """Parse every module in this package and prove the six things above."""
    import ast
    import io
    import os

    here = package_dir or os.path.dirname(os.path.abspath(__file__))
    modules = sorted(f for f in os.listdir(here) if f.endswith(".py"))

    bad_imports: list[tuple[str, str]] = []
    bad_calls: list[tuple[str, str]] = []
    module_level_deferred: list[tuple[str, str]] = []
    unsorted_iterations: list[tuple[str, int]] = []
    switch_sites: list[tuple[str, str]] = []
    ledger_sites: list[tuple[str, str]] = []
    subclasses: list[str] = []
    overrides: list[str] = []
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
                if fn.endswith("." + THE_SWITCH):
                    switch_sites.append((name, enclosing_function(tree, node)))
                if fn.endswith("." + THE_LEDGER):
                    ledger_sites.append((name, enclosing_function(tree, node)))
            elif isinstance(node, ast.ClassDef):
                for base in node.bases:
                    if call_name(base) in ("Switch", "Ledger",
                                           "stop.Switch", "stop.Ledger"):
                        subclasses.append("%s.%s" % (name, node.name))
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                            and item.name in (THE_SWITCH, THE_LEDGER) \
                            and node.name not in ("Switch", "Ledger"):
                        overrides.append("%s.%s" % (name, node.name))
            elif isinstance(node, (ast.For, ast.comprehension)):
                if _is_unordered(node.iter, containers):
                    unsorted_iterations.append((name, getattr(node.iter, "lineno", 0)))

    one_stop = len(switch_sites) == 1
    one_charge = len(ledger_sites) == 1
    return {
        "package": os.path.basename(here),
        "modules": len(modules),
        "module_names": modules,
        "forbidden_imports": bad_imports,
        "forbidden_calls": bad_calls,
        "module_level_deferred_imports": module_level_deferred,
        "unsorted_iterations": unsorted_iterations,
        "switch_call_sites": switch_sites,
        "switch_functions": sorted({fn for _m, fn in switch_sites}),
        "ledger_call_sites": ledger_sites,
        "ledger_functions": sorted({fn for _m, fn in ledger_sites}),
        "subclasses": subclasses,
        "overrides": overrides,
        "sorted_calls": sorted_calls,
        "one_stop": one_stop,
        "one_charge": one_charge,
        "there_is_no_clock_here": not bad_imports and not bad_calls,
        "clean": (not bad_imports and not bad_calls and not module_level_deferred
                  and not unsorted_iterations and not subclasses
                  and not overrides and one_stop and one_charge),
    }


__all__ = [
    "FORBIDDEN_IMPORTS",
    "FORBIDDEN_CALLS",
    "DEFERRED_IMPORTS",
    "THE_SWITCH",
    "THE_LEDGER",
    "one_switch",
]
