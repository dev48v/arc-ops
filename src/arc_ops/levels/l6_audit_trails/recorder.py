"""The three recorders, the two settings nobody writes down, and the one pen.

Three implementations, all selectable from ``config.yaml``:

* ``event_log`` -- one record per step, carrying the configured schema. The real
  one.
* ``summary_log`` -- THE control named in the spec. One record per **run**,
  carrying outcomes and no inputs. Worth looking at closely: because every field
  it declares is always populated, its field-fill rate is **1.0000**, which is
  the best score on the whole level, on the log that answers nothing.
* ``none`` -- no records at all. The floor.

Two settings have no default anywhere in the stack, and both of them are
decisions a logging pipeline silently makes for you today.

``on_overflow``
    Every log line has a size cap. Nothing writes down what happens at the cap.
    ``truncate_largest`` keeps the field and throws away its contents;
    ``drop_last`` throws away the most recently added field; ``drop_record``
    throws away the whole line. The three of them report completely different
    numbers about themselves for the same schema, and one of them is the only
    setting on this level under which the log's own coverage metric can fall.

``redact``
    Sensitive fields are ``none`` (kept raw), ``hash`` (replaced by a 16-byte
    digest) or ``drop`` (removed). ``hash`` and ``drop`` destroy exactly the
    same information -- the field becomes unusable either way -- and they report
    opposite completeness, because a hashed field is still a populated field.
    That is measured in :mod:`.complete` rather than argued here.

:meth:`~.journal.Journal.write` is the only method that appends to a log and
:func:`emit` is the only function that calls it. :func:`one_record` parses every
module with :mod:`ast` and proves both, along with the claim that matters most
on this level: **:mod:`.replay` cannot see the corpus.** A reconstruction
measured by code that can read the answer is not a measurement.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Mapping, Optional, Sequence

from .fields import (
    ACTION_FIELD,
    BY_NAME,
    CANDIDATE_FIELD,
    FIELD_LADDER,
    FIELD_NAMES,
    SENSITIVE,
    schema,
)
from .journal import Journal
from .runs import Step, all_steps

#: The three implementations, in the order the spec lists them.
USES: tuple[str, ...] = ("event_log", "summary_log", "none")

#: What the pipeline does when a record does not fit. No default.
ON_OVERFLOW: tuple[str, ...] = ("truncate_largest", "drop_last", "drop_record")

#: What it does with a sensitive field. No default.
REDACTIONS: tuple[str, ...] = ("none", "hash", "drop")

#: What a truncated field costs: the stub that is left behind.
TRUNCATED_BYTES = 24

#: What a hashed field costs. Sixteen hex characters, same as the chain link.
HASHED_BYTES = 16

#: The four fields the control keeps. Outcomes, and nothing that was an input.
SUMMARY_FIELDS: tuple[str, ...] = ("actor", "outcome", "run_id", "ts")

#: The reference configuration every headline on this level is quoted at.
REFERENCE_WIDTH = len(FIELD_LADDER)
REFERENCE_MAX_BYTES = 512

#: What a field slot can end up as. ``full`` is the only usable one.
STATES: tuple[str, ...] = ("full", "empty", "hashed", "truncated",
                           "dropped_by_redaction", "dropped_by_cap", "absent")


def _is_empty(value: Any) -> bool:
    """Empty means the work did not produce one, not that the schema omitted it."""
    return value is None or value == "" or value == ()


def field_values(step: Step) -> dict[str, Any]:
    """Every field this step could contribute, whether the schema wants it or not."""
    return {
        "ts": step.ts,
        "run_id": step.run_id,
        "step": step.index,
        "actor": step.actor,
        "action": step.chosen,
        "outcome": step.outcome,
        "target": step.target,
        "policy_version": step.policy_version,
        "model_version": step.model_version,
        "prev_choice": step.prev_choice,
        "candidates": step.candidates,
        "goal": step.goal,
        "tool_name": step.tool_name,
        "tool_result": step.tool_result,
        "retrieved_docs": step.retrieved_docs,
    }


@dataclass(frozen=True)
class Record:
    """What :mod:`.replay` gets, and the whole of what it gets.

    ``present`` is what an auditor sees a value for -- including a hash and
    including a truncation stub, because both of those are populated fields on
    anybody's dashboard. ``usable`` is the subset a reconstruction can actually
    read. The gap between the two is where this level lives.
    """

    stamp: int
    declared: tuple[str, ...]
    present: tuple[str, ...]
    usable: tuple[str, ...]
    readable: tuple[tuple[str, Any], ...]
    size: int
    over_cap: bool = False
    truncated: tuple[str, ...] = ()
    redacted: tuple[str, ...] = ()
    cut_by_the_cap: tuple[str, ...] = ()

    @property
    def values(self) -> dict[str, Any]:
        return {name: value for name, value in self.readable}

    @property
    def populated(self) -> int:
        return len(self.present)

    def as_dict(self) -> dict:
        return {
            "stamp": self.stamp,
            "declared": len(self.declared),
            "present": list(self.present),
            "usable": list(self.usable),
            "size": self.size,
            "over_cap": self.over_cap,
            "truncated": list(self.truncated),
            "redacted": list(self.redacted),
            "cut_by_the_cap": list(self.cut_by_the_cap),
        }


@dataclass(frozen=True)
class Recorder:
    """One configured audit trail. Pure: two identical recorders record alike."""

    use: str
    on_overflow: str
    redact: str
    fields: tuple[str, ...] = ()
    max_bytes: int = REFERENCE_MAX_BYTES

    def __post_init__(self) -> None:
        if self.use not in USES:
            raise KeyError("unknown recorder %r; options are %s"
                           % (self.use, ", ".join(USES)))
        if self.on_overflow not in ON_OVERFLOW:
            raise KeyError("on_overflow = %r; options are %s"
                           % (self.on_overflow, ", ".join(ON_OVERFLOW)))
        if self.redact not in REDACTIONS:
            raise KeyError("redact = %r; options are %s"
                           % (self.redact, ", ".join(REDACTIONS)))
        for name in self.fields:
            if name not in BY_NAME:
                raise KeyError("the schema names an unknown field %r" % name)
        if self.max_bytes < 1:
            raise ValueError("a record cap of zero writes nothing and measures nothing")

    @property
    def recording(self) -> bool:
        return self.use != "none"

    @property
    def declared(self) -> tuple[str, ...]:
        """The schema this recorder claims, in ladder order."""
        if self.use == "summary_log":
            return SUMMARY_FIELDS
        if self.use == "none":
            return ()
        return tuple(n for n in FIELD_LADDER if n in set(self.fields))

    def shape(self, step: Step) -> tuple[dict[str, str], dict[str, Any], int, bool]:
        """Decide the fate of every declared field for one step.

        Returns ``(state_by_field, readable_values, size, dropped)``. All four
        outcomes are ordinary logging-pipeline behaviour; none of them is a bug.
        """
        declared = self.declared
        values = field_values(step)
        states: dict[str, str] = {}
        sizes: dict[str, int] = {}
        for name in declared:
            if _is_empty(values.get(name)):
                states[name] = "empty"
                sizes[name] = 0
            elif name in set(SENSITIVE) and self.redact == "hash":
                states[name] = "hashed"
                sizes[name] = HASHED_BYTES
            elif name in set(SENSITIVE) and self.redact == "drop":
                states[name] = "dropped_by_redaction"
                sizes[name] = 0
            else:
                states[name] = "full"
                sizes[name] = BY_NAME[name].bytes

        size = sum(sizes[n] for n in declared)
        dropped = False
        if size > self.max_bytes:
            if self.on_overflow == "drop_record":
                dropped = True
            elif self.on_overflow == "truncate_largest":
                while size > self.max_bytes:
                    victim = _largest_full(declared, states, sizes)
                    if victim is None:
                        break
                    states[victim] = "truncated"
                    size -= sizes[victim] - TRUNCATED_BYTES
                    sizes[victim] = TRUNCATED_BYTES
            else:
                for name in reversed(declared):
                    if size <= self.max_bytes:
                        break
                    if states[name] in ("full", "hashed"):
                        size -= sizes[name]
                        sizes[name] = 0
                        states[name] = "dropped_by_cap"

        # A field the schema declares and the work left blank is USABLE: the
        # record honestly says there was no tool call, and "there was no tool
        # call" is exactly what a reconstruction needs to score that term at
        # zero. It is not POPULATED, so the fill rate marks it down -- which is
        # the metric penalising a record for being honest about a blank while
        # rewarding one that hashed a value into the same slot.
        readable = {name: values[name] for name in declared
                    if states[name] in ("full", "empty")}
        return states, readable, size, dropped


def _largest_full(declared: Sequence[str], states: Mapping[str, str],
                  sizes: Mapping[str, int]) -> Optional[str]:
    """The biggest field still worth truncating. Ties by name, so it is stable."""
    best: Optional[tuple[int, str]] = None
    for name in declared:
        if states[name] != "full" or sizes[name] <= TRUNCATED_BYTES:
            continue
        candidate = (-sizes[name], name)
        if best is None or candidate < best:
            best = candidate
    return None if best is None else best[1]


def emit(journal: Journal, recorder: Recorder, step: Step,
         stamp: int) -> Optional[Record]:
    """Consider one step and write at most one record. THE only call site.

    The stamp is incremented by the caller for every step considered, written or
    not, which is the only reason an omission is visible at all.
    """
    journal.considered = max(journal.considered, stamp + 1)
    if not recorder.recording:
        return None
    states, readable, size, dropped = recorder.shape(step)
    if dropped:
        return None
    declared = recorder.declared
    present = tuple(n for n in declared
                    if states[n] in ("full", "hashed", "truncated"))
    usable = tuple(n for n in declared if states[n] in ("full", "empty"))
    journal.write(stamp, {n: readable.get(n, "") for n in present}, size)
    return Record(
        stamp=stamp,
        declared=declared,
        present=present,
        usable=usable,
        readable=tuple((n, readable[n]) for n in usable),
        size=size,
        over_cap=size > recorder.max_bytes,
        truncated=tuple(n for n in declared if states[n] == "truncated"),
        redacted=tuple(n for n in declared
                       if states[n] in ("hashed", "dropped_by_redaction")),
        cut_by_the_cap=tuple(n for n in declared if states[n] == "dropped_by_cap"),
    )


@lru_cache(maxsize=None)
def record_corpus(recorder: Recorder, seed: Optional[int] = None) -> dict:
    """Run the whole corpus past one recorder and keep both halves.

    ``pairs`` is ``(step, record_or_None)``. The pairing lives here on purpose:
    :mod:`.replay` is handed records and never steps, and :func:`one_record`
    proves it cannot reach for one.

    Cached on the recorder, which is frozen and hashable. Nothing here reads a
    clock or a file, so the same configuration is the same log forever -- which
    is the property an audit trail is supposed to have and rarely does.
    """
    steps = all_steps() if seed is None else all_steps(seed)
    journal = Journal()
    pairs: list[tuple[Step, Optional[Record]]] = []
    if recorder.use == "summary_log":
        # One record per run, at its last step: outcomes, and nothing that was
        # an input. Every field it declares is always populated.
        last_of_run: dict[str, int] = {}
        for index, step in enumerate(steps):
            last_of_run[step.run_id] = index
        keep = {last_of_run[key] for key in sorted(last_of_run)}
        for index, step in enumerate(steps):
            if index in keep:
                pairs.append((step, emit(journal, recorder, step, index)))
            else:
                journal.considered = max(journal.considered, index + 1)
                pairs.append((step, None))
    else:
        for index, step in enumerate(steps):
            pairs.append((step, emit(journal, recorder, step, index)))
    written = [r for _s, r in pairs if r is not None]
    declared = recorder.declared
    slots = len(declared) * len(written)
    populated = sum(r.populated for r in written)
    return {
        "recorder": recorder,
        "journal": journal,
        "pairs": pairs,
        "steps": len(steps),
        "fields_declared": len(declared),
        "records_written": len(written),
        "record_coverage": len(written) / float(len(steps)),
        "field_fill_rate": (populated / float(slots)) if slots else 0.0,
        "bytes_written": journal.bytes_written,
        "chain_verified": journal.verify_chain()["ok"],
        "omissions": len(steps) - len(written) if recorder.recording else 0,
        "records_over_cap": sum(1 for r in written if r.over_cap),
        "truncated_records": sum(1 for r in written if r.truncated),
        "redacted_records": sum(1 for r in written if r.redacted),
        "records_cut_by_the_cap": sum(1 for r in written if r.cut_by_the_cap),
        "records_missing_a_usable_field":
            sum(1 for r in written if len(r.usable) < len(r.present)),
    }


def field_fill(seed: Optional[int] = None) -> dict[str, int]:
    """How often each field is non-empty across the corpus.

    A property of the work rather than of the schema: nine fields are always
    there, and the six that are not are the six that carry a reason.
    """
    steps = all_steps() if seed is None else all_steps(seed)
    counts = {name: 0 for name in FIELD_NAMES}
    for step in steps:
        values = field_values(step)
        for name in FIELD_NAMES:
            if not _is_empty(values[name]):
                counts[name] += 1
    return counts


def reference_recorder(**overrides: Any) -> Recorder:
    """The configuration every headline is quoted at, so nothing drifts."""
    settings = {
        "use": "event_log",
        "on_overflow": "truncate_largest",
        "redact": "hash",
        "fields": schema(REFERENCE_WIDTH),
        "max_bytes": REFERENCE_MAX_BYTES,
    }
    settings.update(overrides)
    return Recorder(**settings)


# --------------------------------------------------------------------------
# The structural claim, checked rather than asserted.
# --------------------------------------------------------------------------
#: An audit-trail level that imported any of these would be recording the host
#: it is running on rather than the model it is describing. ``time`` and
#: ``datetime`` are on the list for the level's own reason: every timestamp here
#: is a declared integer tick, because a clock you cannot reproduce is a field
#: an audit trail cannot be replayed from.
FORBIDDEN_IMPORTS: tuple[str, ...] = (
    "time", "datetime", "calendar", "logging", "json", "csv", "sqlite3",
    "subprocess", "socket", "shutil", "urllib", "http", "tempfile", "glob",
    "pathlib", "ctypes", "multiprocessing", "threading", "random", "uuid",
    "secrets", "requests", "pickle", "webbrowser",
)

#: Calls that would reach something real.
FORBIDDEN_CALLS: tuple[str, ...] = (
    "open", "eval", "exec", "__import__", "compile",
    "time.time", "time.monotonic", "datetime.now", "datetime.utcnow",
    "os.system", "os.popen", "os.remove", "os.unlink", "os.makedirs",
    "os.rename", "os.chmod", "os.getenv", "os.environ.get",
    "subprocess.run", "subprocess.Popen", "socket.socket",
    "urllib.request.urlopen", "logging.getLogger",
)

#: The one method that appends to a log, and the one function allowed to call it.
THE_PEN = "write"
THE_SCRIBE = "emit"

#: ``os`` / ``io`` / ``ast`` are legal, but only inside :func:`one_record`.
DEFERRED_IMPORTS: tuple[str, ...] = ("os", "io", "ast")

#: The reconstructor must not be able to see the thing it is reconstructing.
BLIND_MODULE = "replay.py"
BLIND_NAMES: tuple[str, ...] = ("runs", "Step", "RUNS", "all_steps", "steps_of",
                                "incidents", "field_values", "record_corpus")

#: And its whole import list is the field table and the scoring function. Two
#: modules. Anything else and it could reach the answer by another road.
BLIND_ALLOWED_IMPORTS: tuple[str, ...] = ("__future__", "typing", "fields", "decide")


def one_record(package_dir: Optional[str] = None) -> dict:
    """Parse every module in this package and prove seven things about it.

    1. does any module import a clock, a logger, a serialiser or a socket?
       (:data:`FORBIDDEN_IMPORTS`)
    2. does any module call one, or a bare ``open``? (:data:`FORBIDDEN_CALLS`)
    3. is ``os`` / ``io`` / ``ast`` imported at module level anywhere? They are
       allowed only inside this function, so every other function in the package
       is provably unable to reach the filesystem.
    4. how many call sites append to a journal, and are they inside
       :func:`emit`? One pen, and the emitter holds it.
    5. does anything subclass :class:`~.journal.Journal` or redefine
       ``reconstruct``, which would put a second writer or a second
       reconstructor behind the same name?
    6. **can :mod:`.replay` see the corpus?** Its entire import list must be
       :mod:`.fields` and :mod:`.decide` -- the field table and the scoring
       function, nothing else -- and it must not mention
       :class:`~.runs.Step`, ``all_steps`` or the pairing helpers by name. This
       is the load-bearing one: a reconstruction rate measured by code holding
       the answer is not a measurement.
    7. does any module iterate a set or a dict without ``sorted()`` around it?

    Same stated limitation as L5's version of question 7: a name assigned from a
    *function call* is not tracked, so it is a lower bound on unordered
    iteration rather than a proof of its absence.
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
    pen_sites: list[tuple[str, str]] = []
    journal_subclasses: list[str] = []
    reconstruct_overrides: list[str] = []
    blind_violations: list[tuple[str, str]] = []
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
                if name == BLIND_MODULE and root not in BLIND_ALLOWED_IMPORTS:
                    blind_violations.append((name, "imports %s" % root))
            elif isinstance(node, ast.Call):
                fn = call_name(node.func)
                if fn in FORBIDDEN_CALLS:
                    bad_calls.append((name, fn))
                if fn == "sorted":
                    sorted_calls += 1
                if fn.endswith("." + THE_PEN):
                    pen_sites.append((name, enclosing_function(tree, node)))
            elif isinstance(node, ast.ClassDef):
                for base in node.bases:
                    if call_name(base) in ("Journal", "journal.Journal"):
                        journal_subclasses.append("%s.%s" % (name, node.name))
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                            and item.name == "reconstruct":
                        reconstruct_overrides.append("%s.%s" % (name, node.name))
            elif isinstance(node, (ast.For, ast.comprehension)):
                if _is_unordered(node.iter, containers):
                    unsorted_iterations.append((name, getattr(node.iter, "lineno", 0)))

        if name == BLIND_MODULE:
            for node in ast.walk(tree):
                if isinstance(node, ast.Name) and node.id in BLIND_NAMES:
                    blind_violations.append((name, node.id))
                elif isinstance(node, ast.Attribute) and node.attr in BLIND_NAMES:
                    blind_violations.append((name, node.attr))

    one_pen = len(pen_sites) == 1 and [fn for _m, fn in pen_sites] == [THE_SCRIBE]
    return {
        "package": os.path.basename(here),
        "modules": len(modules),
        "module_names": modules,
        "forbidden_imports": bad_imports,
        "forbidden_calls": bad_calls,
        "module_level_deferred_imports": module_level_deferred,
        "unsorted_iterations": unsorted_iterations,
        "pen_call_sites": pen_sites,
        "pen_functions": sorted({fn for _m, fn in pen_sites}),
        "journal_subclasses": journal_subclasses,
        "reconstruct_overrides": reconstruct_overrides,
        "blind_violations": blind_violations,
        "sorted_calls": sorted_calls,
        "one_pen": one_pen,
        "the_reconstructor_is_blind": not blind_violations,
        "clean": (not bad_imports and not bad_calls and not module_level_deferred
                  and not unsorted_iterations and not journal_subclasses
                  and not reconstruct_overrides and not blind_violations
                  and one_pen),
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
    "ON_OVERFLOW",
    "REDACTIONS",
    "STATES",
    "TRUNCATED_BYTES",
    "HASHED_BYTES",
    "SUMMARY_FIELDS",
    "REFERENCE_WIDTH",
    "REFERENCE_MAX_BYTES",
    "FORBIDDEN_IMPORTS",
    "FORBIDDEN_CALLS",
    "DEFERRED_IMPORTS",
    "BLIND_MODULE",
    "BLIND_NAMES",
    "BLIND_ALLOWED_IMPORTS",
    "THE_PEN",
    "THE_SCRIBE",
    "Record",
    "Recorder",
    "field_values",
    "emit",
    "record_corpus",
    "field_fill",
    "reference_recorder",
    "one_record",
    "ACTION_FIELD",
    "CANDIDATE_FIELD",
]
