"""Every non-deterministic input this level has, in one object, with a layer on each.

The level turns on a division that most replay tooling never makes:

* **the harness** -- your code. A clock, a seed, three iteration orders and a
  request id. All six are yours, all six are fixable, and five of the six fixes
  are one line.
* **the transport** -- retries, timeouts and completion order. Partly yours: an
  idempotency key and a declared merge order close both, which is L0 arriving
  through L4's door.
* **the model** -- sampling, and the argmax over two scores that are three units
  apart. Not yours at any temperature.

A source is a *name*, a *layer*, whether it is fixable, and the fix. Nothing here
calls :func:`time.time`, :func:`random.random` or :func:`uuid.uuid4`: the whole
level is simulated so that a divergence can be attributed, and
:func:`one_clock` proves that by parsing the package rather than by saying so.

The mechanism is the only trick in the file. Every draw is derived from
``(seed, source, index, salt)`` where ``salt`` is the run's ``nonce`` **if the
source is live** and ``0`` if it is frozen. So:

* two runs with different nonces differ only through live sources, and
* ``nonce = 0`` is the recorded run whatever the live set is,

which makes "how much of this divergence does layer X explain" a subtraction
rather than an argument.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Iterable, Sequence

from ..l0_idempotency.keys import fnv1a64
from ..l1_retry_budgets.rng import Lcg

#: The three layers, outermost first. Order matters: the tables print in it and
#: :mod:`.layers` attributes in it.
LAYERS: tuple[str, ...] = ("harness", "transport", "model")


@dataclass(frozen=True)
class Source:
    """One named way two runs of the same input can disagree."""

    name: str
    layer: str
    what: str
    fixable: bool
    fix: str
    #: True when this source cannot change a decision by itself. It can still
    #: destroy a payload-keyed replay, which is the point of :mod:`.cassette`.
    decision_safe: bool = False

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "layer": self.layer,
            "what": self.what,
            "fixable": self.fixable,
            "fix": self.fix,
            "decision_safe": self.decision_safe,
        }


#: Ten sources. Six of them are things this repo wrote itself.
SOURCES: tuple[Source, ...] = (
    Source("wall_clock", "harness",
           "time.time() interpolated into the prompt",
           True, "inject a Clock and freeze it at replay"),
    Source("unseeded_rng", "harness",
           "random.random() for a tie-break the model did not make",
           True, "seed from the run id and RECORD the seed"),
    Source("dict_order", "harness",
           "the tool registry iterated in insertion order",
           True, "sorted()"),
    Source("set_order", "harness",
           "retrieved document ids iterated out of a set",
           True, "sorted()"),
    Source("tie_break_order", "harness",
           "two equally scored documents, first one wins",
           True, "sorted() with an explicit secondary key"),
    Source("request_id", "harness",
           "a fresh uuid4 in every outgoing tool call",
           True, "derive it from the intent -- which is exactly L0's key",
           decision_safe=True),
    Source("retry_duplicate", "transport",
           "a timeout, a re-send, and a response that carries the second attempt",
           True, "an idempotency key on the tool call -- L0 again"),
    Source("arrival_order", "transport",
           "two concurrent tool results merged in completion order",
           True, "merge by a declared order rather than by whoever answered first"),
    Source("sampling", "model",
           "temperature above zero",
           False, "set temperature to 0, which is not determinism"),
    Source("numeric_tie", "model",
           "argmax over two scores a few units apart",
           False, "nothing you own -- see panel 2"),
)

SOURCE_NAMES: tuple[str, ...] = tuple(s.name for s in SOURCES)
BY_NAME: dict[str, Source] = {s.name: s for s in SOURCES}
BY_LAYER: dict[str, tuple[str, ...]] = {
    layer: tuple(s.name for s in SOURCES if s.layer == layer) for layer in LAYERS
}

#: The ones you can close. Eight of ten, and :mod:`.layers` measures what that
#: is worth rather than assuming it is most of the problem.
FIXABLE: frozenset[str] = frozenset(s.name for s in SOURCES if s.fixable)

#: The three that are literally the same bug wearing three hats. One ``sorted()``
#: per call site closes all of them, and :mod:`.layers` prices the family.
ORDERING_FAMILY: tuple[str, ...] = ("dict_order", "set_order", "tie_break_order")

#: What the clock reads once it is frozen. A number, so a prompt built at replay
#: is byte-identical to the prompt that was recorded.
FROZEN_CLOCK = 1_700_000_000


@lru_cache(maxsize=None)
def _hash32(text: str) -> int:
    """First 32 bits of the L0 FNV-1a. Cached: the same prompt recurs a lot."""
    return int(fnv1a64(text)[:8], 16)


def mix(*parts: Any) -> int:
    """A stable 32-bit integer from anything printable. Portable to the browser."""
    return _hash32("|".join(str(p) for p in parts))


@dataclass(frozen=True)
class Entropy:
    """The only object on this level allowed to be a source of disagreement.

    ``live`` is the set of sources that are still wired to the world. ``nonce``
    is what changes between two runs of *the same input* -- a different second on
    the clock, a different uuid, a different completion order. Freezing a source
    removes its dependence on the nonce; it does not remove the source.
    """

    seed: int = 20260826
    live: frozenset[str] = frozenset(SOURCE_NAMES)
    nonce: int = 0

    def __post_init__(self) -> None:
        unknown = sorted(n for n in self.live if n not in BY_NAME)
        if unknown:
            raise KeyError("unknown entropy source(s): %s" % ", ".join(unknown))

    # ---------------------------------------------------------------- draws
    def draw(self, source: str, *index: Any) -> int:
        """One integer from ``source``. Constant in the nonce when frozen."""
        if source not in BY_NAME:
            raise KeyError("unknown entropy source %r" % source)
        salt = self.nonce if source in self.live else 0
        return Lcg(mix(self.seed, source, salt, *index)).next_int()

    def below(self, source: str, bound: int, *index: Any) -> int:
        """Uniform in ``[0, bound)``, taken from the HIGH bits.

        Not ``% bound``. The L1 generator is a 31-bit LCG whose multiplier and
        increment are both odd, so the low bit of one step is the seed's low bit
        plus one, and ``draw() % 2`` came back constant across the first ten
        nonces -- which silently froze the ``sampling`` source and half of every
        shuffle. Multiplying and shifting reads the top of the word instead, and
        it is exact integer arithmetic, so the browser port cannot drift.
        """
        if bound <= 0:
            raise ValueError("below() needs a positive bound")
        return (self.draw(source, *index) * bound) >> 31

    def is_live(self, source: str) -> bool:
        return source in self.live

    # ------------------------------------------------------- the three fixes
    def clock(self, *index: Any) -> int:
        """What ``now()`` returns. Frozen means the prompt is byte-identical."""
        if not self.is_live("wall_clock"):
            return FROZEN_CLOCK
        return FROZEN_CLOCK + self.below("wall_clock", 86400, *index)

    def order(self, source: str, items: Sequence[Any], *index: Any) -> tuple:
        """Iterate ``items``. Frozen is ``sorted()``; live is a real permutation.

        This is the whole ordering family in four lines. The fix is visible in
        the code because it *is* the frozen branch.
        """
        seq = list(items)
        if not self.is_live(source):
            return tuple(sorted(seq, key=str))
        # A Fisher-Yates shuffle driven by the source, so the permutation is a
        # genuine one rather than a rotation that a sort would hide.
        for i in range(len(seq) - 1, 0, -1):
            j = self.below(source, i + 1, *index, i)
            seq[i], seq[j] = seq[j], seq[i]
        return tuple(seq)

    def request_id(self, intent: str, *index: Any) -> str:
        """The id that rides in the payload and means nothing.

        Frozen, it is derived from the intent -- which is L0's key, and the only
        reason a payload-keyed cassette can hit twice.
        """
        if not self.is_live("request_id"):
            return "rid-" + fnv1a64("intent|" + intent)[:12]
        return "rid-" + format(self.draw("request_id", intent, *index), "08x")

    # --------------------------------------------------------------- freezing
    def freeze(self, *sources: str) -> "Entropy":
        return Entropy(self.seed, self.live - set(sources), self.nonce)

    def thaw(self, *sources: str) -> "Entropy":
        return Entropy(self.seed, self.live | set(sources), self.nonce)

    def only(self, *sources: str) -> "Entropy":
        """Everything frozen except these."""
        return Entropy(self.seed, frozenset(sources), self.nonce)

    def at(self, nonce: int) -> "Entropy":
        return Entropy(self.seed, self.live, nonce)

    def as_dict(self) -> dict:
        return {
            "seed": self.seed,
            "nonce": self.nonce,
            "live": sorted(self.live),
            "live_by_layer": {ly: sorted(set(BY_LAYER[ly]) & self.live) for ly in LAYERS},
        }


def all_live(seed: int = 20260826, nonce: int = 0) -> Entropy:
    return Entropy(seed, frozenset(SOURCE_NAMES), nonce)


def all_frozen(seed: int = 20260826, nonce: int = 0) -> Entropy:
    return Entropy(seed, frozenset(), nonce)


def fixed_everything_fixable(seed: int = 20260826, nonce: int = 0) -> Entropy:
    """Every source you own, closed. What is left is the model."""
    return Entropy(seed, frozenset(SOURCE_NAMES) - FIXABLE, nonce)


def layer_split(names: Iterable[str]) -> dict:
    """How a set of sources divides across the three layers."""
    got = set(names)
    return {layer: sorted(got & set(BY_LAYER[layer])) for layer in LAYERS}


# --------------------------------------------------------------------------
# The structural claim, checked rather than asserted.
# --------------------------------------------------------------------------
#: Modules that may not import a real source of non-determinism. Every module in
#: the package, including this one -- the level is a simulation on purpose, so a
#: measured divergence has exactly one cause.
FORBIDDEN_IMPORTS: tuple[str, ...] = ("random", "uuid", "secrets", "time", "datetime")

#: Calls that would reintroduce one.
FORBIDDEN_CALLS: tuple[str, ...] = (
    "time.time", "time.monotonic", "random.random", "random.choice", "random.shuffle",
    "random.randint", "uuid.uuid4", "datetime.now", "datetime.utcnow", "os.urandom",
)


def one_clock(package_dir: str | None = None) -> dict:
    """Parse every module in this package and prove the entropy has one door.

    Three questions asked of the artefact rather than of the prose:

    1. does any module import a real source of non-determinism? (``time``,
       ``random``, ``uuid``, ``secrets``, ``datetime``)
    2. does any module iterate a ``set``, a ``dict`` or ``.keys()/.values()/
       .items()`` without a ``sorted()`` around it? That is the ordering family,
       and it is the bug this level measures, so the package may not contain one.
    3. how many call sites reach :class:`Entropy`? They are the door, and they
       all take a *named* source, so every draw on this level is attributable.

    L3 proved there was one call site that reached the world by parsing
    ``gate.py``. This is the same move: a claim about the code, answered by
    reading the code.
    """
    import ast
    import io
    import os

    here = package_dir or os.path.dirname(os.path.abspath(__file__))
    modules = sorted(f for f in os.listdir(here) if f.endswith(".py"))

    bad_imports: list[tuple[str, str]] = []
    bad_calls: list[tuple[str, str]] = []
    unsorted_iterations: list[tuple[str, int]] = []
    draw_sites = 0
    sorted_calls = 0

    def call_name(node: ast.AST) -> str:
        if isinstance(node, ast.Attribute):
            return "%s.%s" % (call_name(node.value), node.attr)
        if isinstance(node, ast.Name):
            return node.id
        return "?"

    for name in modules:
        path = os.path.join(here, name)
        with io.open(path, "r", encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), filename=name)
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
                if fn.endswith(".draw") or fn.endswith(".below") or fn.endswith(".order"):
                    draw_sites += 1
            elif isinstance(node, (ast.For, ast.comprehension)):
                target = node.iter
                if _is_unordered(target):
                    line = getattr(target, "lineno", 0)
                    unsorted_iterations.append((name, line))

    return {
        "package": os.path.basename(here),
        "modules": len(modules),
        "module_names": modules,
        "forbidden_imports": bad_imports,
        "forbidden_calls": bad_calls,
        "unsorted_iterations": unsorted_iterations,
        "entropy_call_sites": draw_sites,
        "sorted_calls": sorted_calls,
        "clean": not bad_imports and not bad_calls and not unsorted_iterations,
        "sources": len(SOURCES),
        "layers": {ly: len(BY_LAYER[ly]) for ly in LAYERS},
    }


def _is_unordered(node: Any) -> bool:
    """True when this iterable has no defined order and nothing sorted it."""
    import ast

    if isinstance(node, ast.Set) or isinstance(node, ast.SetComp):
        return True
    if isinstance(node, ast.Call):
        fn = node.func
        if isinstance(fn, ast.Name) and fn.id in ("set", "frozenset"):
            return True
        if isinstance(fn, ast.Attribute) and fn.attr in ("keys", "values", "items"):
            return True
    return False


__all__ = [
    "LAYERS",
    "Source",
    "SOURCES",
    "SOURCE_NAMES",
    "BY_NAME",
    "BY_LAYER",
    "FIXABLE",
    "ORDERING_FAMILY",
    "FROZEN_CLOCK",
    "FORBIDDEN_IMPORTS",
    "FORBIDDEN_CALLS",
    "Entropy",
    "mix",
    "all_live",
    "all_frozen",
    "fixed_everything_fixable",
    "layer_split",
    "one_clock",
]
