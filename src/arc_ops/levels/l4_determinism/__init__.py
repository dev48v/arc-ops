"""L4 -- Determinism & replay. BUILT.

    Can I re-run this transcript and get the same decisions?

L3 can prove a person said yes to these exact bytes. It cannot tell you why the
agent proposed them, or whether it would propose them again. This level is the
one that asks, and the answer is not the one the question expects.

The whole level in one sentence: **reproducibility is not a rate, it is a set.**
A determinism harness that reports "94% of steps reproduce" has averaged a
column in which 92% of the steps reproduce *every single time* and the rest are
closer to coin flips. No step in the corpus is anywhere near the average. The
useful output of a replay suite is the list of steps that move -- and almost
nobody's replay suite produces one.

Six things are measured rather than asserted, each against a control:

* :mod:`.entropy` -- ten named sources of disagreement on three layers, each with
  a layer, a fix and a flag for whether the fix is yours. Nothing in the package
  may import :mod:`random`, :mod:`time`, :mod:`uuid` or iterate an unordered
  collection, and :func:`~.entropy.one_clock` proves that by parsing the package
  with :mod:`ast` rather than by saying so -- the same move L3's ``one_door``
  made on ``gate.py``.
* :mod:`.model` -- an opinion, a twitch and a tie you do not own. Temperature 0
  removes the sampling and leaves the argmax over numbers somebody else's kernel
  produced, and :func:`~.model.temperature_zero_is_not_determinism` counts how
  many decisions that actually pins.
* :mod:`.harness` -- an eight-step agent loop whose transcript is its own input.
  The claim this module was written to demonstrate -- that one flipped decision
  drags the rest of the run with it -- is measured over every diverged pair the
  corpus produces and comes back **zero**, with 100% of downstream prompts
  changed. It is kept as a control that failed.
* :mod:`.cassette` -- four key recipes and two miss policies. The key has no
  default because ``ordinal`` is a legal, common, shipped answer.
* :mod:`.replay` -- record, seal, and replay in a world that has moved on. Both
  controls live here: ``seed_only`` pins the model seed, replays nothing, and
  passes five of five self-checks; ``none`` runs it twice and hopes.
* :mod:`.layers` -- freeze one layer at a time and subtract. "It is
  non-deterministic because there is a model in it" becomes a percentage, and
  the percentage is 35.7.

Two controls ship, both selectable from ``config.yaml``:

* ``use: none`` -- run it twice and diff. No tape, no seed.
* ``use: seed_only`` -- THE control. Pin the model seed, which really does pin
  the model layer, and replay nothing. It reports five of five self-checks green
  while zero calls come off the tape, because not one of the five checks a replay
  harness runs on itself asks how many did.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

from .. import LevelSpec
from .cassette import KEY_MODES, MISS_MODES, SELF_CHECKS, Cassette, NotRecorded, ReplayReport
from .entropy import (
    FIXABLE,
    LAYERS,
    ORDERING_FAMILY,
    SOURCE_NAMES,
    SOURCES,
    Entropy,
    all_frozen,
    all_live,
    one_clock,
)
from .harness import (
    DEFAULT_CONFIG,
    HarnessConfig,
    RunFleet,
    Trace,
    cascade,
    cascade_over_the_corpus,
    record,
    reproducibility_is_a_set,
    run,
    the_screening_test_you_would_build,
)
from .layers import FLEET, REFERENCE_RUN, attribution, per_source, the_fixable_share, the_ladder
from .model import CASES, FRAGILE_MARGIN, NUMERIC_NOISE, PROMPT_SENSITIVITY, V1, V2, corpus_stats
from .replay import (
    DRIFTS,
    a_stale_tape_lies_more_often_than_it_fails,
    key_matrix,
    no_replay,
    record_and_replay,
    seed_only,
    tape_survives_a_change,
)

SPEC = LevelSpec(
    index=4,
    slug="determinism",
    title="Determinism & replay",
    question="Can I re-run this transcript and get the same decisions?",
    teaser=(
        "Re-run a transcript and diff the decisions. Reproducibility turns out not to "
        "be a rate that applies to every step -- it is a set of specific steps -- and "
        "the cassette that pins them lies 97% of the time the moment the harness "
        "changes."
    ),
    control=(
        "seed_only and none: a replay that pins the model seed and nothing else, which "
        "serves zero calls off the tape while reporting five of five self-checks green, "
        "and no replay at all."
    ),
    built=True,
    options=("record_replay", "seed_only", "none"),
    default="record_replay",
)

#: ``use`` values, and what each one wires up.
USES: tuple[str, ...] = ("record_replay", "seed_only", "none")


@dataclass
class ReplayPolicy:
    """A live replay policy: a key, a miss rule, and whether the model is on the tape.

    Four parts and only the first is the one people configure. The other three are
    the difference between a cassette and a green test that replayed nothing.
    """

    use: str
    key: str
    on_miss: str
    record_model: bool = True
    steps: int = DEFAULT_CONFIG.steps
    temperature: int = 0
    model: str = "v1"
    escalate_on_tie: bool = False
    fleet: int = FLEET

    @property
    def replaying(self) -> bool:
        return self.use == "record_replay"

    @property
    def strict(self) -> bool:
        return self.on_miss == "strict"

    @property
    def config(self) -> HarnessConfig:
        return HarnessConfig(steps=self.steps, temperature=self.temperature,
                             model=self.model, escalate_on_tie=self.escalate_on_tie)

    def cassette(self) -> Cassette:
        """A fresh tape wired the way this policy says. ``None`` uses never call it."""
        if not self.replaying:
            raise KeyError("use = %r does not have a tape; that is what makes it a control"
                           % self.use)
        return Cassette(key_mode=self.key, on_miss=self.on_miss,
                        record_model=self.record_model)

    def replay(self, run_id: int = REFERENCE_RUN, nonce: int = 1) -> dict:
        """Record once, replay once, and report every count a claim could rest on."""
        if self.use == "none":
            return no_replay(run_id, self.config, nonce=nonce)
        if self.use == "seed_only":
            return seed_only(run_id, self.config, nonce=nonce)
        report, _, _ = record_and_replay(run_id, key_mode=self.key, on_miss=self.on_miss,
                                         record_model=self.record_model, cfg=self.config,
                                         nonce=nonce)
        return report.as_dict()

    def fleet_stats(self, run_id: int = REFERENCE_RUN) -> dict:
        """What the same input does when it is run ``fleet`` times with no tape."""
        return RunFleet(run_id=run_id, size=self.fleet, ent=all_live(),
                        cfg=self.config).stats()

    def uncovered_sources(self) -> tuple[str, ...]:
        """Sources this policy leaves live. ``seed_only`` leaves eight of ten."""
        if self.use == "record_replay":
            return ()
        if self.use == "seed_only":
            return tuple(s for s in SOURCE_NAMES if s in FIXABLE)
        return SOURCE_NAMES

    def as_dict(self) -> dict:
        return {
            "use": self.use,
            "key": self.key,
            "on_miss": self.on_miss,
            "record_model": self.record_model,
            "steps": self.steps,
            "temperature": self.temperature,
            "model": self.config.version.name,
            "escalate_on_tie": self.escalate_on_tie,
            "fleet": self.fleet,
            "replaying": self.replaying,
            "uncovered_sources": list(self.uncovered_sources()),
        }


def build(config: Optional[Mapping[str, Any]] = None) -> ReplayPolicy:
    """Turn the ``l4_determinism`` block of the config into a live replay policy.

    Two settings are required and have **no default anywhere in the stack**:
    ``key`` and ``on_miss``.

    ``key`` decides what a recorded answer is filed under, and every one of the
    four options is a real, shipped answer. ``ordinal`` -- the *n*-th call -- is
    what a naive cassette does, it is perfect on the replay that recorded it, and
    the first time somebody inserts a step it answers 97.4% of calls with a
    recording made for a different one and never once says it does not know. A
    default here would be this project choosing, on your behalf, whether your
    replay suite fails loudly or lies quietly.

    ``on_miss`` decides what happens when the tape does not have it. ``live`` is
    what almost every record/replay library does, it is a legal and measured
    answer, and it is the entire reason a replay suite stays green while calling
    the thing it was meant to be replaying.

    ``record_model`` is required when ``use = record_replay``, for the same
    reason L2 requires ``estimate_safety`` when it enforces: an HTTP-level
    cassette records the tool calls and not the model, so it re-calls the model
    on every step of the replay -- eight of eight on the reference run -- and
    nothing in it prints that.

    Both controls still have to state the key they are ignoring, so a control row
    and a replaying row are comparable numbers rather than two experiments.
    """
    block = dict((config or {}).get("l4_determinism", {}) or {})
    use = str(block.get("use", SPEC.default))
    if use not in USES:
        raise KeyError("l4_determinism.use = %r; options are %s" % (use, ", ".join(USES)))
    settings = dict(block.get("settings", {}) or {})

    key = settings.get("key")
    if key is None:
        raise KeyError(
            "l4_determinism.settings.key is required -- 'ordinal' is a valid and "
            "measured answer (it is what a hand-rolled cassette does, and it is "
            "perfect on the replay that recorded it), but it has to be chosen out "
            "loud, because it decides whether a stale tape fails loudly or answers "
            "97% of your calls with a recording made for a different one"
        )
    key = str(key)
    if key not in KEY_MODES:
        raise KeyError("key = %r; options are %s" % (key, ", ".join(KEY_MODES)))

    on_miss = settings.get("on_miss")
    if on_miss is None:
        raise KeyError(
            "l4_determinism.settings.on_miss is required -- 'live' is what almost "
            "every record/replay library does by default, and it is the reason a "
            "replay suite reports five of five self-checks green while calling the "
            "thing it was supposed to be replaying. The controls need it too, so "
            "that ignoring it is measurable"
        )
    on_miss = str(on_miss)
    if on_miss not in MISS_MODES:
        raise KeyError("on_miss = %r; options are %s" % (on_miss, ", ".join(MISS_MODES)))

    record_model = settings.get("record_model")
    if use == "record_replay" and record_model is None:
        raise KeyError(
            "l4_determinism.settings.record_model is required when use = record_replay "
            "-- false is what every HTTP-level cassette gives you, and on the "
            "reference run it re-calls the model on eight steps out of eight while "
            "reporting a full tool tape"
        )
    record_model = True if record_model is None else bool(record_model)

    steps = int(settings.get("steps", DEFAULT_CONFIG.steps))
    if steps < 1:
        raise ValueError("a run with no steps is not a run")
    temperature = int(settings.get("temperature", 0))
    if not 0 <= temperature <= 100:
        raise ValueError("temperature is a percentage of the score spread")
    fleet = int(settings.get("fleet", FLEET))
    if fleet < 1:
        raise ValueError("a fleet of nothing measures nothing")

    model = str(settings.get("model", "v1"))
    policy = ReplayPolicy(
        use=use,
        key=key,
        on_miss=on_miss,
        record_model=record_model,
        steps=steps,
        temperature=temperature,
        model=model,
        escalate_on_tie=bool(settings.get("escalate_on_tie", False)),
        fleet=fleet,
    )
    policy.config.version  # raises on an unknown model rather than at replay time
    return policy


__all__ = [
    "SPEC",
    "USES",
    "KEY_MODES",
    "MISS_MODES",
    "SELF_CHECKS",
    "DRIFTS",
    "LAYERS",
    "SOURCES",
    "SOURCE_NAMES",
    "FIXABLE",
    "ORDERING_FAMILY",
    "FRAGILE_MARGIN",
    "NUMERIC_NOISE",
    "PROMPT_SENSITIVITY",
    "CASES",
    "V1",
    "V2",
    "ReplayPolicy",
    "build",
    "Cassette",
    "NotRecorded",
    "ReplayReport",
    "Entropy",
    "all_live",
    "all_frozen",
    "one_clock",
    "corpus_stats",
    "HarnessConfig",
    "DEFAULT_CONFIG",
    "RunFleet",
    "Trace",
    "run",
    "record",
    "cascade",
    "cascade_over_the_corpus",
    "reproducibility_is_a_set",
    "the_screening_test_you_would_build",
    "record_and_replay",
    "key_matrix",
    "tape_survives_a_change",
    "a_stale_tape_lies_more_often_than_it_fails",
    "seed_only",
    "no_replay",
    "attribution",
    "per_source",
    "the_fixable_share",
    "the_ladder",
    "REFERENCE_RUN",
    "FLEET",
]
