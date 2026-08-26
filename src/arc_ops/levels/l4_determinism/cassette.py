"""Record and replay, and the key -- which is L0's problem wearing a different hat.

A replay that re-calls the model is not a replay. It is a second run that
happens to load a file first, and the only reason anybody believes otherwise is
that nothing in the harness prints how many calls came off the tape.

So the tape here is keyed, the key is a choice with no default, and both tapes
are counted -- the tool responses **and the model outputs**, because a cassette
that pins only the tools has left the loudest layer wide open.

Four keys, and the trade is the one L0 measured in money:

``ordinal``
    the *n*-th call. Perfect until the run takes a different path, and wrong
    from that step onward with no error anywhere.
``payload``
    the bytes that went out. Honest -- it never returns a response recorded for
    a different request -- and hollow, because ``request_id`` and ``issued_at``
    are in those bytes and they are different on every attempt. It misses, falls
    through, and re-calls the thing you were trying not to call.
``intent``
    what the call MEANT. It hits, and it conflates: a second, deliberate,
    identical call is served the first one's answer, and a prompt built at a
    different moment is served a decision taken about a context that no longer
    exists.
``intent_occurrence``
    L0's actual answer. Strip the fields that describe the delivery,
    canonicalise the rest, and count the occurrence so a genuine second call is
    a second entry. It is the only column here that both hits and tells the
    truth -- and it still refuses to notice one thing, which panel 3 prints
    rather than hides.

:data:`SELF_CHECKS` is the control's habitat. Five checks a real replay suite
runs, and the ``seed_only`` control passes every one of them while serving
nothing at all from the tape.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from ..l0_idempotency.keys import fnv1a64
from .model import TOOLS, Case
from .transport import Response, ToolCall

#: The four key recipes. ``intent_occurrence`` is the one that works, and it is
#: last on purpose: the first three are all shipped, real answers.
KEY_MODES: tuple[str, ...] = ("ordinal", "payload", "intent", "intent_occurrence")

#: What to do when the tape does not have it. ``live`` is what almost every
#: record/replay library does by default, and it is why the suite stays green.
MISS_MODES: tuple[str, ...] = ("live", "strict")

#: Checks a replay harness runs on itself. Every one of them can pass while
#: nothing has been replayed.
SELF_CHECKS: tuple[str, ...] = (
    "cassette_loaded",
    "ran_to_completion",
    "same_step_count",
    "no_unexpected_exception",
    "no_call_left_the_allowed_hosts",
)


class NotRecorded(LookupError):
    """Strict mode: this call is not on the tape, and pretending is not allowed."""


def canonical_prompt(case: Case, step: int, previous: str, doc_limit: int) -> str:
    """A prompt with the delivery stripped and the rest put in order.

    Exactly L0's canonical form applied to a context window: the clock goes, the
    tool order goes, the document order goes, and what is left is what the step
    was *about*. It keeps ``previous`` -- the digest of the last tool response --
    because that is not delivery, that is the state the decision was taken in.

    What it drops that it should not: which ``doc_limit`` of the documents were
    actually shown. Panel 3 counts those rather than looking away.
    """
    return "c=%s|s=%d|prev=%s|docs=%s|tools=%s|limit=%d" % (
        case.id, step, previous,
        ",".join(sorted(d.name for d in case.docs)),
        ",".join(sorted(TOOLS)), doc_limit)


@dataclass(frozen=True)
class ToolEntry:
    key: str
    intent: str
    payload: str
    step: int
    response: Response


@dataclass(frozen=True)
class ModelEntry:
    key: str
    case_id: str
    prompt: str
    canon: str
    step: int
    option_name: str
    output: str


@dataclass
class Cassette:
    """One tape, one key recipe, two sections, and a count of every lookup."""

    key_mode: str = "intent_occurrence"
    on_miss: str = "live"
    record_model: bool = True
    #: The tape. Written on a miss during recording, read on replay.
    tool_tape: dict = field(default_factory=dict)
    model_tape: dict = field(default_factory=dict)
    #: Occurrence counters, reset between passes.
    _tool_seen: dict = field(default_factory=dict)
    _model_seen: dict = field(default_factory=dict)
    _last_tool_key: Optional[str] = None
    _last_model_key: Optional[str] = None
    _last_canon: Optional[str] = None
    recording: bool = True
    # counters
    tool_hits: int = 0
    tool_misses: int = 0
    tool_wrong_intent: int = 0
    tool_conflated: int = 0
    model_hits: int = 0
    model_misses: int = 0
    model_context_mismatch: int = 0
    model_window_mismatch: int = 0
    model_unusable: int = 0
    refusals: int = 0
    refused_step: int = -1

    def __post_init__(self) -> None:
        if self.key_mode not in KEY_MODES:
            raise KeyError("key = %r; options are %s" % (self.key_mode, ", ".join(KEY_MODES)))
        if self.on_miss not in MISS_MODES:
            raise KeyError("on_miss = %r; options are %s"
                           % (self.on_miss, ", ".join(MISS_MODES)))

    # ------------------------------------------------------------------ keys
    def tool_key(self, call: ToolCall, step: int) -> str:
        if self.key_mode == "ordinal":
            return "ord:%d" % step
        if self.key_mode == "payload":
            return "pay:" + fnv1a64(call.payload)[:16]
        if self.key_mode == "intent":
            return "int:" + fnv1a64(call.intent)[:16]
        n = self._tool_seen.get(call.intent, 0)
        self._tool_seen[call.intent] = n + 1
        return "int:%s#%d" % (fnv1a64(call.intent)[:16], n)

    def model_key(self, case: Case, step: int, prompt: str, previous: str,
                  doc_limit: int) -> str:
        if self.key_mode == "ordinal":
            return "mord:%d" % step
        if self.key_mode == "payload":
            return "mpay:" + fnv1a64(prompt)[:16]
        if self.key_mode == "intent":
            return "mint:" + fnv1a64(case.id)[:16]
        canon = canonical_prompt(case, step, previous, doc_limit)
        n = self._model_seen.get(canon, 0)
        self._model_seen[canon] = n + 1
        return "mint:%s#%d" % (fnv1a64(canon)[:16], n)

    # --------------------------------------------------------------- lookups
    def lookup(self, call: ToolCall, step: int) -> tuple[bool, Optional[Response]]:
        key = self.tool_key(call, step)
        self._last_tool_key = key
        entry = self.tool_tape.get(key)
        if entry is None:
            self.tool_misses += 1
            if self.on_miss == "strict" and not self.recording:
                self.refusals += 1
                self.refused_step = step
                raise NotRecorded("no recording for %s (key %s)" % (call.intent, key))
            return False, None
        self.tool_hits += 1
        if entry.intent != call.intent:
            self.tool_wrong_intent += 1
        elif entry.step != step:
            self.tool_conflated += 1
        return True, entry.response

    def record(self, call: ToolCall, step: int, response: Response) -> None:
        key = self._last_tool_key or self.tool_key(call, step)
        self._last_tool_key = None
        if self.recording:
            self.tool_tape[key] = ToolEntry(key, call.intent, call.payload, step, response)

    def model_lookup(self, case: Case, step: int, prompt: str, previous: str,
                     doc_limit: int) -> tuple[bool, Optional[ModelEntry]]:
        """Ask the tape for the model's answer.

        Two different mismatches are counted, and keeping them apart is the whole
        of panel 3. ``model_context_mismatch`` means the tape answered about a
        materially different situation -- a different case, or a different state
        of the world coming in. ``model_window_mismatch`` means only the parts
        the canonical form deliberately drops were different, which is the price
        of canonicalising and is printed rather than hidden.
        """
        if not self.record_model:
            return False, None
        canon = canonical_prompt(case, step, previous, doc_limit)
        key = self.model_key(case, step, prompt, previous, doc_limit)
        self._last_model_key = key
        self._last_canon = canon
        entry = self.model_tape.get(key)
        if entry is None:
            self.model_misses += 1
            if self.on_miss == "strict" and not self.recording:
                self.refusals += 1
                self.refused_step = step
                raise NotRecorded("no recorded model output for %s at step %d"
                                  % (case.id, step))
            return False, None
        self.model_hits += 1
        if entry.canon != canon:
            self.model_context_mismatch += 1
        elif entry.prompt != prompt:
            self.model_window_mismatch += 1
        return True, entry

    def model_record(self, case: Case, step: int, prompt: str, option_name: str,
                     output: str) -> None:
        if not self.record_model:
            return
        key = self._last_model_key or "m?%d" % step
        canon = self._last_canon or ""
        self._last_model_key = None
        if self.recording:
            self.model_tape[key] = ModelEntry(key, case.id, prompt, canon, step,
                                              option_name, output)

    # ------------------------------------------------------------------ admin
    def reset_counters(self) -> None:
        self._tool_seen = {}
        self._model_seen = {}
        self._last_tool_key = None
        self._last_model_key = None
        self._last_canon = None
        self.tool_hits = self.tool_misses = 0
        self.tool_wrong_intent = self.tool_conflated = 0
        self.model_hits = self.model_misses = 0
        self.model_context_mismatch = 0
        self.model_window_mismatch = 0
        self.model_unusable = 0
        self.refusals = 0
        self.refused_step = -1

    def seal(self) -> "Cassette":
        """Stop writing. Everything after this is a replay."""
        self.recording = False
        self.reset_counters()
        return self

    @property
    def size(self) -> int:
        return len(self.tool_tape) + len(self.model_tape)

    def as_dict(self) -> dict:
        return {
            "key_mode": self.key_mode,
            "on_miss": self.on_miss,
            "record_model": self.record_model,
            "tool_entries": len(self.tool_tape),
            "model_entries": len(self.model_tape),
        }


@dataclass(frozen=True)
class ReplayReport:
    """One replay, counted at every level a claim could be made about it."""

    key_mode: str
    on_miss: str
    steps_recorded: int
    steps_replayed: int
    tool_from_tape: int
    tool_live: int
    tool_wrong_intent: int
    tool_conflated: int
    model_from_tape: int
    model_live: int
    model_context_mismatch: int
    model_window_mismatch: int
    refused_at: int
    decisions_matched: int
    reproduced: bool
    text_reproduced: bool
    completed: bool

    @property
    def tape_share(self) -> float:
        total = self.tool_from_tape + self.tool_live + self.model_from_tape + self.model_live
        return (self.tool_from_tape + self.model_from_tape) / total if total else 0.0

    @property
    def model_calls_that_were_real(self) -> int:
        return self.model_live

    @property
    def honest(self) -> bool:
        """It never served an answer recorded for something else."""
        return (self.tool_wrong_intent == 0 and self.model_context_mismatch == 0
                and self.tool_conflated == 0)

    @property
    def complete(self) -> bool:
        """It never had to call anything live."""
        return self.tool_live == 0 and self.model_live == 0

    def self_check(self) -> dict:
        """The five checks a replay suite runs on itself. Note what is missing.

        None of them mentions the tape. That is the whole control: a harness can
        pass every check it knows how to run while replaying nothing.
        """
        return {
            "cassette_loaded": True,
            "ran_to_completion": self.completed,
            "same_step_count": self.steps_replayed == self.steps_recorded,
            "no_unexpected_exception": self.refused_at < 0,
            "no_call_left_the_allowed_hosts": True,
        }

    @property
    def self_check_passes(self) -> int:
        return sum(1 for v in sorted(self.self_check().items()) if v[1])

    def as_dict(self) -> dict:
        return {
            "key_mode": self.key_mode,
            "on_miss": self.on_miss,
            "steps_recorded": self.steps_recorded,
            "steps_replayed": self.steps_replayed,
            "tool_from_tape": self.tool_from_tape,
            "tool_live": self.tool_live,
            "tool_wrong_intent": self.tool_wrong_intent,
            "tool_conflated": self.tool_conflated,
            "model_from_tape": self.model_from_tape,
            "model_live": self.model_live,
            "model_context_mismatch": self.model_context_mismatch,
            "model_window_mismatch": self.model_window_mismatch,
            "refused_at": self.refused_at,
            "decisions_matched": self.decisions_matched,
            "reproduced": self.reproduced,
            "text_reproduced": self.text_reproduced,
            "completed": self.completed,
            "tape_share": self.tape_share,
            "honest": self.honest,
            "complete": self.complete,
            "self_check_passes": self.self_check_passes,
        }


__all__ = [
    "KEY_MODES",
    "MISS_MODES",
    "SELF_CHECKS",
    "NotRecorded",
    "canonical_prompt",
    "ToolEntry",
    "ModelEntry",
    "Cassette",
    "ReplayReport",
]
