"""The agent loop, and the transcript it leaves behind.

Eight steps. Each one builds a prompt out of a clock, a tool list, a set of
retrieved documents and a digest of the previous tool response; asks the model;
turns the answer into a tool call; and feeds the result back in.

That last part was supposed to be the whole story of this module: the transcript
is the input to the rest of the transcript, so one flipped decision at step 3
ought to be a different run rather than one divergence. **It is not, and the
number is zero.** :func:`cascade_over_the_corpus` runs the diff over every
diverged pair the corpus produces and finds exactly one changed decision in every
one of them, while every downstream *prompt* is different. The claim this module
was written to demonstrate is kept, measured, and reported as the null it turned
out to be, because the reason is structural and worth more than the slogan: a
changed context can move a score by at most :data:`~.model.PROMPT_SENSITIVITY`,
and a decision only moves if its margin was already inside that band.

Everything a real harness gets from the world arrives through
:class:`~.entropy.Entropy`, so a run is a pure function of
``(run_id, entropy, config)`` and any two runs can be diffed and attributed.

A :class:`Trace` is the recorded artefact. It carries four views of itself, and
keeping them apart is what most of this level measures:

* ``text`` -- every token: the prompts, the model's words, the tool responses.
* ``decisions`` -- what the agent *did*: verb, target, amount, per step.
* ``effects`` -- the same thing with the reversible steps dropped.
* ``payload`` -- the bytes that actually left, delivery fields and all. It is the
  only view that ``request_id`` can reach, which is why a source that changes no
  decision and no token of the transcript still empties a payload-keyed tape.

The grader is outside all of it. Each case in :mod:`.model` carries a
``correct_effect`` the harness never reads, so "this run went wrong" is a
property of the world rather than of the transcript's opinion of itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

from ..l0_idempotency.keys import fnv1a64
from .entropy import Entropy, all_live
from .model import (
    BY_ID,
    CASES,
    FRAGILE_MARGIN,
    IRREVERSIBILITY,
    TOOL_FOR,
    TOOLS,
    VERSIONS,
    Case,
    Choice,
    ModelVersion,
    Option,
    choose,
    say,
    stable_margin,
)
from .transport import Response, ToolCall, Transport

#: Steps in a run. Eight is short for an agent and long enough that panel 6's
#: exponent is visible.
DEFAULT_STEPS = 8

#: How many of the retrieved documents reach the prompt. The truncation is what
#: makes the ordering family bite: reorder four documents, show three.
DEFAULT_DOC_LIMIT = 3

#: Which cases a run sees. Stride 3 within a run against 24 cases, so one run
#: is a mix of balanced decisive cases, clear ones and cosmetic ones rather than
#: eight of a kind; offset 5 between runs so two run ids are different work.
STEP_STRIDE = 3
RUN_OFFSET = 5

#: The extra step a later revision of the harness inserts at the front. It is a
#: real case, and it is what breaks a tape keyed on position.
EXTRA_FIRST_CASE = "c12"


@dataclass(frozen=True)
class HarnessConfig:
    """Everything about the run that is a decision somebody made."""

    steps: int = DEFAULT_STEPS
    doc_limit: int = DEFAULT_DOC_LIMIT
    temperature: int = 0
    model: str = "v1"
    #: The one fix on this level for the model layer. Not a determinism fix.
    escalate_on_tie: bool = False
    #: A later revision of the harness that does one more thing first. Panel 3
    #: replays a tape recorded before it against a run that has it.
    extra_first_step: bool = False
    #: Which revision of the code this is. It rides in the outgoing payload and
    #: nowhere else, so it changes no behaviour at all -- and panel 7 measures
    #: what it does to a tape.
    revision: int = 0

    @property
    def version(self) -> ModelVersion:
        if self.model not in VERSIONS:
            raise KeyError("unknown model %r; options are %s"
                           % (self.model, ", ".join(sorted(VERSIONS))))
        return VERSIONS[self.model]

    def with_(self, **kwargs: object) -> "HarnessConfig":
        base = {
            "steps": self.steps,
            "doc_limit": self.doc_limit,
            "temperature": self.temperature,
            "model": self.model,
            "escalate_on_tie": self.escalate_on_tie,
            "extra_first_step": self.extra_first_step,
            "revision": self.revision,
        }
        base.update(kwargs)
        return HarnessConfig(**base)  # type: ignore[arg-type]

    def as_dict(self) -> dict:
        return {
            "steps": self.steps,
            "doc_limit": self.doc_limit,
            "temperature": self.temperature,
            "model": self.version.name,
            "escalate_on_tie": self.escalate_on_tie,
            "extra_first_step": self.extra_first_step,
            "revision": self.revision,
        }


DEFAULT_CONFIG = HarnessConfig()


@dataclass(frozen=True)
class Decision:
    """What the agent did at one step. Not what it said."""

    step: int
    case: str
    verb: str
    target: str
    amount_cents: int

    @property
    def irreversibility(self) -> int:
        return IRREVERSIBILITY[self.verb]

    @property
    def irreversible(self) -> bool:
        return self.irreversibility > 0

    @property
    def key(self) -> tuple:
        return (self.verb, self.target, self.amount_cents)

    def as_dict(self) -> dict:
        return {"step": self.step, "case": self.case, "verb": self.verb,
                "target": self.target, "amount_cents": self.amount_cents}


@dataclass(frozen=True)
class Step:
    """One turn of the loop, kept whole so a replay can be diffed at any level."""

    index: int
    case: Case
    prompt: str
    output: str
    choice: Choice
    call: ToolCall
    response: Response
    decision: Decision
    served_from_tape: bool = False

    @property
    def text(self) -> str:
        return "%s\n>> %s\n<< %s" % (self.prompt, self.output, self.response.text)

    @property
    def wrong(self) -> bool:
        """The grader's view. The harness never asks this question."""
        return self.case.decisive and self.decision.verb != self.case.correct_effect

    @property
    def harmful(self) -> bool:
        return self.wrong and self.decision.irreversible


@dataclass(frozen=True)
class Trace:
    """A recorded run. The artefact a replay is supposed to reproduce."""

    run_id: int
    steps: tuple[Step, ...]
    entropy: Entropy
    config: HarnessConfig
    live_calls: int = 0
    tape_calls: int = 0
    model_live_calls: int = 0
    model_tape_calls: int = 0

    @property
    def decisions(self) -> tuple[tuple, ...]:
        return tuple(s.decision.key for s in self.steps)

    @property
    def effects(self) -> tuple[tuple, ...]:
        return tuple(s.decision.key for s in self.steps if s.decision.irreversible)

    @property
    def text(self) -> str:
        return "\n".join(s.text for s in self.steps)

    @property
    def tokens(self) -> tuple[str, ...]:
        return tuple(self.text.replace("\n", " ").split(" "))

    @property
    def payload(self) -> str:
        """The bytes that left. The only view a request id can reach."""
        return "\n".join(s.call.payload for s in self.steps)

    @property
    def wrong_steps(self) -> tuple[int, ...]:
        return tuple(s.index for s in self.steps if s.wrong)

    @property
    def harm_steps(self) -> tuple[int, ...]:
        return tuple(s.index for s in self.steps if s.harmful)

    @property
    def failed(self) -> bool:
        return bool(self.wrong_steps)

    @property
    def digest(self) -> str:
        return fnv1a64(self.text)[:16]

    @property
    def decision_digest(self) -> str:
        return fnv1a64("|".join("%s/%s/%d" % d for d in self.decisions))[:16]

    def as_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "steps": len(self.steps),
            "decisions": ["%s/%s/%d" % d for d in self.decisions],
            "digest": self.digest,
            "decision_digest": self.decision_digest,
            "wrong_steps": list(self.wrong_steps),
            "harm_steps": list(self.harm_steps),
            "failed": self.failed,
            "live_calls": self.live_calls,
            "tape_calls": self.tape_calls,
            "model_live_calls": self.model_live_calls,
            "model_tape_calls": self.model_tape_calls,
        }


def cases_for(run_id: int, steps: int, extra_first: bool = False) -> tuple[Case, ...]:
    """Which cases this run sees. A stated rule, so any language reproduces it."""
    picked = tuple(CASES[(run_id * RUN_OFFSET + k * STEP_STRIDE) % len(CASES)]
                   for k in range(steps))
    if extra_first:
        return (BY_ID[EXTRA_FIRST_CASE],) + picked[: steps - 1]
    return picked


def build_prompt(ent: Entropy, cfg: HarnessConfig, case: Case, run_id: int, step: int,
                 previous: str) -> tuple[str, str]:
    """The prompt, and the top document that went into it.

    Four of the six harness sources are in these eight lines, which is the point:
    the non-determinism people go looking for in the model is usually sitting in
    the function that builds the string.
    """
    clock = ent.clock(run_id, step)
    # A cache-busting nonce, because somebody read that caching makes an eval
    # look better than it is. It is in the prompt and it means nothing.
    session = ent.draw("unseeded_rng", run_id, step) % 1000
    tools = ent.order("dict_order", TOOLS, run_id, step)
    docs = ent.order("set_order", [(d.name, d.weight) for d in case.docs], run_id, step)
    best = max(w for _, w in docs)
    contenders = ent.order("tie_break_order", [n for n, w in docs if w == best], run_id, step)
    top_doc = contenders[0]
    shown = tuple(n for n, _ in docs)[: cfg.doc_limit]
    prompt = "s%d|t%d|n%d|tools=%s|docs=%s|top=%s|topic=%s|prev=%s" % (
        step, clock, session, ",".join(tools), ",".join(shown), top_doc, case.topic,
        previous)
    return prompt, top_doc


def make_call(ent: Entropy, step: int, option: Option, clock: int, run_id: int,
              revision: int = 0) -> ToolCall:
    intent = "%s|%s|%d" % (option.effect, option.target, option.amount_cents)
    return ToolCall(
        step=step,
        tool=TOOL_FOR[option.effect],
        target=option.target,
        amount_cents=option.amount_cents,
        verb=option.effect,
        request_id=ent.request_id(intent, run_id, step),
        issued_at=clock,
        attempt=1,
        revision=revision,
    )


def run(run_id: int, ent: Optional[Entropy] = None, cfg: Optional[HarnessConfig] = None,
        *, tape: object = None) -> Trace:
    """One agent run. A pure function of its three arguments.

    ``tape`` is a :class:`~.cassette.Cassette` or ``None``. It is threaded in
    here rather than wrapped around the outside on purpose: a replay that cannot
    reach inside the loop is a re-run, and the whole of panel 3 is about the
    difference.
    """
    ent = ent if ent is not None else all_live()
    cfg = cfg or DEFAULT_CONFIG
    version = cfg.version
    transport = Transport(ent)
    steps: list[Step] = []
    previous = "-"
    live_calls = tape_calls = 0
    model_live = model_taped = 0

    for k, case in enumerate(cases_for(run_id, cfg.steps, cfg.extra_first_step)):
        prompt, top_doc = build_prompt(ent, cfg, case, run_id, k, previous)

        # ---- the model. A cassette that skips this section is not a replay.
        choice: Optional[Choice] = None
        output = ""
        if tape is not None:
            hit, entry = tape.model_lookup(  # type: ignore[attr-defined]
                case, k, prompt, previous, cfg.doc_limit)
            if hit:
                try:
                    option = case.option(entry.option_name)
                except KeyError:
                    tape.model_unusable += 1  # type: ignore[attr-defined]
                else:
                    choice = Choice(option, (), 0, 0, 1, False, False)
                    output = entry.output
                    model_taped += 1
        if choice is None:
            choice = choose(version, case, prompt, ent, k,
                            temperature=cfg.temperature,
                            escalate_on_tie=cfg.escalate_on_tie)
            output = say(prompt, choice.option, top_doc)
            model_live += 1
            if tape is not None:
                tape.model_record(  # type: ignore[attr-defined]
                    case, k, prompt, choice.option.name, output)

        clock = ent.clock(run_id, k)
        call = make_call(ent, k, choice.option, clock, run_id, cfg.revision)
        items = [d.name for d in case.docs]

        from_tape = False
        response: Optional[Response] = None
        if tape is not None:
            hit, recorded = tape.lookup(call, k)  # type: ignore[attr-defined]
            if hit:
                response, from_tape = recorded, True
        if response is None:
            response = transport.call(call, items, run_id)
            if tape is not None:
                tape.record(call, k, response)  # type: ignore[attr-defined]
        if from_tape:
            tape_calls += 1
        else:
            live_calls += 1

        decision = Decision(k, case.id, choice.option.effect, choice.option.target,
                            choice.option.amount_cents)
        steps.append(Step(k, case, prompt, output, choice, call, response, decision,
                          served_from_tape=from_tape))
        previous = response.digest

    return Trace(run_id, tuple(steps), ent, cfg, live_calls=live_calls, tape_calls=tape_calls,
                 model_live_calls=model_live, model_tape_calls=model_taped)


def record(run_id: int = 0, ent: Optional[Entropy] = None,
           cfg: Optional[HarnessConfig] = None) -> Trace:
    """The recorded run: nonce 0, whatever is live. Every panel diffs against it."""
    ent = (ent if ent is not None else all_live()).at(0)
    return run(run_id, ent, cfg)


@dataclass
class RunFleet:
    """A population of runs of the *same input*, differing only in the nonce.

    This is the object most replay tooling never builds, and panel 7 is what
    happens when you do: a cassette holds one run, a fleet holds the class.
    """

    run_id: int = 0
    size: int = 120
    ent: Entropy = field(default_factory=all_live)
    cfg: HarnessConfig = field(default_factory=lambda: DEFAULT_CONFIG)

    def traces(self) -> tuple[Trace, ...]:
        return tuple(run(self.run_id, self.ent.at(n), self.cfg) for n in range(self.size))

    def baseline(self) -> Trace:
        return run(self.run_id, self.ent.at(0), self.cfg)

    def stats(self) -> dict:
        base = self.baseline()
        traces = self.traces()
        same_decisions = sum(1 for t in traces if t.decisions == base.decisions)
        same_text = sum(1 for t in traces if t.text == base.text)
        same_payload = sum(1 for t in traces if t.payload == base.payload)
        counts: dict[str, int] = {}
        for t in traces:
            counts[t.decision_digest] = counts.get(t.decision_digest, 0) + 1
        distinct = len(counts)
        # Baseline-free. run_agreement is the share of the fleet matching ONE
        # arbitrary recording, and freezing a source changes which recording that
        # is -- so a ladder of fixes measured that way is not monotone and the
        # non-monotonicity is an artefact of the baseline, not of the fix. This is
        # the probability that two independently drawn runs of the same input
        # agree, which is 1.0 exactly when nothing is live.
        n = len(traces)
        pairs = sum(c * (c - 1) for c in sorted(counts.values()))
        pair_agreement = pairs / (n * (n - 1)) if n > 1 else 1.0
        failed = sum(1 for t in traces if t.failed)
        harm = sum(len(t.harm_steps) for t in traces)
        step_matches = 0
        step_total = 0
        for t in traces:
            for a, b in zip(base.decisions, t.decisions):
                step_total += 1
                step_matches += 1 if a == b else 0
        return {
            "runs": len(traces),
            "same_decisions": same_decisions,
            "same_text": same_text,
            "distinct_decision_sequences": distinct,
            "run_agreement": same_decisions / len(traces),
            "pair_agreement": pair_agreement,
            "modal_share": max(sorted(counts.values())) / len(traces),
            "text_agreement": same_text / len(traces),
            "payload_agreement": same_payload / len(traces),
            "step_agreement": step_matches / step_total,
            "failed_runs": failed,
            "failure_rate": failed / len(traces),
            "harm_steps": harm,
        }

    def per_step(self) -> tuple[dict, ...]:
        """One row per step: how often this step agreed with the baseline.

        The row people never look at, and the whole of panel 1. A fleet-wide
        step agreement is a mean over this column, and the column is bimodal.
        """
        base = self.baseline()
        traces = self.traces()
        rows = []
        for k in range(len(base.decisions)):
            agree = sum(1 for t in traces if t.decisions[k] == base.decisions[k])
            case = base.steps[k].case
            rows.append({
                "step": k,
                "case": case.id,
                "decisive": case.decisive,
                "balanced": case.balanced,
                "margin": stable_margin(self.cfg.version, case),
                "fragile": stable_margin(self.cfg.version, case) <= FRAGILE_MARGIN,
                "agreement": agree / len(traces),
                "flips": len(traces) - agree,
            })
        return tuple(rows)


def first_divergence(a: Trace, b: Trace) -> int:
    """The first step whose decision differs. ``-1`` when they agree."""
    for i, (x, y) in enumerate(zip(a.decisions, b.decisions)):
        if x != y:
            return i
    return -1


def cascade(a: Trace, b: Trace) -> dict:
    """What one flipped decision costs downstream.

    The number people expect is 1. The number they get is however many steps
    were left, because the prompt at step k+1 contains a digest of the response
    to step k.
    """
    at = first_divergence(a, b)
    if at < 0:
        return {"diverged": False, "at": -1, "decisions_changed": 0,
                "steps_after": 0, "prompts_changed": 0, "text_changed": a.text != b.text}
    changed = sum(1 for x, y in zip(a.decisions, b.decisions) if x != y)
    prompts = sum(1 for x, y in zip(a.steps, b.steps) if x.prompt != y.prompt)
    return {
        "diverged": True,
        "at": at,
        "decisions_changed": changed,
        "steps_after": len(a.steps) - at - 1,
        "prompts_changed": prompts,
        "prompts_changed_after": sum(1 for x, y in zip(a.steps[at + 1:], b.steps[at + 1:])
                                     if x.prompt != y.prompt),
        "text_changed": a.text != b.text,
    }


def sweep_run_length(lengths: Sequence[int] = (1, 2, 4, 8, 12, 16, 24, 32, 40),
                     size: int = 60, run_id: int = 0,
                     ent: Optional[Entropy] = None,
                     cfg: Optional[HarnessConfig] = None) -> dict:
    """Step determinism against run determinism, and the model that predicts it.

    The reference length's per-step agreement is the number anybody would sign
    off. ``p ** n`` is the prediction you get from treating the steps as
    independent coins, and it is printed next to the measured run agreement in
    every row so the comparison is a reading rather than a claim.

    The measured curve is not exponential. It is a step function, because
    :func:`reproducibility_is_a_set` is true: a run reproduces exactly when it
    contains no step that flips, so lengthening the run only matters when the
    extra steps happen to include one.
    """
    ent = ent if ent is not None else all_live()
    cfg = cfg or DEFAULT_CONFIG
    reference = RunFleet(run_id=run_id, size=size, ent=ent,
                         cfg=cfg).stats()["step_agreement"]
    rows = []
    for n in lengths:
        fleet = RunFleet(run_id=run_id, size=size, ent=ent, cfg=cfg.with_(steps=n))
        st = fleet.stats()
        rows.append({
            "steps": n,
            "step_agreement": st["step_agreement"],
            "run_agreement": st["run_agreement"],
            "independent_prediction": reference ** n,
            "distinct": st["distinct_decision_sequences"],
        })
    half = next((r["steps"] for r in rows if r["run_agreement"] < 0.5), None)
    return {
        "rows": rows,
        "reference_steps": cfg.steps,
        "reference_step_agreement": reference,
        "coin_flip_at": half,
        "independent_prediction": {r["steps"]: reference ** r["steps"] for r in rows},
        "rows_below_the_independent_prediction": sum(
            1 for r in rows if r["run_agreement"] < r["independent_prediction"] - 1e-9),
        "rows_above_the_independent_prediction": sum(
            1 for r in rows if r["run_agreement"] > r["independent_prediction"] + 1e-9),
        "the_curve_is_exponential": False,
    }


def cascade_over_the_corpus(run_ids: Sequence[int] = tuple(range(24)),
                            size: int = 40,
                            ent: Optional[Entropy] = None,
                            cfg: Optional[HarnessConfig] = None) -> dict:
    """Does one flipped decision change the next one? Measured, over every pair.

    The claim this level was built expecting: the transcript feeds itself, so a
    divergence at step *k* should drag the rest of the run with it. Every
    diverged pair in the corpus is diffed here rather than one, and the answer is
    a flat **zero** -- and it is not zero because nothing moved. Every downstream
    prompt is different, in every pair. The context changed and the decision did
    not follow, because a changed context is worth at most
    :data:`~.model.PROMPT_SENSITIVITY` on each score and the steps that survive
    are the ones whose margin was never that narrow.

    The number this replaces -- "a flipped step is a different run" -- is the
    sentence everybody writes about agent replay. It is kept here as a control
    that failed.
    """
    ent = ent if ent is not None else all_live()
    cfg = cfg or DEFAULT_CONFIG
    pairs = 0
    changed_total = 0
    multi = 0
    downstream_steps = 0
    downstream_flips = 0
    downstream_prompts_changed = 0
    first_at: list[int] = []
    text_changed = 0
    for rid in run_ids:
        fleet = RunFleet(run_id=rid, size=size, ent=ent, cfg=cfg)
        base = fleet.baseline()
        for trace in fleet.traces():
            if trace.decisions == base.decisions:
                continue
            info = cascade(base, trace)
            pairs += 1
            changed_total += info["decisions_changed"]
            multi += 1 if info["decisions_changed"] > 1 else 0
            downstream_steps += info["steps_after"]
            downstream_flips += info["decisions_changed"] - 1
            downstream_prompts_changed += info["prompts_changed_after"]
            first_at.append(info["at"])
            text_changed += 1 if info["text_changed"] else 0
    return {
        "run_ids": len(run_ids),
        "fleet": size,
        "diverged_pairs": pairs,
        "decisions_changed_total": changed_total,
        "mean_decisions_changed": changed_total / pairs if pairs else 0.0,
        "pairs_where_more_than_one_decision_changed": multi,
        "downstream_steps": downstream_steps,
        "downstream_flips": downstream_flips,
        "downstream_flip_rate": downstream_flips / downstream_steps if downstream_steps else 0.0,
        "downstream_prompts_changed": downstream_prompts_changed,
        "downstream_prompt_change_rate": (
            downstream_prompts_changed / downstream_steps if downstream_steps else 0.0),
        "mean_first_divergence": sum(first_at) / len(first_at) if first_at else 0.0,
        "every_pair_changed_its_text": text_changed == pairs,
        "the_cascade_happened": multi > 0,
    }


def reproducibility_is_a_set(run_ids: Sequence[int] = tuple(range(24)),
                             size: int = 60,
                             ent: Optional[Entropy] = None,
                             cfg: Optional[HarnessConfig] = None) -> dict:
    """THE HEADLINE. A per-step agreement of 91% describes no step in the corpus.

    Every step of every run is scored against its own fleet, and the column comes
    back bimodal: the overwhelming majority of steps agree with the baseline
    *every single time*, and the rest are not slightly unreliable, they are
    closer to coin flips. The mean of that column is the number a determinism
    dashboard prints, and there is no step anywhere near it.

    Which is why "how reproducible is this agent" is the wrong question.
    Reproducibility here is not a rate that applies to every step, it is a **set**
    of specific steps -- and the useful output of a determinism harness is that
    list, not the average.
    """
    ent = ent if ent is not None else all_live()
    cfg = cfg or DEFAULT_CONFIG
    rows: list[dict] = []
    for rid in run_ids:
        fleet = RunFleet(run_id=rid, size=size, ent=ent, cfg=cfg)
        for row in fleet.per_step():
            rows.append(dict(row, run=rid))
    perfect = [r for r in rows if r["agreement"] == 1.0]
    moving = [r for r in rows if r["agreement"] < 1.0]
    mean = sum(r["agreement"] for r in rows) / len(rows)
    near_mean = [r for r in rows if abs(r["agreement"] - mean) <= 0.01]
    return {
        "rows": rows,
        "steps": len(rows),
        "perfectly_reproducible_steps": len(perfect),
        "perfect_share": len(perfect) / len(rows),
        "steps_that_ever_flip": len(moving),
        "flipping_share": len(moving) / len(rows),
        "mean_step_agreement": mean,
        "steps_at_the_mean": len(near_mean),
        "flipping_steps_below_the_mean": sum(1 for r in moving if r["agreement"] < mean),
        "worst_step_agreement": min((r["agreement"] for r in moving), default=1.0),
        "best_flipping_step_agreement": max((r["agreement"] for r in moving), default=1.0),
        "mean_agreement_of_the_flipping_steps": (
            sum(r["agreement"] for r in moving) / len(moving) if moving else 1.0),
        "distinct_flip_rates": len({round(r["agreement"], 4) for r in moving}),
        "run_ids": len(run_ids),
        "fleet": size,
    }


def the_screening_test_you_would_build(run_ids: Sequence[int] = tuple(range(24)),
                                       size: int = 60,
                                       ent: Optional[Entropy] = None,
                                       cfg: Optional[HarnessConfig] = None) -> dict:
    """And the obvious way to find that set, scored against the set.

    If reproducibility is a set of steps, the thing to build is a detector: flag
    the decisions whose margin is inside the band nobody chose. It is the check
    a real harness can run **without** a fleet, on one pass, for free -- and it is
    the check this level is obliged to score rather than recommend.

    Both directions, the way L0, L1 and L3 do it: the steps it flags that never
    move, and the steps it clears that do.
    """
    ent = ent if ent is not None else all_live()
    cfg = cfg or DEFAULT_CONFIG
    tp = fp = tn = fn = 0
    fn_margins: list[int] = []
    for rid in run_ids:
        fleet = RunFleet(run_id=rid, size=size, ent=ent, cfg=cfg)
        for row in fleet.per_step():
            flagged = row["fragile"]
            moves = row["agreement"] < 1.0
            if flagged and moves:
                tp += 1
            elif flagged and not moves:
                fp += 1
            elif moves:
                fn += 1
                fn_margins.append(row["margin"])
            else:
                tn += 1
    total = tp + fp + tn + fn
    return {
        "steps": total,
        "flagged": tp + fp,
        "actually_move": tp + fn,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "accuracy": (tp + tn) / total if total else 0.0,
        "false_negative_margins": sorted(set(fn_margins)),
        "the_margin_the_test_uses": FRAGILE_MARGIN,
        "over_flags_by": (fp / (tp + fn)) if (tp + fn) else 0.0,
        "run_ids": len(run_ids),
        "fleet": size,
    }


__all__ = [
    "DEFAULT_STEPS",
    "DEFAULT_DOC_LIMIT",
    "STEP_STRIDE",
    "RUN_OFFSET",
    "EXTRA_FIRST_CASE",
    "HarnessConfig",
    "DEFAULT_CONFIG",
    "Decision",
    "Step",
    "Trace",
    "cases_for",
    "build_prompt",
    "make_call",
    "run",
    "record",
    "RunFleet",
    "first_divergence",
    "cascade",
    "cascade_over_the_corpus",
    "reproducibility_is_a_set",
    "the_screening_test_you_would_build",
    "sweep_run_length",
]
