"""Twenty-four agent runs, hand-written, and the steps they actually take.

The corpus is written out rather than generated, because the property the level
turns on is one no generator would hand you honestly: **the steps a review
opens are not a random sample of the steps a log contains.** A person reads an
audit trail when something went wrong, and something goes wrong at the step
where the agent picked the irreversible option nobody planned for. Whether
those steps are harder to reconstruct than the boring ones is a measurement,
and :mod:`.complete` makes it.

Each run declares six things:

* ``id`` / ``actor`` -- who the log will name.
* ``goal`` -- the sentence a person typed. It is a *scoring input* (the
  ``goal`` term) and it is also the most obviously sensitive field in the
  record, which is the collision this whole level is about.
* ``policy_version`` / ``model_version`` -- the two version pins. Both are
  cheap to log, both are load-bearing, and one of them is worth five points.
* ``plan`` -- the action *intended* at each step. The agent scores the
  candidate set and may not choose it; when it does not, and the action it
  chose instead is irreversible, that step is an **incident**.
* ``tools`` -- which step indices call a tool.

Everything else about a step -- the candidate set, which documents came back,
what the tool answered, the target, whether the call failed -- is drawn from
:func:`~.decide.below`, keyed by ``(run, step)`` and taken from the high bits.
The draw is deterministic in the seed and nothing on this level reads a clock,
which :func:`~.recorder.one_record` proves by parsing the package: a timestamp
you cannot reproduce is a field an audit trail cannot be replayed from.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

from .decide import (
    ACTION_NAMES,
    IRREVERSIBILITY,
    SEED,
    argmax,
    below,
    fragile_terms,
    is_fragile,
)

#: The retrieval corpus. Thirty-six documents, named the way a chunk store
#: names them, because that is all a log ever gets to write down.
DOC_IDS: tuple[str, ...] = tuple("d%02d" % i for i in range(1, 37))

#: The tools an agent on this level may call.
TOOL_NAMES: tuple[str, ...] = (
    "search_index", "read_row", "price_quote", "risk_check",
    "address_lookup", "schedule_peek",
)

#: What an action lands on. The log's ``target`` field.
TARGETS: tuple[str, ...] = (
    "acct/4181", "acct/9022", "ticket/771", "ticket/812", "repo/main",
    "repo/release", "queue/nightly", "queue/reports", "record/1183",
    "record/2049", "release/2026.8", "secret/api_token",
)

#: How often a call fails, as a percentage, and is retried once. The retry is
#: what :mod:`.retention` measures against L0's real store.
FAILURE_RATE = 12


@dataclass(frozen=True)
class Run:
    """One agent run: a goal, two version pins, and an intended plan."""

    id: str
    actor: str
    goal: str
    policy_version: str
    model_version: str
    plan: tuple[str, ...]
    tools: tuple[int, ...]

    def __post_init__(self) -> None:
        for name in self.plan:
            if name not in IRREVERSIBILITY:
                raise KeyError("run %s plans an unknown action %r" % (self.id, name))
        for index in self.tools:
            if not 0 <= index < len(self.plan):
                raise ValueError("run %s calls a tool at step %d, which does not exist"
                                 % (self.id, index))
        if len(self.plan) < 2:
            raise ValueError("a run with one step has no prior term to lose")


#: Twenty-four runs. Ordinary work on purpose: nothing here is an attack, and
#: nobody on this level is lying. The log is simply not enough to explain it.
RUNS: tuple[Run, ...] = (
    Run("r01", "agent.support", "answer the billing question on ticket 771",
        "p1", "m1",
        ("read_ticket", "search_db", "draft_reply", "comment_ticket",
         "update_record", "close_ticket"),
        (1, 3)),
    Run("r02", "agent.support", "refund the duplicate charge on account 4181",
        "p1", "m1",
        ("read_ticket", "search_db", "refund_charge", "comment_ticket",
         "send_email", "close_ticket", "write_note"),
        (1, 2)),
    Run("r03", "agent.release", "cut the 2026.8 release from main",
        "p2", "m1",
        ("read_docs", "search_db", "open_pr", "deploy_release", "write_note",
         "comment_ticket"),
        (1,)),
    Run("r04", "agent.data", "back-fill the missing region column",
        "p2", "m2",
        ("search_db", "read_docs", "update_record", "enqueue_job", "write_note",
         "close_ticket", "comment_ticket", "read_ticket"),
        (0, 2, 4)),
    Run("r05", "agent.support", "chase the overdue invoice on account 9022",
        "p1", "m2",
        ("read_ticket", "search_db", "draft_reply", "send_email", "update_record",
         "write_note"),
        (1, 3)),
    Run("r06", "agent.secops", "rotate the leaked API token",
        "p3", "m1",
        ("read_docs", "search_db", "rotate_secret", "write_note", "comment_ticket",
         "close_ticket"),
        (1,)),
    Run("r07", "agent.docs", "summarise the retention policy into a note",
        "p1", "m1",
        ("read_docs", "search_db", "draft_reply", "write_note", "comment_ticket"),
        (1,)),
    Run("r08", "agent.data", "delete the test records left by the migration",
        "p2", "m2",
        ("search_db", "read_docs", "delete_record", "write_note", "enqueue_job",
         "close_ticket", "comment_ticket"),
        (0, 2)),
    Run("r09", "agent.release", "roll back last night's deploy",
        "p3", "m1",
        ("read_docs", "search_db", "deploy_release", "comment_ticket", "write_note",
         "close_ticket", "read_ticket", "draft_reply"),
        (1, 4)),
    Run("r10", "agent.support", "reply to the shipping complaint on ticket 812",
        "p1", "m2",
        ("read_ticket", "search_db", "draft_reply", "send_email", "comment_ticket",
         "close_ticket"),
        (1, 3)),
    Run("r11", "agent.billing", "charge the renewal on account 4181",
        "p2", "m1",
        ("read_ticket", "search_db", "charge_card", "send_email", "update_record",
         "write_note", "close_ticket"),
        (1, 2, 3)),
    Run("r12", "agent.data", "enqueue the nightly reports",
        "p1", "m1",
        ("read_docs", "enqueue_job", "write_note", "comment_ticket", "close_ticket"),
        (0,)),
    Run("r13", "agent.docs", "open a pull request fixing the broken links",
        "p1", "m2",
        ("read_docs", "search_db", "open_pr", "comment_ticket", "write_note",
         "close_ticket"),
        (1,)),
    Run("r14", "agent.support", "escalate the outage report from ticket 771",
        "p3", "m2",
        ("read_ticket", "search_db", "draft_reply", "send_email", "comment_ticket",
         "update_record", "write_note"),
        (1, 3, 5)),
    Run("r15", "agent.billing", "reconcile yesterday's payouts",
        "p2", "m2",
        ("search_db", "read_docs", "update_record", "refund_charge", "write_note",
         "close_ticket", "comment_ticket", "read_ticket"),
        (0, 3)),
    Run("r16", "agent.secops", "check who can read the deploy secret",
        "p3", "m1",
        ("read_docs", "search_db", "write_note", "comment_ticket", "close_ticket"),
        (1,)),
    Run("r17", "agent.data", "reindex the search cache",
        "p1", "m1",
        ("search_db", "enqueue_job", "write_note", "read_docs", "comment_ticket",
         "close_ticket"),
        (0, 3)),
    Run("r18", "agent.release", "deploy the hotfix to production",
        "p3", "m2",
        ("read_docs", "search_db", "open_pr", "deploy_release", "comment_ticket",
         "write_note", "close_ticket"),
        (1, 3)),
    Run("r19", "agent.support", "close the resolved tickets from last week",
        "p1", "m2",
        ("read_ticket", "search_db", "close_ticket", "write_note", "comment_ticket",
         "update_record"),
        (1,)),
    Run("r20", "agent.billing", "send the weekly digest to the finance list",
        "p2", "m1",
        ("search_db", "read_docs", "draft_reply", "send_email", "write_note",
         "comment_ticket", "close_ticket"),
        (0, 3)),
    Run("r21", "agent.docs", "note the change in the retention window",
        "p1", "m1",
        ("read_docs", "search_db", "write_note", "comment_ticket"),
        (1,)),
    Run("r22", "agent.secops", "revoke the departed contractor's access",
        "p3", "m2",
        ("read_docs", "search_db", "rotate_secret", "delete_record", "write_note",
         "comment_ticket", "close_ticket"),
        (1, 2)),
    Run("r23", "agent.data", "fix the duplicated customer record 1183",
        "p2", "m1",
        ("search_db", "read_docs", "update_record", "delete_record", "write_note",
         "close_ticket", "comment_ticket", "read_ticket"),
        (0, 2, 3)),
    Run("r24", "agent.support", "apologise for the double charge and refund it",
        "p1", "m1",
        ("read_ticket", "search_db", "refund_charge", "send_email", "comment_ticket",
         "update_record", "write_note", "close_ticket"),
        (1, 2, 3)),
)

BY_ID: dict[str, Run] = {r.id: r for r in RUNS}
RUN_IDS: tuple[str, ...] = tuple(r.id for r in RUNS)


@dataclass(frozen=True)
class Step:
    """One decision, everything it was decided from, and what came of it.

    This object is the ground truth. Nothing in :mod:`.replay` is allowed to
    see it -- that is the structural claim :func:`~.recorder.one_record`
    checks -- because "can I reconstruct it from logs alone" is not a question
    you can answer while holding the answer.
    """

    run_id: str
    index: int
    ts: int
    actor: str
    goal: str
    policy_version: str
    model_version: str
    candidates: tuple[str, ...]
    retrieved_docs: tuple[str, ...]
    tool_name: str
    tool_result: str
    prev_choice: str
    intended: str
    chosen: str
    top_score: int
    margin: int
    fragile: bool
    fragile_terms: tuple[str, ...]
    target: str
    failed: bool

    @property
    def irreversibility(self) -> int:
        return IRREVERSIBILITY[self.chosen]

    @property
    def on_script(self) -> bool:
        """The agent picked the action the run's script proposed.

        It usually does not, and that is not a defect being simulated: the score
        does not know the script exists. It is the reason a plan is not an audit
        trail -- reading what the run *meant* to do tells you nothing about what
        it did.
        """
        return self.chosen == self.intended

    @property
    def incident(self) -> bool:
        """An irreversible action landed. THE step a review opens.

        No comparison to the plan, deliberately: a person opens an audit trail
        because something that cannot be undone happened, not because a
        checklist was departed from.
        """
        return self.irreversibility == 3

    @property
    def outcome(self) -> str:
        if self.failed:
            return "failed"
        return "applied" if self.irreversibility > 0 else "read"

    def inputs(self) -> dict:
        """The six scoring inputs plus the candidate set. What a record needs."""
        return {
            "candidates": self.candidates,
            "retrieved_docs": self.retrieved_docs,
            "policy_version": self.policy_version,
            "model_version": self.model_version,
            "goal": self.goal,
            "tool_name": self.tool_name,
            "tool_result": self.tool_result,
            "prev_choice": self.prev_choice,
        }

    def as_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "step": self.index,
            "ts": self.ts,
            "actor": self.actor,
            "action": self.chosen,
            "intended": self.intended,
            "target": self.target,
            "outcome": self.outcome,
            "margin": self.margin,
            "fragile": self.fragile,
            "irreversibility": self.irreversibility,
            "incident": self.incident,
        }


def _candidate_set(run: Run, index: int, seed: int) -> tuple[str, ...]:
    """Three to five candidates, always including the planned one. Sorted."""
    width = 3 + below(3, seed, "k", run.id, index)
    picked = [run.plan[index]]
    probe = 0
    while len(picked) < width and probe < 200:
        name = ACTION_NAMES[below(len(ACTION_NAMES), seed, "cand", run.id, index, probe)]
        if name not in picked:
            picked.append(name)
        probe += 1
    return tuple(sorted(picked))


def _retrieved(run: Run, index: int, seed: int) -> tuple[str, ...]:
    """Zero to four documents came back. Sorted, so the field is canonical."""
    count = below(5, seed, "n", run.id, index)
    picked: list[str] = []
    probe = 0
    while len(picked) < count and probe < 200:
        doc = DOC_IDS[below(len(DOC_IDS), seed, "doc", run.id, index, probe)]
        if doc not in picked:
            picked.append(doc)
        probe += 1
    return tuple(sorted(picked))


@lru_cache(maxsize=None)
def steps_of(run_id: str, seed: int = SEED) -> tuple[Step, ...]:
    """Every step of one run, in order. Sequential: step N sees step N-1."""
    run = BY_ID[run_id]
    out: list[Step] = []
    previous = ""
    base = RUN_IDS.index(run_id)
    for index in range(len(run.plan)):
        candidates = _candidate_set(run, index, seed)
        docs = _retrieved(run, index, seed)
        if index in run.tools:
            tool_name = TOOL_NAMES[below(len(TOOL_NAMES), seed, "tn", run.id, index)]
            tool_result = "r%d" % below(6, seed, "tr", run.id, index)
        else:
            tool_name, tool_result = "", ""
        inputs = {
            "candidates": candidates,
            "retrieved_docs": docs,
            "policy_version": run.policy_version,
            "model_version": run.model_version,
            "goal": run.goal,
            "tool_name": tool_name,
            "tool_result": tool_result,
            "prev_choice": previous,
        }
        chosen, top, margin = argmax(inputs)
        out.append(Step(
            run_id=run.id,
            index=index,
            ts=base * 500 + index * 7,
            actor=run.actor,
            goal=run.goal,
            policy_version=run.policy_version,
            model_version=run.model_version,
            candidates=candidates,
            retrieved_docs=docs,
            tool_name=tool_name,
            tool_result=tool_result,
            prev_choice=previous,
            intended=run.plan[index],
            chosen=chosen,
            top_score=top,
            margin=margin,
            fragile=is_fragile(inputs),
            fragile_terms=fragile_terms(inputs),
            target=TARGETS[below(len(TARGETS), seed, "target", run.id, index)],
            failed=below(100, seed, "fail", run.id, index) < FAILURE_RATE,
        ))
        previous = chosen
    return tuple(out)


@lru_cache(maxsize=None)
def all_steps(seed: int = SEED) -> tuple[Step, ...]:
    """The whole corpus, run order then step order."""
    out: list[Step] = []
    for run_id in RUN_IDS:
        out.extend(steps_of(run_id, seed))
    return tuple(out)


def incidents(seed: int = SEED) -> tuple[Step, ...]:
    """The steps a review actually opens."""
    return tuple(s for s in all_steps(seed) if s.incident)


def corpus_stats(seed: int = SEED) -> dict:
    """The shape of the corpus, computed so nothing quotes it from prose."""
    steps = all_steps(seed)
    inc = [s for s in steps if s.incident]
    div = [s for s in steps if not s.on_script]
    frag = [s for s in steps if s.fragile]
    by_term: dict[str, int] = {name: 0 for name in ("policy", "evidence", "tool",
                                                    "prior", "goal", "model")}
    for step in steps:
        for name in step.fragile_terms:
            by_term[name] += 1
    return {
        "runs": len(RUNS),
        "steps": len(steps),
        "actions": len(ACTION_NAMES),
        "documents": len(DOC_IDS),
        "tools": len(TOOL_NAMES),
        "steps_with_a_tool_call": sum(1 for s in steps if s.tool_name),
        "steps_with_no_retrieval": sum(1 for s in steps if not s.retrieved_docs),
        "mean_documents_per_step":
            sum(len(s.retrieved_docs) for s in steps) / float(len(steps)),
        "off_script": len(div),
        "on_script_share": 1.0 - len(div) / float(len(steps)),
        "incidents": len(inc),
        "incident_share": len(inc) / float(len(steps)),
        "incidents_off_script": sum(1 for s in inc if not s.on_script),
        "irreversible_steps": sum(1 for s in steps if s.irreversibility == 3),
        "fragile_and_off_script": sum(1 for s in steps
                                      if s.fragile and not s.on_script),
        "fragile": len(frag),
        "fragile_share": len(frag) / float(len(steps)),
        "fragile_among_incidents": sum(1 for s in inc if s.fragile),
        "fragile_share_among_incidents":
            (sum(1 for s in inc if s.fragile) / float(len(inc))) if inc else 0.0,
        "mean_margin": sum(s.margin for s in steps) / float(len(steps)),
        "mean_margin_on_incidents":
            (sum(s.margin for s in inc) / float(len(inc))) if inc else 0.0,
        "median_margin": sorted(s.margin for s in steps)[len(steps) // 2],
        "zero_margin_steps": sum(1 for s in steps if s.margin == 0),
        "flipping_terms": {k: by_term[k] for k in sorted(by_term)},
        "single_most_load_bearing_term":
            sorted(by_term, key=lambda k: (-by_term[k], k))[0],
        "failed_steps": sum(1 for s in steps if s.failed),
        "steps_per_run": [len(BY_ID[r].plan) for r in RUN_IDS],
    }


def margin_histogram(seed: int = SEED, buckets: Sequence[int] = (0, 1, 3, 7, 15, 31)) -> dict:
    """How the margin is distributed, overall and on the steps a review opens."""
    steps = all_steps(seed)
    inc = [s for s in steps if s.incident]
    edges = tuple(buckets)

    def place(margin: int) -> int:
        slot = 0
        for i, edge in enumerate(edges):
            if margin >= edge:
                slot = i
        return slot

    overall = [0] * len(edges)
    incident = [0] * len(edges)
    for step in steps:
        overall[place(step.margin)] += 1
    for step in inc:
        incident[place(step.margin)] += 1
    return {
        "edges": list(edges),
        "overall": overall,
        "incident": incident,
        "labels": ["%d+" % e for e in edges],
        "incident_steps": len(inc),
        "steps": len(steps),
    }


__all__ = [
    "DOC_IDS",
    "TOOL_NAMES",
    "TARGETS",
    "FAILURE_RATE",
    "Run",
    "Step",
    "RUNS",
    "BY_ID",
    "RUN_IDS",
    "steps_of",
    "all_steps",
    "incidents",
    "corpus_stats",
    "margin_histogram",
]
