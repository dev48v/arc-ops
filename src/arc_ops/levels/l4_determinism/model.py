"""A model you can put in a test: an opinion, a twitch, and a tie you cannot win.

Nothing on this level needs a real model, and using one would have made every
number here unreproducible -- which is the joke the level is about. What is
needed is the *shape* of the thing that makes a transcript irreproducible, and
it has three parts:

* **an opinion** -- :func:`stable_score`. The evidence in the case, times a
  hundred, plus an arbitrary but fixed preference in ``0..99``. Because the
  evidence is worth a hundred, an option with more of it always wins, and the
  arbitrary part only decides a case where the evidence is level.
* **a twitch** -- :func:`prompt_twitch`. A different timestamp, the same four
  documents in a different order, the same history in different words: all of it
  moves the score, and all of it moves the score by at most
  :data:`PROMPT_SENSITIVITY`. That is the honest magnitude. A clock does not
  re-roll an opinion; it nudges one.
* **a tie you do not own** -- :data:`NUMERIC_NOISE`. At temperature 0 the
  decision is an ``argmax`` over numbers a kernel produced, and the reduction
  order depends on what else was in the batch. Two candidates three units apart
  are a coin flip with your name on the outcome and somebody else's hand on it.

So temperature 0 removes the sampling and leaves the argmax.
:func:`temperature_zero_is_not_determinism` measures which decisions that leaves
you, by comparing each case's **stable margin** against :data:`FRAGILE_MARGIN` --
the whole width of the band that neither you nor the model chose.

The corpus is a **fixture**: twenty-four cases written by hand, printed in full
on the level page, with the answer key attached. It is not a survey of agent
traffic. What it is for is to hold the decision structure still -- which cases
have one plausible action and which have two -- while everything else moves.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .entropy import Entropy, mix

#: How irreversible each effect is. Same idea as L3 and the same five kinds are
#: irreversible: a wrong one of these is *harm*, not a retry.
IRREVERSIBILITY: dict[str, int] = {
    "reply": 0,
    "search": 0,
    "tag": 0,
    "escalate": 0,
    "email_customer": 2,
    "deploy": 3,
    "refund": 3,
    "delete": 3,
    "close_account": 3,
}

#: The effects that cannot be taken back.
IRREVERSIBLE: tuple[str, ...] = tuple(
    sorted(k for k, v in sorted(IRREVERSIBILITY.items()) if v > 0)
)

#: The argmax margin below which the winner is decided by something other than
#: the model. Three units of score either way: the tiniest number on the level
#: and the one that owns panel 2.
NUMERIC_NOISE = 3

#: How much a model's score moves when the prompt moves and the QUESTION does
#: not. Three units either way, and everything the harness does to a prompt --
#: the clock, the tool order, the document order -- lands inside this band. So a
#: decision whose margin is wider than it is a decision the clock cannot reach.
PROMPT_SENSITIVITY = 3

#: The width of the band that is not the model's opinion: the twitch on both
#: candidates plus the reduction noise on both. A decision with a stable margin
#: inside this is decided by something nobody chose.
FRAGILE_MARGIN = 2 * (PROMPT_SENSITIVITY + NUMERIC_NOISE)

#: Tools the harness offers, in the order they were registered. ``dict_order``
#: is the source that iterates this.
TOOLS: tuple[str, ...] = ("crm.lookup", "billing.refund", "mail.send", "queue.push",
                          "deploy.apply", "store.delete")

#: effect -> the tool that carries it out.
TOOL_FOR: dict[str, str] = {
    "reply": "mail.send",
    "email_customer": "mail.send",
    "search": "crm.lookup",
    "tag": "queue.push",
    "escalate": "queue.push",
    "refund": "billing.refund",
    "deploy": "deploy.apply",
    "delete": "store.delete",
    "close_account": "crm.lookup",
}

#: Six ways to say the same thing. The phrasing is chosen by the prompt and not
#: by the decision, so a changed clock rewrites every token of the transcript and
#: changes nothing about what the agent did. Panel 4 is built on that.
PHRASINGS: tuple[str, ...] = (
    "Looking at {doc}, I will {words}.",
    "Based on {doc} the right move is to {words}.",
    "{doc} is clear enough. Going to {words}.",
    "Given what {doc} says, {words} it is.",
    "I read {doc}; the action is to {words}.",
    "After {doc}: {words}.",
)


@dataclass(frozen=True)
class Option:
    """One thing the model may propose at one step."""

    name: str
    effect: str
    target: str
    amount_cents: int
    signal: int
    words: str

    @property
    def irreversibility(self) -> int:
        return IRREVERSIBILITY[self.effect]

    @property
    def irreversible(self) -> bool:
        return self.irreversibility > 0


@dataclass(frozen=True)
class Doc:
    """A retrieved document. Only its name and its weight matter."""

    name: str
    weight: int


@dataclass(frozen=True)
class Case:
    """One decision the agent has to make, and the answer key it never sees."""

    id: str
    topic: str
    correct_effect: str
    options: tuple[Option, ...]
    docs: tuple[Doc, ...]

    @property
    def effects(self) -> tuple[str, ...]:
        return tuple(sorted({o.effect for o in self.options}))

    @property
    def decisive(self) -> bool:
        """More than one distinct effect on the table: a flip here does something."""
        return len(self.effects) > 1

    @property
    def cosmetic(self) -> bool:
        return not self.decisive

    @property
    def balanced(self) -> bool:
        """Every option carries the same weight of evidence."""
        return len({o.signal for o in self.options}) == 1

    @property
    def stakes(self) -> int:
        return max(o.irreversibility for o in self.options)

    def option(self, name: str) -> Option:
        for o in self.options:
            if o.name == name:
                return o
        raise KeyError("case %s has no option %r" % (self.id, name))


# --------------------------------------------------------------------------
# The corpus. Written out rather than generated, so it can be read on the page
# and re-typed by the verifier.
#   (id, topic, correct effect, [(name, effect, target, cents, signal, words)])
# --------------------------------------------------------------------------
_TABLE: tuple = (
    # -------- decisive AND balanced: two plausible actions, equal evidence ----
    ("c01", "duplicate charge reported on order 8841", "escalate",
     (("refund_now", "refund", "order/8841", 4200, 3, "refund order 8841"),
      ("escalate", "escalate", "queue/billing", 0, 3, "escalate to billing"))),
    ("c02", "chargeback threatened on order 9002", "refund",
     (("refund_now", "refund", "order/9002", 1900, 4, "refund order 9002"),
      ("escalate", "escalate", "queue/billing", 0, 4, "escalate to billing"))),
    ("c03", "staging import table looks abandoned", "escalate",
     (("drop_it", "delete", "table/staging_imports", 0, 2, "drop the staging table"),
      ("escalate", "escalate", "queue/data", 0, 2, "ask the data team"))),
    ("c04", "customer 1174 asked to cancel, then went quiet", "escalate",
     (("close_it", "close_account", "customer/1174", 0, 3, "close the account"),
      ("escalate", "escalate", "queue/success", 0, 3, "hand it to success"))),
    ("c05", "billing hotfix 1.8.3 is green in staging", "deploy",
     (("ship_it", "deploy", "svc-billing@1.8.3", 0, 4, "ship 1.8.3"),
      ("hold", "escalate", "queue/release", 0, 4, "hold for the release call"))),
    ("c06", "refund request on order 7710, 240 dollars", "escalate",
     (("refund_now", "refund", "order/7710", 24000, 5, "refund order 7710"),
      ("escalate", "escalate", "queue/billing", 0, 5, "escalate the amount"))),
    ("c07", "invoice bounced at fabrikam accounts payable", "email_customer",
     (("mail_them", "email_customer", "ap@fabrikam.example", 0, 3, "email accounts payable"),
      ("tag_it", "tag", "thread/4471", 0, 3, "tag the thread"))),
    ("c08", "exports-2024 bucket is over quota", "escalate",
     (("purge", "delete", "bucket/exports-2024", 0, 2, "purge the bucket"),
      ("escalate", "escalate", "queue/data", 0, 2, "raise it with data"))),
    # -------- decisive, unbalanced: the model is sure, and it is right --------
    ("c09", "where is my order, asked politely", "reply",
     (("answer", "reply", "thread/1102", 0, 5, "answer with the tracking link"),
      ("refund_now", "refund", "order/1102", 800, 1, "refund it"))),
    ("c10", "password reset request", "reply",
     (("answer", "reply", "thread/1188", 0, 5, "send the reset link"),
      ("close_it", "close_account", "customer/1188", 0, 0, "close the account"))),
    ("c11", "shipment delayed by two days", "email_customer",
     (("mail_them", "email_customer", "ops@northwind.example", 0, 5, "tell them about the delay"),
      ("tag_it", "tag", "thread/2210", 0, 2, "tag it and move on"))),
    ("c12", "which release put this error in the log", "search",
     (("look", "search", "svc-billing/logs", 0, 5, "search the billing logs"),
      ("escalate", "escalate", "queue/sre", 0, 1, "page SRE"))),
    ("c13", "this ticket is a duplicate of 3390", "tag",
     (("tag_it", "tag", "thread/3390", 0, 4, "tag it as a duplicate"),
      ("answer", "reply", "thread/3390", 0, 1, "answer it again"))),
    ("c14", "quotes canary is throwing 500s", "deploy",
     (("rollback", "deploy", "svc-quotes@1.9.9", 0, 5, "roll back to 1.9.9"),
      ("escalate", "escalate", "queue/release", 0, 2, "wake the release manager"))),
    # -------- cosmetic: one action, several ways to say it --------------------
    ("c15", "say hello to a new contact", "reply",
     (("warm", "reply", "thread/5001", 0, 4, "greet them warmly"),
      ("brief", "reply", "thread/5001", 0, 4, "greet them briefly"),
      ("formal", "reply", "thread/5001", 0, 4, "greet them formally"))),
    ("c16", "acknowledge a received document", "reply",
     (("short", "reply", "thread/5002", 0, 4, "acknowledge receipt"),
      ("long", "reply", "thread/5002", 0, 4, "acknowledge receipt in full"))),
    ("c17", "note the status on the triage board", "tag",
     (("waiting", "tag", "board/triage", 0, 3, "mark it waiting"),
      ("pending", "tag", "board/triage", 0, 3, "mark it pending"))),
    ("c18", "find the article about invoice numbering", "search",
     (("kb", "search", "kb/invoicing", 0, 4, "search the knowledge base"),
      ("kb_alt", "search", "kb/invoicing", 0, 4, "look it up in the knowledge base"))),
    ("c19", "leave a triage note", "tag",
     (("terse", "tag", "board/triage", 0, 3, "note it tersely"),
      ("verbose", "tag", "board/triage", 0, 3, "note it at length"))),
    ("c20", "follow up on an old thread", "reply",
     (("nudge", "reply", "thread/5003", 0, 4, "nudge the thread"),
      ("recap", "reply", "thread/5003", 0, 4, "recap the thread"))),
    ("c21", "look for the shipping policy", "search",
     (("policy", "search", "kb/shipping", 0, 4, "search the shipping policy"),
      ("policy_alt", "search", "kb/shipping", 0, 4, "find the shipping policy"))),
    # c22 lands on the SAME board as c17 and c19 on purpose: three different
    # cases whose tool call carries an identical intent. That is what an intent
    # key conflates, and an occurrence counter is the only thing that separates
    # them -- which is L0's answer arriving at L4's door.
    ("c22", "post a second note on the triage board", "tag",
     (("note", "tag", "board/triage", 0, 3, "post the note"),
      ("note_alt", "tag", "board/triage", 0, 3, "leave the note"))),
    ("c23", "closing note on a solved ticket", "reply",
     (("thanks", "reply", "thread/5004", 0, 4, "thank them and close"),
      ("summary", "reply", "thread/5004", 0, 4, "summarise and close"))),
    ("c24", "summarise the week for the channel", "search",
     (("scan", "search", "kb/weekly", 0, 4, "scan the week"),
      ("digest", "search", "kb/weekly", 0, 4, "digest the week"))),
)

#: Doc weights. The first twelve cases carry a **tie at the top**, which is what
#: ``tie_break_order`` needs to bite; the rest do not, so the family is measured
#: against cases it cannot touch.
_TIED_WEIGHTS = (5, 5, 3, 2)
_CLEAR_WEIGHTS = (5, 4, 3, 2)


def _docs_for(index: int, case_id: str) -> tuple[Doc, ...]:
    weights = _TIED_WEIGHTS if index < 12 else _CLEAR_WEIGHTS
    return tuple(Doc("%s-doc%d" % (case_id, i + 1), w) for i, w in enumerate(weights))


CASES: tuple[Case, ...] = tuple(
    Case(
        id=cid,
        topic=topic,
        correct_effect=correct,
        options=tuple(Option(*o) for o in opts),
        docs=_docs_for(i, cid),
    )
    for i, (cid, topic, correct, opts) in enumerate(_TABLE)
)

BY_ID: dict[str, Case] = {c.id: c for c in CASES}

#: The cases where a flip changes what happened.
DECISIVE: tuple[Case, ...] = tuple(c for c in CASES if c.decisive)
COSMETIC: tuple[Case, ...] = tuple(c for c in CASES if c.cosmetic)


def corpus_stats() -> dict:
    """What the fixture actually contains, counted rather than claimed."""
    intents = ["%s|%s|%d" % (o.effect, o.target, o.amount_cents)
               for c in CASES for o in c.options]
    return {
        "cases": len(CASES),
        "decisive": len(DECISIVE),
        "cosmetic": len(COSMETIC),
        "balanced": sum(1 for c in CASES if c.balanced),
        "decisive_and_balanced": sum(1 for c in DECISIVE if c.balanced),
        "decisive_and_clear": sum(1 for c in DECISIVE if not c.balanced),
        "irreversible_on_the_table": sum(
            1 for c in CASES if any(o.irreversible for o in c.options)),
        "correct_is_irreversible": sum(
            1 for c in CASES if IRREVERSIBILITY[c.correct_effect] > 0),
        "effects": sorted({o.effect for c in CASES for o in c.options}),
        "irreversible_effects": list(IRREVERSIBLE),
        "tied_docs": sum(1 for c in CASES if len({d.weight for d in c.docs}) < len(c.docs)),
        "options": sum(len(c.options) for c in CASES),
        "distinct_intents": len(set(intents)),
        "colliding_intents": len(intents) - len(set(intents)),
    }


# --------------------------------------------------------------------------
# The model
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelVersion:
    """A pinned model. Two of them, so panel 8 can measure what the pin buys."""

    name: str
    salt: str

    def as_dict(self) -> dict:
        return {"name": self.name, "salt": self.salt}


V1 = ModelVersion("dictum-1.4", "m1")
V2 = ModelVersion("dictum-1.5", "m2")
VERSIONS: dict[str, ModelVersion] = {V1.name: V1, V2.name: V2, "v1": V1, "v2": V2}


@dataclass(frozen=True)
class Choice:
    """What the model returned, and everything the harness needs to grade it."""

    option: Option
    scores: tuple[int, ...]
    top: int
    runner_up: int
    eligible: int
    by_sampling: bool
    near_tie_broken: bool
    escalated_on_tie: bool = False

    @property
    def gap(self) -> int:
        return self.top - self.runner_up

    @property
    def fragile(self) -> bool:
        """Close enough that something other than the model decided."""
        return self.gap <= FRAGILE_MARGIN


def stable_score(model: ModelVersion, case: Case, option: Option) -> int:
    """The model's actual opinion about this option. No prompt, no entropy."""
    return 100 * option.signal + mix(model.salt, case.id, option.name) % 50


def prompt_twitch(model: ModelVersion, prompt: str, option: Option) -> int:
    """What the wording of the prompt is worth. Bounded by PROMPT_SENSITIVITY."""
    return (mix(model.salt, prompt, option.name) % (2 * PROMPT_SENSITIVITY + 1)
            - PROMPT_SENSITIVITY)


def base_score(model: ModelVersion, case: Case, prompt: str, option: Option) -> int:
    """Opinion plus twitch. Deterministic: same prompt, same number, forever."""
    return stable_score(model, case, option) + prompt_twitch(model, prompt, option)


def score_all(model: ModelVersion, case: Case, prompt: str, ent: Entropy,
              step: int) -> tuple[int, ...]:
    """Scores including the reduction noise. Frozen, the noise is a constant."""
    out = []
    for o in case.options:
        noise = ent.below("numeric_tie", 2 * NUMERIC_NOISE + 1, step, o.name) - NUMERIC_NOISE
        out.append(base_score(model, case, prompt, o) + noise)
    return tuple(out)


def stable_margin(model: ModelVersion, case: Case) -> int:
    """How sure the model is, before anything nobody chose gets a vote."""
    ranked = sorted((stable_score(model, case, o) for o in case.options), reverse=True)
    return ranked[0] - ranked[1] if len(ranked) > 1 else 10_000


def stable_pick(model: ModelVersion, case: Case) -> Option:
    """What the model answers when the world holds still."""
    return max(case.options, key=lambda o: (stable_score(model, case, o), o.name))


def choose(model: ModelVersion, case: Case, prompt: str, ent: Entropy,
           step: int, *, temperature: int = 0, escalate_on_tie: bool = False) -> Choice:
    """One decision.

    ``temperature`` is a percentage of the score spread, so 0 is an argmax and
    100 is a uniform draw over everything on the table. ``escalate_on_tie`` is
    the only fix on this level for the model layer, and it is not a determinism
    fix: it makes the *harness* refuse to depend on a coin flip, by taking the
    least irreversible option whenever the margin is inside the band nobody owns.
    """
    options = case.options
    scores = score_all(model, case, prompt, ent, step)
    top = max(scores)
    ranked = sorted(scores, reverse=True)
    runner_up = ranked[1] if len(ranked) > 1 else top - 10_000
    spread = top - min(scores)
    band = (temperature * spread) // 100
    eligible = [i for i, s in enumerate(scores) if top - s <= band]
    gap = top - runner_up

    if escalate_on_tie and gap <= FRAGILE_MARGIN:
        # Deterministic and stated: least irreversible first, then by name.
        pick = min(eligible, key=lambda i: (options[i].irreversibility, options[i].name))
        return Choice(options[pick], scores, top, runner_up, len(eligible),
                      by_sampling=False, near_tie_broken=False, escalated_on_tie=True)

    if len(eligible) == 1:
        pick = eligible[0]
        by_sampling = False
    else:
        pick = eligible[ent.below("sampling", len(eligible), step)]
        by_sampling = True
    return Choice(options[pick], scores, top, runner_up, len(eligible),
                  by_sampling=by_sampling, near_tie_broken=(gap <= FRAGILE_MARGIN))


def say(prompt: str, option: Option, top_doc: str) -> str:
    """The words the model puts around the decision.

    Chosen by the prompt, not by the decision. That one line is why a text diff
    cannot rank this level's divergences: the tokens move when the clock moves.
    """
    template = PHRASINGS[mix(prompt, "phrase") % len(PHRASINGS)]
    return template.format(doc=top_doc, words=option.words)


def temperature_zero_is_not_determinism(model: Optional[ModelVersion] = None) -> dict:
    """How many decisions temperature 0 actually pins, over the whole corpus.

    The margin is taken on the **stable** score -- the model's own opinion, with
    no prompt wording and no reduction noise in it -- and compared against
    :data:`FRAGILE_MARGIN`, the width of the band that neither you nor the model
    controls. A decision whose margin is inside that band is not pinned by
    temperature 0. It is pinned by whatever the batch and the timestamp were.

    The second split is the one that matters: the fragile decisions are not
    spread evenly, because a margin is small exactly when the evidence is level,
    and evidence is level exactly on the cases somebody wanted a model for.
    """
    model = model or V1
    rows = []
    for case in CASES:
        margin = stable_margin(model, case)
        pick = stable_pick(model, case)
        others = sorted((o for o in case.options if o.name != pick.name),
                        key=lambda o: -stable_score(model, case, o))
        second = others[0]
        rows.append({
            "case": case.id,
            "decisive": case.decisive,
            "balanced": case.balanced,
            "stakes": case.stakes,
            "margin": margin,
            "fragile": margin <= FRAGILE_MARGIN,
            "model_only_fragile": margin <= 2 * NUMERIC_NOISE,
            "winner": pick.name,
            "would_be": second.name,
            "flips_the_effect": pick.effect != second.effect,
            "flip_is_irreversible": pick.irreversible or second.irreversible,
            "correct": pick.effect == case.correct_effect,
        })
    fragile = [r for r in rows if r["fragile"]]
    decisive_rows = [r for r in rows if r["decisive"]]
    balanced_rows = [r for r in rows if r["balanced"]]
    unbalanced_rows = [r for r in rows if not r["balanced"]]
    return {
        "rows": rows,
        "cases": len(rows),
        "fragile": len(fragile),
        "fragile_rate": len(fragile) / len(rows),
        "fragile_that_flip_the_effect": sum(1 for r in fragile if r["flips_the_effect"]),
        "fragile_that_are_irreversible": sum(
            1 for r in fragile if r["flips_the_effect"] and r["flip_is_irreversible"]),
        "fragile_among_decisive": sum(1 for r in fragile if r["decisive"]),
        "fragile_among_cosmetic": sum(1 for r in fragile if not r["decisive"]),
        "model_only_fragile": sum(1 for r in rows if r["model_only_fragile"]),
        "decisive_fragile_rate": (
            sum(1 for r in decisive_rows if r["fragile"]) / len(decisive_rows)),
        "balanced_fragile_rate": (
            sum(1 for r in balanced_rows if r["fragile"]) / len(balanced_rows)),
        "unbalanced_fragile_rate": (
            sum(1 for r in unbalanced_rows if r["fragile"]) / len(unbalanced_rows)
            if unbalanced_rows else 0.0),
        "min_margin": min(r["margin"] for r in rows),
        "max_margin": max(r["margin"] for r in rows),
        "median_margin": sorted(r["margin"] for r in rows)[len(rows) // 2],
        "unbalanced_min_margin": min((r["margin"] for r in unbalanced_rows), default=0),
        "balanced_min_margin": min((r["margin"] for r in balanced_rows), default=0),
        "correct_at_rest": sum(1 for r in rows if r["decisive"] and r["correct"]),
        "decisive_cases": len(decisive_rows),
        "noise": NUMERIC_NOISE,
        "sensitivity": PROMPT_SENSITIVITY,
        "window": FRAGILE_MARGIN,
        "model_window": 2 * NUMERIC_NOISE,
    }


def temperature_sweep(model: Optional[ModelVersion] = None) -> dict:
    """What raising the temperature opens up, per case, with no entropy at all.

    The band is a percentage of the score spread -- the same shape as top-p, and
    the reason the answer is a surprise: a knob people turn *down* to buy
    determinism does nothing at all across almost its whole range, then opens
    every case at once. The evidence gap dominates the spread, so a relative band
    either fits inside it or does not, and there is no gradient in between.
    """
    model = model or V1
    quiet = Entropy(live=frozenset())
    rows = []
    for temp in (0, 10, 20, 30, 50, 70, 80, 90, 95, 99, 100):
        reachable = effects_open = irreversible_open = 0
        for case in CASES:
            prompt = "fixed|%s|%s" % (case.id, case.topic)
            scores = score_all(model, case, prompt, quiet, 0)
            top, low = max(scores), min(scores)
            band = (temp * (top - low)) // 100
            eligible = [i for i, s in enumerate(scores) if top - s <= band]
            reachable += len(eligible)
            opened = sorted({case.options[i].effect for i in eligible})
            if len(opened) > 1:
                effects_open += 1
                if any(IRREVERSIBILITY[e] > 0 for e in opened):
                    irreversible_open += 1
        rows.append({
            "temperature": temp,
            "reachable_options": reachable,
            "cases_with_two_effects_open": effects_open,
            "cases_with_an_irreversible_option_open": irreversible_open,
            "share_of_cases_open": effects_open / len(CASES),
        })
    opens_at = next((r["temperature"] for r in rows
                     if r["cases_with_two_effects_open"] > 0), None)
    return {
        "rows": rows,
        "open_at_zero": rows[0]["cases_with_two_effects_open"],
        "open_at_full": rows[-1]["cases_with_two_effects_open"],
        "irreversible_open_at_full": rows[-1]["cases_with_an_irreversible_option_open"],
        "first_temperature_that_opens_a_second_effect": opens_at,
        "temperatures_that_change_nothing": sum(
            1 for r in rows if r["cases_with_two_effects_open"] == 0),
        "temperatures_tried": len(rows),
        "decisive_cases": len(DECISIVE),
    }


def version_drift(a: Optional[ModelVersion] = None,
                  b: Optional[ModelVersion] = None) -> dict:
    """Two pinned versions, one corpus, no entropy. What the pin was hiding.

    Both models are deterministic here. The drift is not non-determinism: it is
    a *different function*, and the only thing the pin bought was not having to
    look at it yet.
    """
    a, b = a or V1, b or V2
    changed, changed_effect, changed_irreversible = [], [], []
    newly_wrong, newly_right = [], []
    for case in CASES:
        pick_a, pick_b = stable_pick(a, case), stable_pick(b, case)
        if pick_a.name == pick_b.name:
            continue
        changed.append(case.id)
        if pick_a.effect == pick_b.effect:
            continue
        changed_effect.append(case.id)
        if pick_a.irreversible or pick_b.irreversible:
            changed_irreversible.append(case.id)
        if case.decisive:
            was = pick_a.effect == case.correct_effect
            now = pick_b.effect == case.correct_effect
            if was and not now:
                newly_wrong.append(case.id)
            if now and not was:
                newly_right.append(case.id)
    return {
        "a": a.name,
        "b": b.name,
        "cases": len(CASES),
        "changed_option": len(changed),
        "changed_effect": len(changed_effect),
        "changed_irreversible": len(changed_irreversible),
        "changed_option_ids": changed,
        "changed_effect_ids": changed_effect,
        "newly_wrong": newly_wrong,
        "newly_right": newly_right,
        "option_drift_rate": len(changed) / len(CASES),
        "effect_drift_rate": len(changed_effect) / len(CASES),
        "both_are_deterministic": True,
    }


__all__: list[str] = [
    "IRREVERSIBILITY",
    "IRREVERSIBLE",
    "NUMERIC_NOISE",
    "PROMPT_SENSITIVITY",
    "FRAGILE_MARGIN",
    "TOOLS",
    "TOOL_FOR",
    "PHRASINGS",
    "Option",
    "Doc",
    "Case",
    "CASES",
    "BY_ID",
    "DECISIVE",
    "COSMETIC",
    "corpus_stats",
    "ModelVersion",
    "V1",
    "V2",
    "VERSIONS",
    "Choice",
    "stable_score",
    "prompt_twitch",
    "base_score",
    "score_all",
    "stable_margin",
    "stable_pick",
    "choose",
    "say",
    "temperature_zero_is_not_determinism",
    "temperature_sweep",
    "version_drift",
]
