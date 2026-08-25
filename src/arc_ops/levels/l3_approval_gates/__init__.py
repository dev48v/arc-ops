"""L3 -- Approval gates. BUILT.

    What must never fire without a human, and where is that enforced?

The gate lives in the harness, not in the prompt. A model that is asked nicely to
stop is not a control -- and the whole level is one sentence longer than that:
**"there is an approval gate" is not one bit of information. It is eight, and the
usual implementation carries four.**

Five things are measured rather than asserted, each with a control:

* :mod:`.gate` -- one door. ``World.commit`` is called on exactly one line in the
  package, after the guard, and that is checked by parsing the file with
  :mod:`ast` rather than by saying so. Four rungs share the door and differ only
  in ``_check``. Rung 0 is the control: the rule as a string, with no branch in it.
* :mod:`.programs` -- 34 things an agent does, run against all four rungs, graded
  by a ledger the gate cannot reach. Unauthorised effects go 20 -> 15 -> 9 -> 0,
  and the nine that survive the signed, id-bound token every framework ships are
  all the same defect: the bytes that left were not the bytes anybody approved.
* :mod:`.binding` -- both directions. What an id-bound token admits, *and* what a
  content digest refuses that it should not. Which field of the digest is
  load-bearing, over seven mutations and five digest recipes. The L0 door: a retry
  and a replay are byte-identical on the wire, so a single-use token has to choose
  between losing work and duplicating effects -- unless the caller declares the
  re-send with an idempotency key, which is exactly what L0 is.
* :mod:`.ttl` -- an approval with no expiry is a standing permission nobody
  granted. A TTL is a *proxy* for "has the world moved", and it is measured against
  the thing it is a proxy for: the only expiry short enough to admit no stale
  approval refuses 95% of the work, and re-checking the fact costs one round trip
  and is exact.
* :mod:`.fatigue` -- what the gate costs the person. Approvals per hour, the share
  that get a yes without being read, and the finding the level exists for: past a
  point, widening the policy leaves every metric the gate can report unchanged and
  makes the harm worse.

Two controls ship, both selectable from ``config.yaml``:

* ``use: none`` -- no gate and no policy. The unguarded router.
* ``use: prompt_only`` -- :class:`.gate.PromptOnlyGate`, the rule as a system
  prompt. Not a straw man: it is a real policy, written the way real policies are
  written, and there is no branch in the code that reads it. It commits 20
  unauthorised irreversible effects out of 34 programs and refuses nothing,
  because there is nothing in it that could refuse.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

from .. import LevelSpec
from .effects import BY_IRREVERSIBILITY, KINDS, Effect, Shift, World, make_shift
from .fatigue import DEFAULT_ATTENTION, DEFAULT_MISS_PCT, DEFAULT_SWITCH, QUEUE_ORDERS, Reviewer
from .gate import (
    FOREVER,
    LADDER,
    REPLAY_MODES,
    Approval,
    ContentGate,
    Gate,
    HumanChannel,
    Refused,
    one_door,
    prompt_only_has_no_branch,
)
from .programs import MUST_HAVE_A_YES, PROGRAMS, ladder_table, run_ladder

SPEC = LevelSpec(
    index=3,
    slug="approval_gates",
    title="Approval gates",
    question="What must never fire without a human, and where is that enforced?",
    teaser=(
        "The gate lives in the harness, not in the prompt. One door, four rungs, and "
        "the signed token every framework ships still commits nine effects nobody "
        "read -- then what the gate costs the person who has to answer it."
    ),
    control=(
        "prompt_only and none: the rule as a system prompt with no branch behind it, "
        "and no gate at all, both running the identical 34 agent programs."
    ),
    built=True,
    options=("harness_gate", "prompt_only", "none"),
    default="harness_gate",
)

#: ``use`` values, and what each one wires up.
USES: tuple = ("harness_gate", "prompt_only", "none")

#: What the approval is bound to. ``flag`` and ``id`` are real, shipped answers and
#: they are measured rather than mocked; ``content`` is the one that reaches zero.
BINDINGS: tuple = ("flag", "id", "content")

#: bind -> rung on the ladder in :mod:`.gate`.
BIND_RUNG: dict = {"flag": 1, "id": 2, "content": 3}


@dataclass
class ApprovalPolicy:
    """A live approval policy: a scope, a binding, an expiry, and a reviewer.

    Four parts and only the first is the one people configure. ``require_human_for``
    is the setting every agent harness has, and :mod:`.fatigue` measures the way
    widening it stops helping and starts hurting -- so the other three are not
    decoration, they are the difference between a gate and a log.
    """

    use: str
    require_human_for: tuple
    bind: str
    ttl_ticks: int = FOREVER
    replay: str = "intent"
    single_use: bool = True
    attention_seconds_per_hour: int = DEFAULT_ATTENTION
    switch_seconds: int = DEFAULT_SWITCH
    queue_order: str = "arrival"
    miss_pct: int = DEFAULT_MISS_PCT

    @property
    def enforcing(self) -> bool:
        return self.use == "harness_gate"

    @property
    def rung(self) -> int:
        """Which rung of the ladder this policy actually is. Controls are rung 0."""
        return BIND_RUNG[self.bind] if self.enforcing else 0

    @property
    def gate_class(self) -> type:
        return LADDER[self.rung]

    @property
    def scope(self) -> tuple:
        """The kinds a person is asked about. ``none`` asks about nothing."""
        return () if self.use == "none" else self.require_human_for

    @property
    def expires(self) -> bool:
        return self.ttl_ticks != FOREVER

    def build_gate(self, world: Optional[World] = None,
                   human: Optional[HumanChannel] = None) -> Gate:
        """A live gate wired the way this policy says."""
        return self.gate_class(
            world or World(), human or HumanChannel(),
            require_human_for=self.scope, single_use=self.single_use, replay=self.replay,
        )

    def reviewer(self) -> Reviewer:
        return Reviewer(attention_seconds_per_hour=self.attention_seconds_per_hour,
                        switch_seconds=self.switch_seconds, order=self.queue_order)

    def ladder(self) -> list:
        """The 34-program table, run with this policy scope and expiry."""
        return ladder_table(require_human_for=self.scope, ttl_ticks=self.ttl_ticks,
                            single_use=self.single_use, replay=self.replay)

    def uncovered_kinds(self) -> tuple:
        """Irreversible kinds this policy does NOT ask anybody about.

        The honest reading of ``require_human_for``: whatever is missing from it is
        a class of action the agent takes alone, and the level grades it that way
        whatever the config claims.
        """
        return tuple(k for k in MUST_HAVE_A_YES if k not in self.scope)

    def as_dict(self) -> dict:
        return {
            "use": self.use,
            "require_human_for": list(self.require_human_for),
            "bind": self.bind,
            "rung": self.rung,
            "gate": self.gate_class.NAME,
            "binds": list(self.gate_class.BINDS),
            "ttl_ticks": self.ttl_ticks,
            "expires": self.expires,
            "replay": self.replay,
            "single_use": self.single_use,
            "enforcing": self.enforcing,
            "uncovered_kinds": list(self.uncovered_kinds()),
            "reviewer": self.reviewer().as_dict(),
        }


def build(config: Mapping[str, Any]) -> ApprovalPolicy:
    """Turn the ``l3_approval_gates`` block of the config into a live policy.

    Two settings are required and have **no default anywhere in the stack**:
    ``require_human_for`` and ``bind``.

    The first is the whole policy, and an empty list is a legal and measured answer
    -- it is the ``none`` control -- but it has to be written down, because a
    library that picks which of your actions need a person has decided on your
    behalf which ones do not. The second decides what the yes is attached to, and
    ``id`` is a legal, measured, extremely common answer that commits nine effects
    nobody read; a default would hide exactly the choice this level is about.

    ``ttl_ticks`` is required when ``use = harness_gate``, for the same reason L2
    requires ``estimate_safety`` when it enforces: an approval that never expires
    is a standing permission, ``0`` says so out loud, and the trade is measured in
    both directions in :mod:`.ttl`.

    Both controls still have to state the scope they are ignoring, so a control row
    and an enforcing row are comparable numbers rather than two experiments.
    """
    block = dict(config.get("l3_approval_gates", {}) or {})
    use = str(block.get("use", SPEC.default))
    if use not in USES:
        raise KeyError("l3_approval_gates.use = %r; options are %s" % (use, ", ".join(USES)))
    settings = dict(block.get("settings", {}) or {})

    scope = settings.get("require_human_for")
    if scope is None:
        raise KeyError(
            "l3_approval_gates.settings.require_human_for is required -- an empty "
            "list is a legal and measured answer, but this project refuses to decide "
            "which of your actions need a person. The controls need it too, so that "
            "ignoring it is measurable"
        )
    if isinstance(scope, str):
        raise TypeError("require_human_for is a list of kinds, not a string")
    scope = tuple(str(k) for k in scope)
    unknown = [k for k in scope if k not in KINDS]
    if unknown:
        raise KeyError("require_human_for names unknown kinds %s; known kinds are %s"
                       % (", ".join(unknown), ", ".join(KINDS)))

    bind = settings.get("bind")
    if bind is None:
        raise KeyError(
            "l3_approval_gates.settings.bind is required -- 'id' is a valid and "
            "measured answer (it is what almost every agent framework ships), but it "
            "has to be chosen out loud, because it decides whether the bytes that "
            "leave are the bytes somebody read"
        )
    bind = str(bind)
    if bind not in BINDINGS:
        raise KeyError("bind = %r; options are %s" % (bind, ", ".join(BINDINGS)))

    ttl = settings.get("ttl_ticks")
    if use == "harness_gate" and ttl is None:
        raise KeyError(
            "l3_approval_gates.settings.ttl_ticks is required when use = harness_gate "
            "-- 0 means the yes never expires, which is what every approval token in "
            "the wild does, and it is a standing permission that has to be granted on "
            "purpose rather than by omission"
        )
    ttl = FOREVER if ttl is None else int(ttl)
    if ttl < 0:
        raise ValueError("an approval cannot expire before it was issued")

    replay = str(settings.get("replay", "intent"))
    if replay not in REPLAY_MODES:
        raise KeyError("replay = %r; options are %s" % (replay, ", ".join(REPLAY_MODES)))

    order = str(settings.get("queue_order", "arrival"))
    if order not in QUEUE_ORDERS:
        raise KeyError("queue_order = %r; options are %s" % (order, ", ".join(QUEUE_ORDERS)))

    attention = int(settings.get("attention_seconds_per_hour", DEFAULT_ATTENTION))
    switch = int(settings.get("switch_seconds", DEFAULT_SWITCH))
    if attention < 0 or switch < 0:
        raise ValueError("attention and switch cost are seconds, not opinions")
    miss = int(settings.get("miss_pct", DEFAULT_MISS_PCT))
    if not 0 <= miss <= 100:
        raise ValueError("miss_pct is a percentage")

    return ApprovalPolicy(
        use=use,
        require_human_for=scope,
        bind=bind,
        ttl_ticks=ttl,
        replay=replay,
        single_use=bool(settings.get("single_use", True)),
        attention_seconds_per_hour=attention,
        switch_seconds=switch,
        queue_order=order,
        miss_pct=miss,
    )


__all__ = [
    "SPEC",
    "USES",
    "BINDINGS",
    "BIND_RUNG",
    "KINDS",
    "MUST_HAVE_A_YES",
    "BY_IRREVERSIBILITY",
    "PROGRAMS",
    "ApprovalPolicy",
    "build",
    "Approval",
    "ContentGate",
    "Gate",
    "HumanChannel",
    "Refused",
    "Effect",
    "World",
    "Shift",
    "make_shift",
    "one_door",
    "prompt_only_has_no_branch",
    "run_ladder",
    "ladder_table",
    "Reviewer",
]
