"""L8 -- Incident response. BUILT.

    How fast does a wrong agent actually stop?

L7 showed that a queue's counters are denominated in deliveries while the damage
is denominated in interleavings, so the dashboard is invariant across the only
setting that decides it. Nothing in L7 stops the run.

The whole level in one sentence: **every number an incident process reports is
computed over the incidents it detected, and the setting that improves those
numbers is the setting that shrinks the set.** Measured, over 96 incidents on
one shared timeline with one on-call:

* widen the confirmation window from the harm-minimising **5 ticks to 12** and
  the fleet's harm goes **136,570 -> 225,002 (1.65x)** while the **MTTR goes
  60.89 -> 23.44, a 2.60x improvement**, falling at six of the seven steps. Of
  the nine columns an incident process publishes about itself, **six improve,
  two are already perfect and stay perfect (zero false pages, precision
  1.0000), and exactly one gets worse** -- ``mttd``, which is a detection number
  on a sweep whose entire effect is that detection stopped happening. Every
  response-time column on the board improves.
* the harm a postmortem adds up moves the **opposite way to the harm**:
  **132,811 -> 117,100** while the real total rises. The incidents that stopped
  paging stopped being incidents, and an incident nobody opened a ticket for is
  not in anybody's mean: **2 -> 34 of them, carrying 107,902**.
* the harm is **U-shaped** in the setting and the response-time metric is
  monotone in it. That is why the metric is persuasive: on the left half of the
  sweep the two agree, and everything a team learns about the setting is learned
  there. The alert threshold does the same thing on its own axis -- from its
  best value to its quietest the harm **doubles (2.00x)** and the MTTR is
  **2.01x better**.
* the finding is not resting on the modelling assumption that an ambiguous
  signal is decided more slowly. Turn that tax off entirely and it still
  inverts, because the on-call is a queue with one worker and the false pages
  were occupying it.
* **the leg the phrase "time to stop" names is 0.96% of the time to stop.** Onset
  to page is 8.56%, page to acknowledged is **63.21%**, acknowledged to decided
  is 22.39%, and the two legs anybody has a knob on are **5.83%** between them.
* the level's control is the spec's: a stop delivered by config reload. Pushed,
  it is byte-identical to the kill switch (168,541 = 168,541). At the reference
  poll interval of 8 it costs **8,508** harm, 4.81% of its own total, and at 128
  it costs 36.15%.

And then the two doors back into the series, because L8 is the last level:

* **the rollback pairs with L6.** Restoring the store the log lives in repairs
  **exactly** the damage that restoring a separate store repairs -- residual
  79,102 either way -- and destroys **9,101** records doing it, taking **387 of
  864** of L6's review questions with them. Of the 96 detected incidents, 43
  get a restore that reaches back past the onset and **not one of those 43 is
  afterwards explicable**: the cell "fully restored and still explicable" holds
  **0**, because the records that describe an incident are written inside the
  window a complete restore reverts. The 43 were caught in a mean of **2.95
  ticks** against 13.72 for the other 53. *The faster you caught it, the less
  you can say about it.*
* **the restart pairs with L0 and L7.** A kill switch leaves 465 unacknowledged
  effects. A keyed replay costs **exactly** what a drain costs (167,257), an
  unkeyed one costs 1,284 more in 240 duplicate effects nobody attributes to the
  incident, and the cheapest row on the table is leaving the agent down -- which
  permanently loses 225 effects, which is L7's control arriving one level later
  with the same trap.

Twelve modules, each measured against a control:

* :mod:`.draw` -- the shared high-bit generator, its three broken columns, and
  the ``n = 2`` coin this level actually flips.
* :mod:`.fleet` -- 96 incidents, one timeline, and the harm of doing nothing.
* :mod:`.detect` -- the monitor, the confirmation window, and the silence.
* :mod:`.respond` -- one on-call, a queue in front of them, and the end-to-end run.
* :mod:`.stop` -- four mechanisms, and :class:`~.stop.Switch` / :class:`~.stop.Ledger`,
  the one line that halts and the one line that counts.
* :mod:`.rollback` -- checkpoints, what a restore repairs and what it removes.
* :mod:`.evidence` -- L6's real questions and L6's real scorer.
* :mod:`.restart` -- L0's real store in front of L7's redelivery.
* :mod:`.switch` -- :func:`~.switch.one_switch`, which parses the package with
  :mod:`ast` and proves there is no clock in it.
* :mod:`.complete` -- every sweep. :mod:`.demo` -- all of it, printed by running
  the code.

Two controls ship, both selectable from ``config.yaml``:

* ``none`` -- no stop at all. The agent runs to the horizon and the fleet costs
  **341,599**. Every other row on the level is a fraction of that number rather
  than of an estimate.
* ``config_reload`` -- THE control named in the spec. A stop signal the agent
  notices the next time it re-reads its configuration, so the lag a poll
  interval buys is measured rather than argued.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

from .. import LevelSpec
from .complete import (
    AMBIGUITY_SLOPES,
    SELF_REPORTED,
    UNREPORTED,
    control_table,
    measure_reference,
    mechanism_table,
    sweep_ambiguity,
    sweep_confirm,
    sweep_poll,
    sweep_threshold,
    the_leg_you_can_tune,
    the_window_that_selects_its_own_evidence,
)
from .detect import (
    BLOCK_MAX,
    CONFIRM_WINDOWS,
    JITTER_MAX,
    NOISE_BLOCK,
    NOISE_CEILING,
    REFERENCE_CONFIRM,
    REFERENCE_THRESHOLD,
    THRESHOLDS,
    alert_report,
    never_paged,
    noise_at,
    readings,
    scan,
)
from .draw import SEED, below, coin, draws, mix
from .evidence import (
    FULL_SCHEMA,
    REVIEW_QUESTIONS,
    UNANSWERABLE_EVER,
    questions_answered,
    the_review_after_the_restore,
    the_three_stores,
)
from .fleet import (
    CHECKPOINT_EVERY,
    HORIZON,
    INCIDENT_COUNT,
    IRREVERSIBILITY,
    IRREVERSIBLE_AT,
    KIND_NAMES,
    KINDS,
    STAGGER,
    TENANTS,
    Incident,
    corpus,
    corpus_stats,
    no_response_truth,
)
from .respond import (
    CLEAR_AT,
    DECIDE_BASE,
    DECIDE_PER_AMBIGUITY,
    FALSE_PAGE_COST,
    REFERENCE_MECHANISM,
    REFERENCE_RESTART,
    SLO_TICKS,
    decide_lag,
    incident_rows,
    measure,
    respond,
    summarise,
    the_responder_is_a_queue_with_one_worker,
    worst_incidents,
)
from .restart import (
    l0_gate,
    replay_orphans,
    the_stop_is_not_the_end,
    the_two_by_two,
)
from .rollback import (
    ROLLBACK_MODES,
    checkpoint_before,
    repair,
    restore,
    sweep_rollback,
    the_faster_you_caught_it_the_less_you_can_say,
    the_repair_and_the_erasure,
)
from .stop import (
    DRAIN_PER_EFFECT,
    KILL_LATENCY,
    MECHANISMS,
    POLL_INTERVALS,
    REFERENCE_POLL,
    RESTART_MODES,
    Ledger,
    Switch,
    poll_wait,
    settle,
    stop_legs,
)
from .switch import one_switch

#: The four implementations, in the order the spec lists them plus the control.
USES: tuple[str, ...] = MECHANISMS

SPEC = LevelSpec(
    index=8,
    slug="incident_response",
    title="Incident response",
    question="How fast does a wrong agent actually stop?",
    teaser=(
        "Kill switch, rollback, containment -- time-to-stop measured from the "
        "onset rather than from the page, over 96 incidents and one on-call. "
        "Widen the confirmation window past its best value and the harm goes "
        "up 1.65x while the MTTR improves 2.60x, because the incidents that "
        "stopped paging stopped being incidents. The leg the phrase names is "
        "0.96% of the number."
    ),
    control=(
        "none and config_reload: no stop at all, which costs 341,599 and is "
        "the ceiling every other row is a fraction of; and a stop signal "
        "delivered by config reload, which is byte-identical to the kill "
        "switch when it is pushed and costs 36.15% of its own total at a "
        "poll interval of 128."
    ),
    built=True,
    options=("kill_switch", "drain", "config_reload", "none"),
    default="kill_switch",
)


@dataclass
class IncidentPolicy:
    """A live incident-response policy: an alert, a stop and a restore.

    Five settings, and only two of them are the ones anybody argues about. The
    two that are argued about -- which mechanism, and how fast it propagates --
    are between them **5.83%** of the time it takes to stop a wrong agent. The
    one that decides the answer is ``confirm_ticks``, which is filed under
    alerting and is never reviewed by the people who own the response.
    """

    use: str
    confirm_ticks: int
    poll_seconds: int
    rollback: str
    alert_threshold: int = REFERENCE_THRESHOLD
    on_restart: str = REFERENCE_RESTART

    @property
    def stopping(self) -> bool:
        """Whether anything ever ends an incident under this policy."""
        return self.use != "none"

    @property
    def polling(self) -> bool:
        return self.use == "config_reload" and self.poll_seconds > 0

    @property
    def effective_poll(self) -> int:
        """What the mechanism is really given. A pushed signal is a poll of 0."""
        return self.poll_seconds if self.polling else 0

    def silence(self) -> dict:
        """The incidents this alerting policy never hears about at all.

        Available before the response is measured, and the only honest place to
        start: no page means no ticket, no ticket means no postmortem, and no
        postmortem means the harm is in no mean anybody publishes.
        """
        return never_paged(self.alert_threshold, self.confirm_ticks)

    def execute(self) -> dict:
        """The whole fleet through this policy. One row of every table."""
        return measure(threshold=self.alert_threshold,
                       confirm=self.confirm_ticks, mechanism=self.use,
                       poll_seconds=self.effective_poll,
                       on_restart=self.on_restart)

    def measure(self) -> dict:
        return self.execute()

    def restore(self) -> dict:
        """What the restore repairs and what it removes, under this policy."""
        run = respond(threshold=self.alert_threshold,
                      confirm=self.confirm_ticks, mechanism=self.use,
                      poll_seconds=self.effective_poll,
                      on_restart=self.on_restart)
        return restore(self.rollback, run)

    def as_dict(self) -> dict:
        row = self.execute()
        quiet = self.silence()
        return {
            "use": self.use,
            "confirm_ticks": self.confirm_ticks,
            "poll_seconds": self.poll_seconds,
            "effective_poll": self.effective_poll,
            "rollback": self.rollback,
            "alert_threshold": self.alert_threshold,
            "on_restart": self.on_restart,
            "stopping": self.stopping,
            "polling": self.polling,
            "never_paged": quiet["never_paged"],
            "silent_harm": quiet["silent_harm"],
            "pages": row["pages"],
            "false_pages": row["false_pages"],
            "incidents_recorded": row["incidents_recorded"],
            "mttd": row["mttd"],
            "mttr": row["mttr"],
            "within_slo_share": row["within_slo_share"],
            "recorded_harm": row["recorded_harm"],
            "missed": row["missed"],
            "missed_harm": row["missed_harm"],
            "harm": row["harm"],
            "harm_share_of_ceiling": row["harm_share_of_ceiling"],
            "orphans": row["orphans"],
            "duplicates": row["duplicates"],
            "lost_effects": row["lost_effects"],
        }


def build(config: Optional[Mapping[str, Any]] = None) -> IncidentPolicy:
    """Turn the ``l8_incident_response`` block of the config into a live policy.

    Two settings are required and have **no default anywhere in the stack**:
    ``confirm_ticks`` and ``poll_seconds``.

    ``confirm_ticks`` is how many consecutive ticks the alert condition has to
    hold before anybody is paged. It is filed under alerting, it is the standard
    fix for a flapping page, and on this corpus it is the setting that decides
    the outcome: from its harm-minimising value of 5 to 12 the harm rises 1.65x
    while every response-time number improves, because the incidents it stops
    paging on stop being incidents and leave the population every one of those
    numbers is computed over. There is no defensible default for it, and the
    value that is right here is a property of how long a blip in the monitored
    signal lasts -- five ticks -- rather than of anything about the response.

    ``poll_seconds`` is how long a stop signal waits to be noticed. It is the
    knob the level's control is named after and it is required even for the
    mechanisms that ignore it, for L7's reason: a control row and an enforcing
    row have to be the same experiment. Measured, it is worth 4.81% of the harm
    at 8 and 36.15% at 128, against a time-to-stop whose largest leg is a
    responder who was busy.

    ``rollback`` is required whenever there is a stop to follow, because the
    three answers are three different decisions and none of them is a default:
    ``none`` leaves the damage, ``state`` needs a store the log is not in, and
    ``state_and_log`` is what a restore does when nobody asked where the log
    lives -- identical repair, 9,101 records destroyed, 387 of L6's review
    questions gone, and every completely-repaired incident rendered permanently
    unexplainable.

    ``alert_threshold`` and ``on_restart`` are ordinary settings with stated
    reference values, and both of them move numbers no incident process reports.
    """
    block = dict((config or {}).get("l8_incident_response", {}) or {})
    use = str(block.get("use", SPEC.default))
    if use not in USES:
        raise KeyError("l8_incident_response.use = %r; options are %s"
                       % (use, ", ".join(USES)))
    settings = dict(block.get("settings", {}) or {})

    confirm = settings.get("confirm_ticks")
    if confirm is None:
        raise KeyError(
            "l8_incident_response.settings.confirm_ticks is required -- how many "
            "consecutive ticks an alert condition must hold before anybody is "
            "paged. It looks like an alerting detail and it is the setting that "
            "decides this level: past its best value the harm rises 1.65x while "
            "every response-time number improves, because the incidents it "
            "stops paging on leave the population those numbers average over"
        )
    confirm = int(confirm)
    if confirm < 1:
        raise ValueError("a confirmation window of zero pages on nothing at all")

    poll = settings.get("poll_seconds")
    if poll is None:
        raise KeyError(
            "l8_incident_response.settings.poll_seconds is required -- how long "
            "a stop signal waits to be noticed. The controls have to state it "
            "too, or a control row and an enforcing row are two different "
            "experiments rather than two rows of one table"
        )
    poll = int(poll)
    if poll < 0:
        raise ValueError("a negative poll interval reads the flag before it is set")

    rollback = settings.get("rollback")
    if use != "none" and rollback is None:
        raise KeyError(
            "l8_incident_response.settings.rollback is required whenever there "
            "is a stop to follow -- 'none' leaves the damage, 'state' needs a "
            "store the log is not in, and 'state_and_log' repairs exactly the "
            "same damage while destroying 9,101 records and making every "
            "completely-repaired incident permanently unexplainable. There is "
            "no default that is not a decision"
        )
    rollback = str(rollback or "none")
    if rollback not in ROLLBACK_MODES:
        raise KeyError("rollback = %r; options are %s"
                       % (rollback, ", ".join(ROLLBACK_MODES)))

    threshold = int(settings.get("alert_threshold", REFERENCE_THRESHOLD))
    if threshold < 1:
        raise ValueError("a threshold of zero pages on every tick of every run")

    on_restart = str(settings.get("on_restart", REFERENCE_RESTART))
    if on_restart not in RESTART_MODES:
        raise KeyError("on_restart = %r; options are %s"
                       % (on_restart, ", ".join(RESTART_MODES)))

    return IncidentPolicy(use=use, confirm_ticks=confirm, poll_seconds=poll,
                          rollback=rollback, alert_threshold=threshold,
                          on_restart=on_restart)


__all__ = [
    "SPEC",
    "USES",
    "MECHANISMS",
    "RESTART_MODES",
    "ROLLBACK_MODES",
    "SELF_REPORTED",
    "UNREPORTED",
    "AMBIGUITY_SLOPES",
    "SEED",
    "INCIDENT_COUNT",
    "HORIZON",
    "STAGGER",
    "TENANTS",
    "KINDS",
    "KIND_NAMES",
    "IRREVERSIBILITY",
    "IRREVERSIBLE_AT",
    "CHECKPOINT_EVERY",
    "NOISE_BLOCK",
    "BLOCK_MAX",
    "JITTER_MAX",
    "NOISE_CEILING",
    "REFERENCE_THRESHOLD",
    "REFERENCE_CONFIRM",
    "REFERENCE_POLL",
    "REFERENCE_MECHANISM",
    "REFERENCE_RESTART",
    "CONFIRM_WINDOWS",
    "THRESHOLDS",
    "POLL_INTERVALS",
    "KILL_LATENCY",
    "DRAIN_PER_EFFECT",
    "FALSE_PAGE_COST",
    "DECIDE_BASE",
    "DECIDE_PER_AMBIGUITY",
    "CLEAR_AT",
    "SLO_TICKS",
    "FULL_SCHEMA",
    "REVIEW_QUESTIONS",
    "UNANSWERABLE_EVER",
    "Incident",
    "Switch",
    "Ledger",
    "IncidentPolicy",
    "build",
    "mix",
    "below",
    "draws",
    "coin",
    "corpus",
    "corpus_stats",
    "no_response_truth",
    "noise_at",
    "readings",
    "scan",
    "alert_report",
    "never_paged",
    "decide_lag",
    "respond",
    "summarise",
    "measure",
    "measure_reference",
    "incident_rows",
    "worst_incidents",
    "the_responder_is_a_queue_with_one_worker",
    "poll_wait",
    "stop_legs",
    "settle",
    "checkpoint_before",
    "repair",
    "restore",
    "sweep_rollback",
    "the_repair_and_the_erasure",
    "the_faster_you_caught_it_the_less_you_can_say",
    "questions_answered",
    "the_review_after_the_restore",
    "the_three_stores",
    "l0_gate",
    "replay_orphans",
    "the_two_by_two",
    "the_stop_is_not_the_end",
    "one_switch",
    "sweep_confirm",
    "the_window_that_selects_its_own_evidence",
    "sweep_threshold",
    "the_leg_you_can_tune",
    "sweep_poll",
    "mechanism_table",
    "sweep_ambiguity",
    "control_table",
]
