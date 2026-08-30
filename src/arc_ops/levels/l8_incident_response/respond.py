"""The on-call, the queue in front of them, and the end-to-end run.

There is one on-call. Ninety-six agents are live across the timeline and up to
:func:`~.fleet.corpus_stats`'s ``concurrent_peak`` of them at once, so the pages
form a queue with a single worker. That is L7 one layer up, and it has L7's
property: **the queue's own counters are denominated in pages, and a page is not
an incident.** A page that turns out to be nothing occupies the responder for
:data:`FALSE_PAGE_COST` ticks, during which a real incident that pages is doing
harm at full rate and is not being looked at.

Two lags, and they are not independent of the alerting policy:

``queue_wait``
    how long the page sat before anybody acknowledged it. Driven almost entirely
    by the *false* pages, which is why the confirmation window is a response-time
    setting as well as an alerting one.
``decide_lag``
    how long it took to be sure enough to kill production. Modelled as
    ``DECIDE_BASE + DECIDE_PER_AMBIGUITY * max(0, CLEAR_AT - loudness)``: an
    unmistakable failure is killed in four ticks and a marginal one is watched
    for a while first. This is a stated assumption, not a measurement, and it is
    the assumption the level's headline rests on -- so it is written here in one
    line where it can be argued with, and :func:`decide_lag` is swept in
    :mod:`.complete` to show what the result does when it is wrong.

The consequence is the thing to notice: ``decide_lag`` is a function of the same
``loudness`` that decides whether the incident pages at all. Raise the
confirmation window and the surviving population is louder, so **the mean
response time over the incidents that paged falls because the slow ones stopped
being incidents.** Nothing in that mean is wrong. It is a correct average over
the wrong set, and the set was chosen by the setting the mean is being used to
tune.
"""

from __future__ import annotations

from typing import Optional

from .detect import REFERENCE_CONFIRM, REFERENCE_THRESHOLD, scan
from .fleet import Incident, corpus
from .stop import (
    MECHANISMS,
    REFERENCE_POLL,
    Ledger,
    Switch,
    settle,
)

#: How long a page with nothing behind it occupies the only on-call there is.
FALSE_PAGE_COST = 6

#: The floor on deciding, for a completely unambiguous failure.
DECIDE_BASE = 4

#: At or above this loudness the failure is unmistakable and costs the floor.
CLEAR_AT = 26

#: Ticks of hesitation per unit of ambiguity below :data:`CLEAR_AT`.
DECIDE_PER_AMBIGUITY = 2

#: The reference mechanism and restart policy.
REFERENCE_MECHANISM = "kill_switch"
REFERENCE_RESTART = "replay"

#: How long a run is deemed resolved within, for the share-within-SLO column.
SLO_TICKS = 40


def decide_lag(loudness: int, per_ambiguity: int = DECIDE_PER_AMBIGUITY) -> int:
    """How long it takes to be sure enough to kill production.

    Inversely proportional to how far above the noise the failure reads. Stated,
    not measured -- and swept, because a finding that only exists at one value of
    an assumption is not a finding.
    """
    return DECIDE_BASE + per_ambiguity * max(0, CLEAR_AT - loudness)


def _events(threshold: int, confirm: int) -> list[tuple[int, int, Optional[int]]]:
    """Every page on the shared timeline, in the order the pager rings.

    ``(absolute tick, incident index, local page tick or None)``. A ``None``
    local tick marks a false page: the pager rang, the responder looked, and
    there was nothing there.
    """
    events: list[tuple[int, int, Optional[int]]] = []
    for inc in corpus():
        report = scan(inc.index, threshold, confirm)
        for local in report["false_pages"]:
            events.append((inc.start + local, inc.index, None))
        if report["page"] is not None:
            events.append((inc.start + report["page"], inc.index, report["page"]))
    events.sort()
    return events


def respond(*, threshold: int = REFERENCE_THRESHOLD,
            confirm: int = REFERENCE_CONFIRM,
            mechanism: str = REFERENCE_MECHANISM,
            poll_seconds: int = REFERENCE_POLL,
            on_restart: str = REFERENCE_RESTART,
            per_ambiguity: int = DECIDE_PER_AMBIGUITY) -> dict:
    """One complete run of the corpus under one response policy.

    Returns a per-incident outcome for every one of the ninety-six, whether it
    paged or not, so a total on this level is a total over the fleet rather than
    over the incidents that happened to be noticed.
    """
    if mechanism not in MECHANISMS:
        raise KeyError("mechanism = %r; options are %s"
                       % (mechanism, ", ".join(MECHANISMS)))
    switch = Switch()
    ledger = Ledger()
    incidents = corpus()

    decided: dict[int, int] = {}
    waits: dict[int, int] = {}
    pages: dict[int, int] = {}
    false_page_ticks: list[int] = []
    false_page_wait = 0
    free = 0
    for tick, index, local in _events(threshold, confirm):
        started = max(free, tick)
        if local is None:
            false_page_wait += started - tick
            false_page_ticks.append(tick)
            free = started + FALSE_PAGE_COST
            continue
        waits[index] = started - tick
        pages[index] = tick
        decided[index] = started + decide_lag(incidents[index].loudness, per_ambiguity)
        free = decided[index]

    outcomes = []
    for inc in incidents:
        outcome = settle(inc, switch=switch, ledger=ledger, mechanism=mechanism,
                         decided_abs=decided.get(inc.index),
                         poll_seconds=poll_seconds, on_restart=on_restart)
        outcome.update({
            "index": inc.index,
            "loudness": inc.loudness,
            "severity": inc.severity,
            "rate": inc.rate,
            "tenant": inc.tenant,
            "kind": inc.kind,
            "irreversible": inc.irreversible,
            "onset_abs": inc.onset_abs,
            "onset": inc.onset,
            "detected": inc.index in decided,
            "page_abs": pages.get(inc.index),
            "queue_wait": waits.get(inc.index),
            "decided_abs": decided.get(inc.index),
            "decide_lag": (decide_lag(inc.loudness, per_ambiguity)
                           if inc.index in decided else None),
        })
        outcomes.append(outcome)
    return {
        "threshold": threshold,
        "confirm_ticks": confirm,
        "mechanism": mechanism,
        "poll_seconds": poll_seconds,
        "on_restart": on_restart,
        "per_ambiguity": per_ambiguity,
        "outcomes": outcomes,
        "false_pages": len(false_page_ticks),
        "false_page_wait": false_page_wait,
        "ledger": ledger.report(),
        "switch": switch.report(),
    }


def summarise(run: dict) -> dict:
    """Turn one run into the row every table on this level is built from.

    Two families of column, kept deliberately adjacent:

    * the ones an incident process reports about itself -- pages, false pages,
      precision, MTTD, MTTR, the share resolved inside the SLO, and the harm
      the postmortems add up. All of them are computed over the incidents that
      paged, because that is the only population an incident process can see.
    * the ones it cannot -- the fleet's total harm, the harm of the incidents
      that never paged, and the share of the do-nothing ceiling that survived.
    """
    outcomes = run["outcomes"]
    detected = [o for o in outcomes if o["detected"]]
    missed = [o for o in outcomes if not o["detected"]]
    unstopped = sum(o["unstopped_harm"] for o in outcomes)

    def mean(values: list) -> float:
        return (sum(values) / float(len(values))) if values else 0.0

    detect_ticks = [o["page_abs"] - o["onset_abs"] for o in detected]
    resolve_ticks = [o["resolved_abs"] - o["page_abs"] for o in detected]
    total_ticks = [o["resolved_abs"] - o["onset_abs"] for o in detected]
    within = [t for t in resolve_ticks if t <= SLO_TICKS]
    harm = sum(o["harm"] for o in outcomes)
    return {
        "threshold": run["threshold"],
        "confirm_ticks": run["confirm_ticks"],
        "mechanism": run["mechanism"],
        "poll_seconds": run["poll_seconds"],
        "on_restart": run["on_restart"],
        # what the incident process reports about itself
        "pages": len(detected) + run["false_pages"],
        "false_pages": run["false_pages"],
        "precision": (len(detected) / float(len(detected) + run["false_pages"]))
                     if (len(detected) + run["false_pages"]) else 0.0,
        "incidents_recorded": len(detected),
        "mttd": mean(detect_ticks),
        "mttr": mean(resolve_ticks),
        "mean_queue_wait": mean([o["queue_wait"] for o in detected]),
        "mean_decide_lag": mean([o["decide_lag"] for o in detected]),
        "mean_poll_wait": mean([o["poll_wait"] for o in detected]),
        "within_slo": len(within),
        "within_slo_share": (len(within) / float(len(detected))) if detected else 0.0,
        "recorded_harm": sum(o["harm"] for o in detected),
        # what it cannot
        "missed": len(missed),
        "missed_harm": sum(o["harm"] for o in missed),
        "harm": harm,
        "harm_before_stop": run["ledger"]["before_stop"],
        "harm_in_the_tail": run["ledger"]["in_the_tail"],
        "harm_after_restart": run["ledger"]["after_restart"],
        "unstopped_harm": unstopped,
        "harm_share_of_ceiling": harm / float(unstopped),
        "prevented": unstopped - harm,
        "prevented_share": (unstopped - harm) / float(unstopped),
        "orphans": sum(o["orphans"] for o in outcomes),
        "duplicates": sum(o["duplicates"] for o in outcomes),
        "lost_effects": sum(o["lost_effects"] for o in outcomes),
        "halts": run["switch"]["halts"],
        "never_halted": run["switch"]["never_halted"],
        "mean_ticks_wrong": mean([o["ticks_wrong"] for o in outcomes]),
        "worst_ticks_wrong": max(o["ticks_wrong"] for o in outcomes),
        "mean_total_ticks": mean(total_ticks),
    }


def measure(**kwargs: object) -> dict:
    """One policy, one row. The signature every sweep on this level calls."""
    return summarise(respond(**kwargs))  # type: ignore[arg-type]


def reference_run() -> dict:
    """The shipped settings, as one row."""
    return measure()


def the_responder_is_a_queue_with_one_worker() -> dict:
    """How much of the response time is thinking, and how much is waiting.

    The pager's own report has one time-to-acknowledge number and it is an
    average over pages. Split it by what the page turned out to be and the
    false ones are not a nuisance any more -- they are the mechanism.
    """
    rows = []
    for confirm in (1, 2, 3, 5, 8, 12):
        run = respond(confirm=confirm)
        row = summarise(run)
        rows.append({
            "confirm_ticks": confirm,
            "false_pages": row["false_pages"],
            "responder_ticks_on_false_pages": row["false_pages"] * FALSE_PAGE_COST,
            "mean_queue_wait": row["mean_queue_wait"],
            "mean_decide_lag": row["mean_decide_lag"],
            "mttr": row["mttr"],
            "queue_share_of_mttr": (row["mean_queue_wait"] / row["mttr"]) if row["mttr"] else 0.0,
            "detected": row["incidents_recorded"],
            "harm": row["harm"],
        })
    busiest, quietest = rows[0], rows[-1]
    return {
        "rows": rows,
        "false_page_cost": FALSE_PAGE_COST,
        "queue_wait_first": busiest["mean_queue_wait"],
        "queue_wait_last": quietest["mean_queue_wait"],
        "queue_wait_collapses": busiest["mean_queue_wait"] > quietest["mean_queue_wait"],
        "decide_lag_first": busiest["mean_decide_lag"],
        "decide_lag_last": quietest["mean_decide_lag"],
        "decide_lag_falls_too": busiest["mean_decide_lag"] > quietest["mean_decide_lag"],
        "both_legs_of_mttr_improve": (busiest["mean_queue_wait"] > quietest["mean_queue_wait"]
                                      and busiest["mean_decide_lag"] > quietest["mean_decide_lag"]),
    }


def incident_rows(run: Optional[dict] = None) -> list:
    """Per-incident outcomes, sorted by id. For the tests and the page."""
    live = run or respond()
    return sorted(live["outcomes"], key=lambda o: o["incident_id"])


def worst_incidents(run: Optional[dict] = None, count: int = 10) -> list:
    """The ten most damaging incidents in a run, and whether anybody saw them."""
    rows = incident_rows(run)
    ordered = sorted(rows, key=lambda o: (-o["harm"], o["incident_id"]))
    return ordered[:count]


def _incident_by_id(incident_id: str) -> Incident:
    for inc in corpus():
        if inc.incident_id == incident_id:
            return inc
    raise KeyError(incident_id)


__all__ = [
    "FALSE_PAGE_COST",
    "DECIDE_BASE",
    "CLEAR_AT",
    "DECIDE_PER_AMBIGUITY",
    "REFERENCE_MECHANISM",
    "REFERENCE_RESTART",
    "SLO_TICKS",
    "decide_lag",
    "respond",
    "summarise",
    "measure",
    "reference_run",
    "incident_rows",
    "worst_incidents",
    "the_responder_is_a_queue_with_one_worker",
]
