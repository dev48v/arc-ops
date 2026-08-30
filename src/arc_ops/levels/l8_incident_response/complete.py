"""Every sweep on L8, and the one table the level exists for.

Nothing in here narrates. Each function runs the real response model over the
real corpus and returns rows, and :mod:`.demo` prints them. A number on the
level page, a number in the README and a number in the test suite are the same
number or the build is wrong.

The headline is :func:`the_window_that_selects_its_own_evidence`. Everything
else is either the mechanism it works through (:func:`sweep_threshold`,
:func:`the_leg_you_can_tune`) or a check that the finding is not an artefact of
one assumption (:func:`sweep_ambiguity`).
"""

from __future__ import annotations

from typing import Optional

from .detect import (
    CONFIRM_WINDOWS,
    NOISE_BLOCK,
    REFERENCE_CONFIRM,
    REFERENCE_THRESHOLD,
    THRESHOLDS,
    never_paged,
)
from .fleet import no_response_truth
from .respond import (
    DECIDE_PER_AMBIGUITY,
    SLO_TICKS,
    measure,
    respond,
    summarise,
)
from .stop import KILL_LATENCY, MECHANISMS, POLL_INTERVALS, REFERENCE_POLL

#: The columns an incident process publishes about itself. Every one of them is
#: computed over the incidents that paged, and none of them is denominated in
#: harm. This tuple is the point of the level in nine strings.
SELF_REPORTED: tuple[str, ...] = (
    "pages", "false_pages", "precision", "incidents_recorded", "mttd", "mttr",
    "mean_queue_wait", "within_slo_share", "recorded_harm",
)

#: The columns it cannot publish, because they are about the incidents it never
#: opened a ticket for.
UNREPORTED: tuple[str, ...] = ("missed", "missed_harm", "harm", "harm_share_of_ceiling")

#: How ambiguous a signal has to be before a responder hesitates, swept.
AMBIGUITY_SLOPES: tuple[int, ...] = (0, 1, 2, 3, 4)


def _row(**kwargs: object) -> dict:
    row = measure(**kwargs)  # type: ignore[arg-type]
    return {k: row[k] for k in sorted(row)}


def sweep_confirm(threshold: int = REFERENCE_THRESHOLD) -> list:
    """One row per confirmation window. The level's whole argument, as a table."""
    return [_row(confirm=confirm, threshold=threshold) for confirm in CONFIRM_WINDOWS]


def the_window_that_selects_its_own_evidence(
        threshold: int = REFERENCE_THRESHOLD) -> dict:
    """THE HEADLINE. Widen the confirmation window and read both halves.

    Past the setting that minimises harm, of the nine columns in
    :data:`SELF_REPORTED` **six improve, two are already perfect and stay
    perfect, and exactly one gets worse** -- and the one that gets worse is
    ``mttd``, a *detection* number, on a sweep whose whole effect is that
    detection stopped happening. Every response-time column on the board
    improves. Meanwhile the incidents that never page rise, and with them the
    harm, and the harm is in none of the columns because an incident nobody
    opened a ticket for is not in the mean.

    The harm is **U-shaped** in this setting and the response-time metric is
    monotone in it, which is the reason the metric is convincing: on the left
    half of the sweep MTTR and harm agree, and everything a team learns about
    the setting is learned there.
    """
    rows = sweep_confirm(threshold)
    ceiling = no_response_truth()["harm"]
    best = min(rows, key=lambda r: (r["harm"], r["confirm_ticks"]))
    last = rows[-1]
    first = rows[0]
    after = [r for r in rows if r["confirm_ticks"] >= best["confirm_ticks"]]
    verdicts = {k: _direction(k, best[k], last[k]) for k in SELF_REPORTED}
    improving = [k for k in SELF_REPORTED if verdicts[k] == "better"]
    flat = [k for k in SELF_REPORTED if verdicts[k] == "flat"]
    worse = [k for k in SELF_REPORTED if verdicts[k] == "worse"]
    steps_down = sum(1 for a, b in zip(after, after[1:]) if b["mttr"] < a["mttr"])
    return {
        "threshold": threshold,
        "rows": rows,
        "ceiling": ceiling,
        "windows": len(rows),
        "best_window": best["confirm_ticks"],
        "best_harm": best["harm"],
        "best_matches_the_blip_length": best["confirm_ticks"] == NOISE_BLOCK,
        "blip_length": NOISE_BLOCK,
        "last_window": last["confirm_ticks"],
        "last_harm": last["harm"],
        "harm_multiple": last["harm"] / float(best["harm"]),
        "mttr_at_best": best["mttr"],
        "mttr_at_last": last["mttr"],
        "mttr_multiple": best["mttr"] / float(last["mttr"]),
        "mttr_steps_down": steps_down,
        "mttr_steps": len(after) - 1,
        "recorded_harm_at_best": best["recorded_harm"],
        "recorded_harm_at_last": last["recorded_harm"],
        "recorded_harm_falls_while_harm_rises":
            last["recorded_harm"] < best["recorded_harm"] and last["harm"] > best["harm"],
        "missed_at_best": best["missed"],
        "missed_at_last": last["missed"],
        "missed_harm_at_last": last["missed_harm"],
        "false_pages_first": first["false_pages"],
        "false_pages_at_best": best["false_pages"],
        "self_reported_columns": list(SELF_REPORTED),
        "self_reported_verdicts": {k: verdicts[k] for k in sorted(verdicts)},
        "self_reported_columns_that_improve": improving,
        "self_reported_columns_already_perfect": flat,
        "self_reported_columns_that_worsen": worse,
        "improved": len(improving),
        "flat": len(flat),
        "worsened": len(worse),
        "not_one_self_reported_column_that_worsens_is_a_response_time":
            all(k == "mttd" for k in worse),
        "harm_is_u_shaped": (first["harm"] > best["harm"] < last["harm"]),
        "first_harm": first["harm"],
        "within_slo_at_best": best["within_slo_share"],
        "within_slo_at_last": last["within_slo_share"],
        "slo_ticks": SLO_TICKS,
    }


def _direction(column: str, at_best: float, at_last: float) -> str:
    """Which way a dashboard would read this column moving. Three answers.

    Down is better for a count of pages, a false page, a time and a harm total
    that only covers what was recorded. Up is better for precision and for the
    share inside the SLO. ``incidents_recorded`` is checked in the direction a
    team actually reads it: fewer tickets for the same fleet reads as an
    improvement, which is precisely the reading that makes this level's finding
    invisible.

    ``flat`` is a real third answer here rather than a rounding case, because
    two of the nine columns are already perfect at the best setting -- zero
    false pages, precision 1.0000 -- and a column that is already perfect
    cannot warn you about anything.
    """
    if at_best == at_last:
        return "flat"
    if column in ("precision", "within_slo_share"):
        return "better" if at_last > at_best else "worse"
    return "better" if at_last < at_best else "worse"


def sweep_threshold(confirm: int = REFERENCE_CONFIRM) -> dict:
    """The other alerting knob, for the same reason and with the same result."""
    rows = [_row(threshold=threshold, confirm=confirm) for threshold in THRESHOLDS]
    best = min(rows, key=lambda r: (r["harm"], r["threshold"]))
    quiet = rows[-1]
    return {
        "confirm_ticks": confirm,
        "rows": rows,
        "best_threshold": best["threshold"],
        "best_harm": best["harm"],
        "quietest_threshold": quiet["threshold"],
        "quietest_harm": quiet["harm"],
        "quietest_mttr": quiet["mttr"],
        "quietest_missed": quiet["missed"],
        "harm_multiple": quiet["harm"] / float(best["harm"]),
        "mttr_multiple": (best["mttr"] / quiet["mttr"]) if quiet["mttr"] else 0.0,
        "both_knobs_do_the_same_thing":
            quiet["harm"] > best["harm"] and quiet["mttr"] < best["mttr"],
    }


def the_leg_you_can_tune(run: Optional[dict] = None) -> dict:
    """Split time-to-stop into its legs and see which one anybody controls.

    The spec for this level names its control after the poll interval, and the
    poll interval is a real lag with a real cost. It is also the smallest leg on
    the board by a wide margin, and it is the only one with a knob on it.
    """
    live = run or respond(mechanism="config_reload")
    detected = [o for o in live["outcomes"] if o["detected"]]
    legs = {
        "onset_to_page": [o["page_abs"] - o["onset_abs"] for o in detected],
        "page_to_ack": [o["queue_wait"] for o in detected],
        "ack_to_decision": [o["decide_lag"] for o in detected],
        "decision_to_signal": [o["poll_wait"] for o in detected],
        "signal_to_stopped": [KILL_LATENCY for _o in detected],
    }
    names = sorted(legs)
    totals = {name: sum(legs[name]) for name in names}
    grand = sum(totals[name] for name in names)
    rows = [{
        "leg": name,
        "total": totals[name],
        "mean": totals[name] / float(len(detected)),
        "share": totals[name] / float(grand),
        "tunable": name in ("decision_to_signal", "signal_to_stopped"),
    } for name in names]
    tunable = sum(totals[name] for name in names
                  if name in ("decision_to_signal", "signal_to_stopped"))
    biggest = max(rows, key=lambda r: r["total"])
    return {
        "mechanism": live["mechanism"],
        "poll_seconds": live["poll_seconds"],
        "detected": len(detected),
        "rows": rows,
        "total_ticks": grand,
        "tunable_ticks": tunable,
        "tunable_share": tunable / float(grand),
        "biggest_leg": biggest["leg"],
        "biggest_share": biggest["share"],
        "the_named_leg_is_the_smallest": (
            min(rows, key=lambda r: r["total"])["leg"] in
            ("decision_to_signal", "signal_to_stopped")),
    }


def sweep_poll() -> dict:
    """THE CONTROL: what a poll interval costs, measured rather than argued."""
    rows = [_row(mechanism="config_reload", poll_seconds=poll)
            for poll in POLL_INTERVALS]
    pushed = rows[0]
    reference = [r for r in rows if r["poll_seconds"] == REFERENCE_POLL][0]
    worst = rows[-1]
    kill = _row(mechanism="kill_switch")
    return {
        "rows": rows,
        "pushed_harm": pushed["harm"],
        "reference_harm": reference["harm"],
        "worst_harm": worst["harm"],
        "worst_poll": worst["poll_seconds"],
        "reference_poll": REFERENCE_POLL,
        "harm_multiple_across_the_sweep": worst["harm"] / float(pushed["harm"]),
        "reference_cost_over_pushed": reference["harm"] - pushed["harm"],
        "reference_cost_share": (reference["harm"] - pushed["harm"])
                                / float(reference["harm"]),
        "a_pushed_reload_equals_a_kill_switch": pushed["harm"] == kill["harm"],
        "kill_harm": kill["harm"],
        "worst_poll_cost_share": (worst["harm"] - pushed["harm"])
                                 / float(worst["harm"]),
        "mttr_pushed": pushed["mttr"],
        "mttr_worst": worst["mttr"],
    }


def mechanism_table() -> dict:
    """All four mechanisms at the reference alerting policy, side by side."""
    rows = [_row(mechanism=mechanism) for mechanism in MECHANISMS]
    by_use = {r["mechanism"]: r for r in rows}
    none_row = by_use["none"]
    kill = by_use["kill_switch"]
    drain = by_use["drain"]
    reload_row = by_use["config_reload"]
    return {
        "rows": rows,
        "ceiling": none_row["harm"],
        "kill_harm": kill["harm"],
        "drain_harm": drain["harm"],
        "reload_harm": reload_row["harm"],
        "kill_share_of_ceiling": kill["harm"] / float(none_row["harm"]),
        "drain_share_of_ceiling": drain["harm"] / float(none_row["harm"]),
        "kill_mttr": kill["mttr"],
        "drain_mttr": drain["mttr"],
        "reload_mttr": reload_row["mttr"],
        "mttr_ranks_the_two_stops_backwards": (
            drain["mttr"] > kill["mttr"] and drain["harm"] < kill["harm"]),
        "drain_mttr_multiple": drain["mttr"] / float(kill["mttr"]),
        "drain_harm_multiple": drain["harm"] / float(kill["harm"]),
        "the_control_stops_nothing": none_row["halts"] == 0,
        "orphans_kill": kill["orphans"],
        "orphans_drain": drain["orphans"],
        "lost_effects_drain": drain["lost_effects"],
    }


def sweep_ambiguity() -> dict:
    """Is the headline an artefact of one modelling assumption? Sweep it.

    ``per_ambiguity = 0`` removes the assumption entirely: every responder
    decides in :data:`~.respond.DECIDE_BASE` ticks no matter how murky the
    signal, so the *only* remaining link between loudness and response time is
    the queue. If the inversion survives that row it is not resting on the
    assumption.
    """
    rows = []
    for slope in AMBIGUITY_SLOPES:
        best = min((measure(confirm=confirm, per_ambiguity=slope)
                    for confirm in CONFIRM_WINDOWS),
                   key=lambda r: (r["harm"], r["confirm_ticks"]))
        last = measure(confirm=CONFIRM_WINDOWS[-1], per_ambiguity=slope)
        rows.append({
            "per_ambiguity": slope,
            "best_window": best["confirm_ticks"],
            "best_harm": best["harm"],
            "last_harm": last["harm"],
            "harm_multiple": last["harm"] / float(best["harm"]),
            "mttr_at_best": best["mttr"],
            "mttr_at_last": last["mttr"],
            "mttr_multiple": (best["mttr"] / last["mttr"]) if last["mttr"] else 0.0,
            "inverts": last["harm"] > best["harm"] and last["mttr"] < best["mttr"],
        })
    return {
        "rows": rows,
        "reference_slope": DECIDE_PER_AMBIGUITY,
        "rows_that_invert": sum(1 for r in rows if r["inverts"]),
        "inverts_with_no_ambiguity_tax": rows[0]["inverts"],
        "survives_every_slope": all(r["inverts"] for r in rows),
    }


def control_table() -> dict:
    """One row per implementation, plus the incidents nobody ever heard about."""
    rows = mechanism_table()["rows"]
    silence = never_paged()
    return {
        "rows": rows,
        "never_paged": silence["never_paged"],
        "silent_harm": silence["silent_harm"],
        "mean_loudness_silent": silence["mean_loudness_silent"],
        "mean_loudness_heard": silence["mean_loudness_heard"],
    }


def measure_reference() -> dict:
    """The shipped settings as one row, for the CLI and the tests."""
    return summarise(respond())


__all__ = [
    "SELF_REPORTED",
    "UNREPORTED",
    "AMBIGUITY_SLOPES",
    "sweep_confirm",
    "the_window_that_selects_its_own_evidence",
    "sweep_threshold",
    "the_leg_you_can_tune",
    "sweep_poll",
    "mechanism_table",
    "sweep_ambiguity",
    "control_table",
    "measure_reference",
]
