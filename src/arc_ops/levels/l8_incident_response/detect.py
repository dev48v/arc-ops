"""The monitor, the confirmation window, and the incidents that never page.

An incident-response mechanism cannot start before somebody knows. This module
is the *knowing*, and it is deliberately the most ordinary alert anybody ships:
a statistic per tick, a threshold, and a confirmation window -- **page when the
condition has held for ``confirm_ticks`` consecutive ticks**. That window is the
standard fix for a flapping alert and it is the knob this level is really about.

The noise has structure, because real noise does. A reading is a slow block
component that holds for :data:`NOISE_BLOCK` ticks plus a per-tick jitter, so a
blip lasts several ticks rather than one. A confirmation window shorter than the
blip does not remove it. That is why one tick of patience is never enough and
why the third tick is worth more than the first.

Three outcomes, and the third is the one no dashboard has:

``page``
    the condition held through the window at or after onset. This is an
    incident: it gets a number, a responder, a time-to-detect and a
    time-to-resolve, and it appears in every count anybody publishes.
``false page``
    the condition held through the window *before* onset. There is nothing
    wrong. The responder still looks, and looking costs
    :data:`~.respond.FALSE_PAGE_COST` ticks of the only on-call there is.
``silence``
    the condition never held through the window at all. The agent runs to the
    horizon doing harm. **There is no incident record, no time-to-detect and no
    postmortem**, and this is exactly the population that grows when the window
    is widened -- so the metrics computed over the incidents that *did* page
    are computed over a set the setting selected.

Nothing here is invisible by arithmetic. Every incident on the corpus *can*
cross the threshold, because the noise alone sometimes does; whether it crosses
for :data:`REFERENCE_CONFIRM` ticks running before the horizon is the whole
question, and :func:`never_paged` answers it by scanning rather than by
asserting.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

from .draw import SEED, below
from .fleet import HORIZON, Incident, corpus

#: The slow component of the noise holds for this many ticks. A blip is not one
#: tick long, which is the entire reason a confirmation window exists.
NOISE_BLOCK = 5

#: The block component, drawn once per block.
BLOCK_MAX = 20

#: The per-tick jitter on top of it.
JITTER_MAX = 8

#: The highest reading pure noise can produce. Nothing above this is noise.
NOISE_CEILING = BLOCK_MAX - 1 + JITTER_MAX - 1

#: The reference alerting policy. Both are ordinary settings and one of them
#: is the subject of this level.
REFERENCE_THRESHOLD = 24
REFERENCE_CONFIRM = 3

#: The confirmation windows the level sweeps.
CONFIRM_WINDOWS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)

#: The thresholds the level sweeps.
THRESHOLDS: tuple[int, ...] = (14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 38, 42, 46)


def noise_at(index: int, tick: int) -> int:
    """The monitor's reading with no incident behind it, at local ``tick``."""
    block = below(BLOCK_MAX, SEED, "block", index, tick // NOISE_BLOCK)
    jitter = below(JITTER_MAX, SEED, "jitter", index, tick)
    return block + jitter


@lru_cache(maxsize=None)
def readings(index: int) -> tuple[int, ...]:
    """Every reading the monitor takes on one incident, all HORIZON of them.

    Cached because the sweeps re-scan the same corpus at many thresholds and
    many windows, and the readings do not depend on either.
    """
    inc = corpus()[index]
    return tuple(noise_at(index, t) + inc.emission(t) for t in range(HORIZON))


@lru_cache(maxsize=None)
def scan(index: int, threshold: int, confirm: int) -> dict:
    """Run the monitor over one incident and report what it raised.

    The run counter resets after every page, true or false, which is what alert
    de-duplication does: one page per sustained condition, not one per tick.
    """
    if confirm < 1:
        raise ValueError("a confirmation window of zero pages on nothing at all")
    inc = corpus()[index]
    values = readings(index)
    run = 0
    false_pages: list[int] = []
    page: Optional[int] = None
    for tick, value in enumerate(values):
        if value >= threshold:
            run += 1
        else:
            run = 0
            continue
        if run < confirm:
            continue
        run = 0
        if tick >= inc.onset:
            if page is None:
                page = tick
                break
        else:
            false_pages.append(tick)
    return {
        "index": index,
        "incident_id": inc.incident_id,
        "page": page,
        "detected": page is not None,
        "detect_ticks": None if page is None else page - inc.onset,
        "false_pages": tuple(false_pages),
        "false_page_count": len(false_pages),
        "loudness": inc.loudness,
        "onset": inc.onset,
    }


def never_paged(threshold: int = REFERENCE_THRESHOLD,
                confirm: int = REFERENCE_CONFIRM) -> dict:
    """The incidents that run to the horizon with a monitor pointed at them.

    Not a population anybody can list at the time. There is no alert, so there
    is no incident, so there is no record, so there is nothing for a postmortem
    to be written about and nothing for a mean to be taken over. It is the set
    every self-reported number on this level is silently conditioned on.
    """
    silent = [inc for inc in corpus()
              if not scan(inc.index, threshold, confirm)["detected"]]
    heard = [inc for inc in corpus()
             if scan(inc.index, threshold, confirm)["detected"]]
    total = sum(inc.unstopped_harm for inc in silent)
    return {
        "threshold": threshold,
        "confirm_ticks": confirm,
        "noise_ceiling": NOISE_CEILING,
        "never_paged": len(silent),
        "silent_ids": tuple(inc.incident_id for inc in silent),
        "silent_harm": total,
        "silent_share_of_incidents": len(silent) / float(len(corpus())),
        "mean_loudness_silent": (sum(i.loudness for i in silent)
                                 / float(len(silent))) if silent else 0.0,
        "mean_loudness_heard": (sum(i.loudness for i in heard)
                                / float(len(heard))) if heard else 0.0,
        "worst_silent": max([i.unstopped_harm for i in silent], default=0),
    }


def alert_report(threshold: int = REFERENCE_THRESHOLD,
                 confirm: int = REFERENCE_CONFIRM) -> dict:
    """What the alerting policy reports about itself. Nothing else.

    This is the honest version of an alerting dashboard: pages, false pages, the
    precision everybody optimises, and the mean time to detect over **the
    incidents that paged**. The population it is computed over is decided by the
    two settings it is describing, and nothing in the report says so.
    """
    scans = [scan(inc.index, threshold, confirm) for inc in corpus()]
    detected = [s for s in scans if s["detected"]]
    false_pages = sum(s["false_page_count"] for s in scans)
    pages = len(detected) + false_pages
    detect_ticks = [s["detect_ticks"] for s in detected]
    missed = [inc for inc, s in zip(corpus(), scans) if not s["detected"]]
    return {
        "threshold": threshold,
        "confirm_ticks": confirm,
        "pages": pages,
        "real_pages": len(detected),
        "false_pages": false_pages,
        "precision": len(detected) / float(pages) if pages else 0.0,
        "detected": len(detected),
        "missed": len(missed),
        "detection_rate": len(detected) / float(len(scans)),
        "mttd": (sum(detect_ticks) / float(len(detect_ticks))) if detect_ticks else 0.0,
        "worst_detect": max(detect_ticks) if detect_ticks else 0,
        "missed_harm": sum(inc.unstopped_harm for inc in missed),
        "missed_ids": tuple(inc.incident_id for inc in missed),
        "mean_loudness_detected": (sum(s["loudness"] for s in detected)
                                   / float(len(detected))) if detected else 0.0,
        "mean_loudness_missed": (sum(inc.loudness for inc in missed)
                                 / float(len(missed))) if missed else 0.0,
    }


def the_window_selects_the_population(threshold: int = REFERENCE_THRESHOLD) -> dict:
    """Widen the confirmation window and watch who is left to be measured.

    Every column here is a number an alerting policy publishes about itself.
    Not one of them is denominated in harm, and the set they average over is
    chosen by the setting under test.
    """
    rows = []
    for confirm in CONFIRM_WINDOWS:
        row = alert_report(threshold, confirm)
        rows.append({k: row[k] for k in sorted(row)
                     if k not in ("missed_ids",)})
    first, last = rows[0], rows[-1]
    return {
        "threshold": threshold,
        "rows": rows,
        "false_pages_first": first["false_pages"],
        "false_pages_last": last["false_pages"],
        "false_pages_fall": first["false_pages"] > last["false_pages"],
        "precision_rises": last["precision"] > first["precision"],
        "detected_first": first["detected"],
        "detected_last": last["detected"],
        "missed_first": first["missed"],
        "missed_last": last["missed"],
        "missed_harm_first": first["missed_harm"],
        "missed_harm_last": last["missed_harm"],
        "loudness_of_the_survivors_rises":
            last["mean_loudness_detected"] > first["mean_loudness_detected"],
        "mean_loudness_detected_first": first["mean_loudness_detected"],
        "mean_loudness_detected_last": last["mean_loudness_detected"],
    }


def readings_stats(index: int) -> dict:
    """One incident's monitor trace, for the page and for the tests."""
    inc: Incident = corpus()[index]
    values = readings(index)
    before = values[:inc.onset]
    after = values[inc.onset:]
    return {
        "incident_id": inc.incident_id,
        "onset": inc.onset,
        "loudness": inc.loudness,
        "max_before_onset": max(before) if before else 0,
        "min_after_onset": min(after) if after else 0,
        "mean_before_onset": (sum(before) / float(len(before))) if before else 0.0,
        "mean_after_onset": (sum(after) / float(len(after))) if after else 0.0,
        "ticks_over_reference": sum(1 for v in values if v >= REFERENCE_THRESHOLD),
    }


__all__ = [
    "NOISE_BLOCK",
    "BLOCK_MAX",
    "JITTER_MAX",
    "NOISE_CEILING",
    "REFERENCE_THRESHOLD",
    "REFERENCE_CONFIRM",
    "CONFIRM_WINDOWS",
    "THRESHOLDS",
    "noise_at",
    "readings",
    "readings_stats",
    "scan",
    "never_paged",
    "alert_report",
    "the_window_selects_the_population",
]
