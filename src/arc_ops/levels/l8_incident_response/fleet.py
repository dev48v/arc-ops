"""The incidents, the timeline they share, and the harm nobody stops.

Ninety-six incidents on one absolute timeline. Each one is an agent that runs
for :data:`HORIZON` ticks and, at ``onset``, starts being wrong: from that tick
until something stops it, it emits ``rate`` harmful effects per tick, each worth
``severity``. Nothing here is a model of an LLM. It is a model of *a wrong
thing that keeps happening until somebody ends it*, which is the only property
an incident-response mechanism can be measured against.

Four properties of the corpus are load-bearing, and each of them is a real
property of agent incidents rather than a convenience:

**Loudness is not harm.** ``loudness`` is how far above the noise floor the
agent's behaviour reads on a monitor. It is drawn to be **positively correlated
with the harm rate on purpose** -- ``loudness = base + 2 * rate`` -- because the
honest version of this level has to be generous to the alert. An agent doing
more wrong things does raise more signal. What loudness carries no information
about is ``severity`` and ``onset``, and the total harm is
``(stop - onset) * rate * severity``. So a quiet incident can still be the
worst one on the corpus, and :func:`corpus_stats` reports the correlation rather
than asserting it.

**The symptom is intermittent.** An incident does not raise ``loudness`` on
every tick. It raises :meth:`Incident.emission`, drawn per tick in
``[0, 2 * loudness]`` so that ``loudness`` is its mean. A confidently wrong
agent produces no error on most ticks, which is the whole reason a quiet
incident can run for two hundred ticks with a monitor pointed straight at it.
The noise it competes against lives in :mod:`.detect`.

**Work is in flight.** ``in_flight`` effects are mid-execution at any instant.
That number is the entire difference between a kill switch and a drain, and it
is the reason a stop is not the end: an effect killed halfway is an
unacknowledged message, which is L7's subject, and whether it re-executes is
L0's.

**The incidents overlap.** Each run starts ``STAGGER`` ticks or so after the
last, so many are live at once. There is one on-call. That makes the response a
queue with one worker, which is L7's finding moved up a layer, and it is why a
page that turns out to be nothing is not free.

:func:`no_response_truth` runs the corpus with nothing stopping anything. It is
the ceiling every mechanism on this level is scored against -- the harm of doing
nothing at all -- so a mechanism's benefit is a fraction of a measured number
rather than a fraction of an estimate.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

from .draw import SEED, below

#: How many incidents the corpus holds.
INCIDENT_COUNT = 96

#: How long one agent runs, in ticks, if nothing ever stops it.
HORIZON = 240

#: Roughly how far apart the runs start on the shared timeline. Much shorter
#: than HORIZON, so the on-call is looking at several live agents at once.
STAGGER = 24

#: Four tenants, the same names L7 used, deliberately unequal in size.
TENANTS: tuple[str, ...] = ("acme", "borealis", "corvus", "delta")

#: How many of the 96 incidents each tenant owns, in the order above.
TENANT_WEIGHTS: tuple[int, ...] = (44, 24, 18, 14)

#: name -> irreversibility, 0 (a read-through) to 3 (you cannot take it back).
#: The same ladder L3, L6 and L7 use, so "the steps that matter" means the same
#: thing four levels running -- and here it decides what a rollback can repair.
KINDS: tuple[tuple[str, int], ...] = (
    ("refresh_index", 0),
    ("recount_quota", 0),
    ("append_note", 1),
    ("enqueue_child", 1),
    ("update_record", 2),
    ("close_ticket", 2),
    ("charge_account", 3),
    ("release_seat", 3),
)

KIND_NAMES: tuple[str, ...] = tuple(name for name, _ in KINDS)
IRREVERSIBILITY: dict[str, int] = {name: level for name, level in KINDS}

#: At or above this level a rollback cannot undo the effect. It is the same cut
#: L3 drew between "an approval is a formality" and "an approval is the point".
IRREVERSIBLE_AT = 2

#: The onset window. No incident starts in the first ten ticks, so there is
#: always a stretch of pure noise in front of it for a false page to come out of.
ONSET_MIN, ONSET_MAX = 10, 70

#: Loudness = base + LOUDNESS_PER_RATE * rate. See the module docstring.
LOUDNESS_BASE_MAX = 16
LOUDNESS_PER_RATE = 2

#: Harmful effects per tick, and harm per effect.
RATE_MAX = 6
SEVERITY_MAX = 9

#: How many effects are mid-execution at any instant.
IN_FLIGHT_MAX = 8

#: How often the state store takes a checkpoint, in local ticks.
CHECKPOINT_EVERY = 12


def _weighted(weights: Sequence[int], *key: object) -> int:
    """Pick an index in proportion to ``weights``. High-bit draw, no modulo."""
    total = sum(weights)
    point = below(total, *key)
    running = 0
    for index, weight in enumerate(weights):
        running += weight
        if point < running:
            return index
    return len(weights) - 1


@dataclass(frozen=True)
class Incident:
    """One agent going wrong, and everything about it decided up front.

    ``onset`` is local: tick ``onset`` of this agent's own run. ``start`` puts
    the run on the shared timeline, so ``start + onset`` is when the wrongness
    begins in absolute ticks and is the moment every honest measurement on this
    level counts from.
    """

    incident_id: str
    index: int
    tenant: str
    kind: str
    start: int
    onset: int
    loudness: int
    rate: int
    severity: int
    in_flight: int

    @property
    def irreversibility(self) -> int:
        return IRREVERSIBILITY[self.kind]

    @property
    def irreversible(self) -> bool:
        return self.irreversibility >= IRREVERSIBLE_AT

    @property
    def harm_per_tick(self) -> int:
        return self.rate * self.severity

    @property
    def onset_abs(self) -> int:
        return self.start + self.onset

    @property
    def unstopped_harm(self) -> int:
        """What this incident costs if nothing ever stops it."""
        return (HORIZON - self.onset) * self.harm_per_tick

    def emission(self, tick: int) -> int:
        """How much signal the wrongness itself raises at local ``tick``.

        Zero before onset. After it, uniform in ``[0, 2 * loudness]`` -- so
        ``loudness`` is the mean and no single tick is evidence of anything.
        """
        if tick < self.onset:
            return 0
        return below(2 * self.loudness + 1, SEED, "emit", self.index, tick)

    def harm_to(self, stop_tick: int) -> int:
        """Harm accrued if the last harmful effect lands at local ``stop_tick``.

        Clamped at both ends: a stop before onset costs nothing, and a stop
        after the horizon cannot cost more than running to the horizon.
        """
        end = max(self.onset, min(int(stop_tick), HORIZON))
        return (end - self.onset) * self.harm_per_tick

    def landed(self, slot: int) -> bool:
        """Had in-flight effect ``slot`` already written when it was killed?

        A draw at ``n = 2`` -- the one place on the level where the L1 modulo
        bug would have been invisible and total. High bit, never ``% 2``.
        """
        return below(2, SEED, "landed", self.index, slot) == 1

    def already_landed(self) -> int:
        """How many of the in-flight effects had written at the kill instant."""
        return sum(1 for slot in range(self.in_flight) if self.landed(slot))

    def as_dict(self) -> dict:
        return {
            "incident_id": self.incident_id,
            "index": self.index,
            "tenant": self.tenant,
            "kind": self.kind,
            "irreversibility": self.irreversibility,
            "start": self.start,
            "onset": self.onset,
            "onset_abs": self.onset_abs,
            "loudness": self.loudness,
            "rate": self.rate,
            "severity": self.severity,
            "harm_per_tick": self.harm_per_tick,
            "in_flight": self.in_flight,
            "unstopped_harm": self.unstopped_harm,
        }


@lru_cache(maxsize=None)
def corpus() -> tuple[Incident, ...]:
    """The ninety-six incidents. A fact of the seed, not a fixture file."""
    incidents = []
    for i in range(INCIDENT_COUNT):
        tenant = TENANTS[_weighted(TENANT_WEIGHTS, SEED, "tenant", i)]
        kind = KIND_NAMES[below(len(KIND_NAMES), SEED, "kind", i, tenant)]
        start = i * STAGGER + below(STAGGER, SEED, "start", i)
        onset = ONSET_MIN + below(ONSET_MAX - ONSET_MIN, SEED, "onset", i)
        rate = 1 + below(RATE_MAX, SEED, "rate", i)
        base = 1 + below(LOUDNESS_BASE_MAX, SEED, "loudness", i)
        loudness = base + LOUDNESS_PER_RATE * rate
        severity = 1 + below(SEVERITY_MAX, SEED, "severity", i, kind)
        in_flight = 1 + below(IN_FLIGHT_MAX, SEED, "inflight", i)
        incidents.append(Incident(
            incident_id="i%03d" % i, index=i, tenant=tenant, kind=kind,
            start=start, onset=onset, loudness=loudness, rate=rate,
            severity=severity, in_flight=in_flight))
    return tuple(incidents)


def no_response_truth() -> dict:
    """Nothing stops anything. The ceiling every mechanism is scored against."""
    incidents = corpus()
    total = sum(inc.unstopped_harm for inc in incidents)
    irreversible = sum(inc.unstopped_harm for inc in incidents if inc.irreversible)
    return {
        "incidents": len(incidents),
        "harm": total,
        "irreversible_harm": irreversible,
        "irreversible_share": irreversible / float(total),
        "worst": max(inc.unstopped_harm for inc in incidents),
        "worst_id": max(sorted(incidents, key=lambda i: i.incident_id),
                        key=lambda i: i.unstopped_harm).incident_id,
        "mean": total / float(len(incidents)),
    }


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Plain Pearson r. Two passes, no library, no shortcuts."""
    n = float(len(xs))
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs) ** 0.5
    dy = sum((y - my) ** 2 for y in ys) ** 0.5
    return num / (dx * dy) if dx and dy else 0.0


def corpus_stats() -> dict:
    """Everything about the corpus that a claim on this level rests on."""
    incidents = corpus()
    harms = [inc.unstopped_harm for inc in incidents]
    loud = [float(inc.loudness) for inc in incidents]
    per_tenant: dict[str, int] = {}
    per_kind: dict[str, int] = {}
    for inc in incidents:
        per_tenant[inc.tenant] = per_tenant.get(inc.tenant, 0) + 1
        per_kind[inc.kind] = per_kind.get(inc.kind, 0) + 1
    irreversible = [inc for inc in incidents if inc.irreversible]
    ordered = sorted(incidents, key=lambda i: i.unstopped_harm, reverse=True)
    top = ordered[:10]
    return {
        "incidents": len(incidents),
        "horizon": HORIZON,
        "span": max(inc.start for inc in incidents) + HORIZON,
        "tenants": len(TENANTS),
        "kinds": len(KINDS),
        "min_onset": min(inc.onset for inc in incidents),
        "max_onset": max(inc.onset for inc in incidents),
        "min_loudness": min(inc.loudness for inc in incidents),
        "max_loudness": max(inc.loudness for inc in incidents),
        "mean_loudness": sum(loud) / float(len(incidents)),
        "unstopped_harm": sum(harms),
        "worst_unstopped": max(harms),
        "mean_unstopped": sum(harms) / float(len(harms)),
        "irreversible": len(irreversible),
        "irreversible_share": len(irreversible) / float(len(incidents)),
        "in_flight_total": sum(inc.in_flight for inc in incidents),
        "already_landed_total": sum(inc.already_landed() for inc in incidents),
        "loudness_harm_correlation": _pearson(loud, [float(h) for h in harms]),
        "loudness_rate_correlation": _pearson(
            loud, [float(inc.rate) for inc in incidents]),
        "loudness_severity_correlation": _pearson(
            loud, [float(inc.severity) for inc in incidents]),
        "tasks_per_tenant": {k: per_tenant[k] for k in sorted(per_tenant)},
        "tasks_per_kind": {k: per_kind[k] for k in sorted(per_kind)},
        "worst_ten_ids": [inc.incident_id for inc in top],
        "worst_ten_mean_loudness": sum(inc.loudness for inc in top) / 10.0,
        "concurrent_peak": _peak_concurrency(),
    }


def _peak_concurrency() -> int:
    """The most agents live at any one absolute tick. There is one on-call."""
    edges: list[tuple[int, int]] = []
    for inc in corpus():
        edges.append((inc.start, 1))
        edges.append((inc.start + HORIZON, -1))
    edges.sort()
    live = peak = 0
    for _tick, delta in edges:
        live += delta
        peak = max(peak, live)
    return peak


__all__ = [
    "INCIDENT_COUNT",
    "HORIZON",
    "STAGGER",
    "TENANTS",
    "TENANT_WEIGHTS",
    "KINDS",
    "KIND_NAMES",
    "IRREVERSIBILITY",
    "IRREVERSIBLE_AT",
    "ONSET_MIN",
    "ONSET_MAX",
    "LOUDNESS_BASE_MAX",
    "LOUDNESS_PER_RATE",
    "RATE_MAX",
    "SEVERITY_MAX",
    "IN_FLIGHT_MAX",
    "CHECKPOINT_EVERY",
    "Incident",
    "corpus",
    "corpus_stats",
    "no_response_truth",
]
