"""The four ways to stop it, and the one line that does the stopping.

A stop is not an instant. It is four legs and the industry names one of them:

``onset -> page``
    the monitor's problem. :mod:`.detect`.
``page -> acknowledged``
    the on-call was busy. :mod:`.respond`.
``acknowledged -> decided``
    somebody worked out that this is real. Slow exactly in proportion to how
    ambiguous the signal is, which is the same quantity that decided whether it
    paged at all. :mod:`.respond`.
``decided -> stopped``
    **this module.** The only leg anybody tunes, and the only leg the phrase
    "time to stop" usually means.

Four mechanisms, all selectable from ``config.yaml``:

``kill_switch``
    the default. One tick, and the agent is down. What is left behind is
    ``in_flight`` unacknowledged effects, some of which had already written --
    which is L7's dead letter and L0's replayed intent arriving at the last
    level of the series.
``drain``
    stop accepting new work, let the in-flight work finish. New harm stops at
    the same tick a kill switch would have stopped it -- nothing else starts --
    but the in-flight harmful work still completes, so it costs
    ``pending * severity`` that the kill switch does not pay at the time, and
    the run is not *resolved* until the last of it lands. That delay is in the
    MTTR and the harm it represents is not.
``config_reload``
    **THE control named in the spec.** The stop is a flag the agent notices the
    next time it re-reads its configuration. The mechanism is a kill switch
    with a poll interval bolted on, and it exists so the lag that interval buys
    is a measured number rather than an argument.
``none``
    no stop at all. The agent runs to the horizon. This is the ceiling every
    other row is a fraction of.

:class:`Switch` is the one object that can end an incident and :meth:`Switch.halt`
is the one method that does it. :class:`Ledger` is the one object that records
harm and :meth:`Ledger.charge` is the one method that adds to it.
:func:`~.switch.one_switch` parses the package and proves there is exactly one
call site on each, so no path on this level can stop an agent quietly or do
damage that the total does not include.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .fleet import HORIZON, Incident

#: The four implementations, in the order the spec lists them plus the control.
MECHANISMS: tuple[str, ...] = ("kill_switch", "drain", "config_reload", "none")

#: What happens to the unacknowledged effects a kill leaves behind.
RESTART_MODES: tuple[str, ...] = ("none", "replay", "replay_keyed")

#: How long the stop itself takes once the signal is sent, in ticks. This is
#: the number a kill-switch implementation is judged on, and the level's finding
#: is about how small a share of the total it is.
KILL_LATENCY = 1

#: How long each in-flight effect takes to finish under a drain.
DRAIN_PER_EFFECT = 2

#: The reference poll interval for the control.
REFERENCE_POLL = 8

#: The poll intervals the level sweeps. Zero means "no polling": the flag is
#: seen immediately, which is a kill switch wearing a config reload's clothes.
POLL_INTERVALS: tuple[int, ...] = (0, 1, 2, 4, 8, 16, 32, 64, 128)


@dataclass
class Switch:
    """The one thing on this level that can end an incident.

    Deliberately not a boolean on the agent. A stop that any code path can
    perform is a stop nobody can count, and every number here is denominated in
    *when the last harmful effect landed*, which only this object knows.
    """

    halted: dict = field(default_factory=dict)
    halts: int = 0
    never_halted: int = 0

    def halt(self, incident_id: str, tick: int) -> int:
        """End ``incident_id`` at local ``tick``. Returns the tick recorded."""
        self.halted[incident_id] = tick
        self.halts += 1
        return tick

    def report(self) -> dict:
        return {
            "halts": self.halts,
            "never_halted": self.never_halted,
            "halted": len(self.halted),
        }


@dataclass
class Ledger:
    """The one place harm is counted, and the reason a total means anything.

    Split three ways on purpose, because the level's whole argument is that the
    three are accounted for in different places by real organisations: harm
    before the stop lands in the incident report, harm in the tail lands in the
    same report only if somebody thought to look, and harm after the restart
    lands next week under a different ticket.
    """

    harm: int = 0
    before_stop: int = 0
    in_the_tail: int = 0
    after_restart: int = 0
    by_incident: dict = field(default_factory=dict)

    def charge(self, incident_id: str, before: int, tail: int, after: int) -> int:
        """Add one incident's harm. The only line on this level that does."""
        total = before + tail + after
        self.harm += total
        self.before_stop += before
        self.in_the_tail += tail
        self.after_restart += after
        self.by_incident[incident_id] = self.by_incident.get(incident_id, 0) + total
        return total

    def report(self) -> dict:
        return {
            "harm": self.harm,
            "before_stop": self.before_stop,
            "in_the_tail": self.in_the_tail,
            "after_restart": self.after_restart,
            "incidents_charged": len(self.by_incident),
        }


def poll_wait(mechanism: str, decided_abs: int, poll_seconds: int) -> int:
    """How long the stop signal sits before the agent notices it.

    Zero for a real kill switch: the signal is pushed. For a config reload it is
    the wait to the next poll boundary, which is between 1 and ``poll_seconds``
    ticks and is *not* on average half of it, because a decision does not arrive
    uniformly inside the interval -- it arrives when the responder finished
    thinking, and that is a number this package computed.
    """
    if mechanism != "config_reload" or poll_seconds <= 0:
        return 0
    return poll_seconds - (decided_abs % poll_seconds)


def stop_legs(incident: Incident, mechanism: str, decided_abs: Optional[int],
              poll_seconds: int) -> dict:
    """Turn a decision into a stop tick, in absolute and local ticks.

    ``decided_abs`` of ``None`` means nobody ever decided: the incident was
    never detected, or the mechanism is ``none``. Either way the agent runs to
    the horizon, which is the only honest thing to charge for it.
    """
    if mechanism == "none" or decided_abs is None:
        return {
            "decided_abs": decided_abs,
            "poll_wait": 0,
            "signal_abs": None,
            "stop_abs": incident.start + HORIZON,
            "stop_local": HORIZON,
            "resolved_abs": incident.start + HORIZON,
            "drain_ticks": 0,
            "stopped": False,
        }
    wait = poll_wait(mechanism, decided_abs, poll_seconds)
    signal_abs = decided_abs + wait
    # New harm stops here under every mechanism. What differs is what is left
    # over: a drain finishes its in-flight work, a kill abandons it.
    stop_abs = signal_abs + KILL_LATENCY
    drain_ticks = (incident.in_flight * DRAIN_PER_EFFECT
                   if mechanism == "drain" else 0)
    return {
        "decided_abs": decided_abs,
        "poll_wait": wait,
        "signal_abs": signal_abs,
        "stop_abs": stop_abs,
        "stop_local": stop_abs - incident.start,
        "resolved_abs": stop_abs + drain_ticks,
        "drain_ticks": drain_ticks,
        "stopped": True,
    }


def settle(incident: Incident, *, switch: Switch, ledger: Ledger,
           mechanism: str, decided_abs: Optional[int], poll_seconds: int,
           on_restart: str) -> dict:
    """Stop one incident, count what it cost, and say what it left behind.

    Every harm figure on this level goes through this function and through the
    single :meth:`Ledger.charge` inside it. The three components are kept apart
    because they are noticed at three different times by three different people:

    ``before``
        from onset to the tick the stop landed. The incident report's number.
    ``tail``
        under a drain, the in-flight harmful work that was allowed to finish. A
        kill switch does not pay this, and that is the *only* thing it is
        better at.
    ``after``
        under a kill, the unacknowledged effects that the queue redelivers when
        the agent comes back. ``replay`` re-runs all of them, so the ones that
        had already written are applied twice; ``replay_keyed`` puts L0's store
        in front and the duplicates disappear; ``none`` leaves the agent down
        and the pending effects are simply lost, which is the one outcome that
        costs nothing and is not free.
    """
    if mechanism not in MECHANISMS:
        raise KeyError("mechanism = %r; options are %s"
                       % (mechanism, ", ".join(MECHANISMS)))
    if on_restart not in RESTART_MODES:
        raise KeyError("on_restart = %r; options are %s"
                       % (on_restart, ", ".join(RESTART_MODES)))
    legs = stop_legs(incident, mechanism, decided_abs, poll_seconds)
    before = incident.harm_to(legs["stop_local"])
    landed = incident.already_landed()
    pending = incident.in_flight - landed

    tail = 0
    orphans = 0
    duplicates = 0
    lost = 0
    if legs["stopped"]:
        if mechanism == "drain":
            tail = pending * incident.severity
        else:
            orphans = incident.in_flight
    after = 0
    if orphans:
        if on_restart == "replay":
            duplicates = landed
            after = (pending + landed) * incident.severity
        elif on_restart == "replay_keyed":
            after = pending * incident.severity
        else:
            lost = pending
    total = ledger.charge(incident.incident_id, before, tail, after)
    if legs["stopped"]:
        switch.halt(incident.incident_id, legs["stop_local"])
    else:
        switch.never_halted += 1
    return {
        "incident_id": incident.incident_id,
        "mechanism": mechanism,
        "stopped": legs["stopped"],
        "poll_wait": legs["poll_wait"],
        "drain_ticks": legs["drain_ticks"],
        "stop_local": legs["stop_local"],
        "stop_abs": legs["stop_abs"],
        "resolved_abs": legs["resolved_abs"],
        "ticks_wrong": max(0, min(legs["stop_local"], HORIZON) - incident.onset),
        "harm": total,
        "harm_before_stop": before,
        "harm_in_the_tail": tail,
        "harm_after_restart": after,
        "orphans": orphans,
        "duplicates": duplicates,
        "lost_effects": lost,
        "in_flight": incident.in_flight,
        "already_landed": landed,
        "pending": pending,
        "unstopped_harm": incident.unstopped_harm,
        "prevented": incident.unstopped_harm - total,
    }


__all__ = [
    "MECHANISMS",
    "RESTART_MODES",
    "KILL_LATENCY",
    "DRAIN_PER_EFFECT",
    "REFERENCE_POLL",
    "POLL_INTERVALS",
    "Switch",
    "Ledger",
    "poll_wait",
    "stop_legs",
    "settle",
]
