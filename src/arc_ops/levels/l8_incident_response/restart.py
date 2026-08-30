"""L0's door and L7's, opened from L8: what the kill switch left behind.

A kill switch is not the end of the incident. It is the end of the *agent*, and
at the instant it fires there are ``in_flight`` effects mid-execution. Some of
them had already written. None of them acknowledged. From the queue's point of
view -- which is L7's point of view -- those are unacknowledged messages, and the
broker's job is to give them to somebody else.

So the agent comes back, the queue redelivers, and the level's last question is
whether the harm comes back with it. Three answers, and every real deployment
has picked one without noticing:

``none``
    the agent stays down. The pending effects never happen. Zero harm after the
    stop, and this is the *only* configuration on the level that permanently
    loses work -- which is L7's ``none`` control, arriving one level later with
    the same shape and the same trap.
``replay``
    the honest default. The queue redelivers everything unacknowledged, so the
    pending effects land **and the ones that had already written land a second
    time**. The duplicate harm is invisible in the incident report, because the
    incident was closed when the agent went down.
``replay_keyed``
    L0's real :class:`~..l0_idempotency.store.MemoryIdempotencyStore` in front of
    the redelivery. The already-written effects are suppressed and the pending
    ones are not, which is exactly what L0 built and exactly what a delivery
    counter cannot do.

:func:`replay_orphans` does not assert that. It claims a key for every effect at
the moment it writes, replays every unacknowledged effect through L0's store
afterwards, and **counts** the suppressions -- so "the key suppresses precisely
the effects that had landed" is a measured equality between two numbers that
were computed by different code.

Then the arithmetic that closes the series: **a kill switch with a keyed replay
costs exactly what a drain costs.** Both end up applying the pending effects and
neither applies anything twice; the drain pays at the time and under the
incident's own number, the kill pays afterwards under nobody's. And a kill
switch with an unkeyed replay costs the drain's price plus ``already_landed``
effects of duplicate harm, which is the price of the thing everybody reaches for
first.
"""

from __future__ import annotations

from typing import Callable

from ..l0_idempotency.keys import fnv1a64
from ..l0_idempotency.store import ManualClock, MemoryIdempotencyStore
from .fleet import corpus
from .respond import measure, respond
from .stop import RESTART_MODES

#: Wider than any run on this level, so nothing expires mid-measurement. The
#: dedup window is L0's subject and every cent of its cost is priced there.
WINDOW_SECONDS = 10 ** 9


def intent_key(incident_id: str, slot: int) -> str:
    """The key L0 would derive for one in-flight effect.

    A function of the intent -- which agent, which effect -- and not of the
    delivery. Two deliveries of one effect are two attempts at one intent, and a
    key that named the delivery would name nothing.
    """
    return fnv1a64("arc-ops|l8|%s|%d" % (incident_id, slot))


def l0_gate() -> Callable[[str, int], bool]:
    """A ``seen`` callable backed by L0's real store. Claims as it answers."""
    store = MemoryIdempotencyStore(WINDOW_SECONDS, clock=ManualClock())

    def seen(incident_id: str, slot: int) -> bool:
        claim = store.claim(intent_key(incident_id, slot))
        return not claim.acquired

    return seen


def replay_orphans(keyed: bool) -> dict:
    """Redeliver every effect the kill switch left unacknowledged, and count.

    The write path and the replay path use the same gate, which is the only
    honest way to run this: an effect that wrote *before* the kill claimed its
    key then, so the store already knows about it when the redelivery arrives.
    An effect that was still pending never claimed anything, so the store lets
    it through -- and it should, because it has not happened yet.
    """
    gate = l0_gate() if keyed else None
    applied = 0
    suppressed = 0
    landed_before = 0
    pending_before = 0
    for inc in corpus():
        for slot in range(inc.in_flight):
            if inc.landed(slot):
                landed_before += 1
                if gate is not None:
                    gate(inc.incident_id, slot)
            else:
                pending_before += 1
        for slot in range(inc.in_flight):
            if gate is not None and gate(inc.incident_id, slot):
                suppressed += 1
            else:
                applied += 1
    return {
        "keyed": keyed,
        "orphans": landed_before + pending_before,
        "already_landed": landed_before,
        "pending": pending_before,
        "replayed_and_applied": applied,
        "replayed_and_suppressed": suppressed,
        "duplicates": 0 if keyed else landed_before,
        "the_key_suppressed_exactly_the_landed_effects": suppressed == landed_before,
    }


def the_two_by_two() -> dict:
    """{kill switch, drain} x {replay, keyed replay}, plus staying down.

    Six rows rather than four, because "the agent stays down" is a real answer
    that nobody writes on a runbook and it is the cheapest row in the table
    until you notice what it costs.
    """
    rows = []
    for mechanism in ("kill_switch", "drain"):
        for on_restart in RESTART_MODES:
            row = measure(mechanism=mechanism, on_restart=on_restart)
            rows.append({
                "mechanism": mechanism,
                "on_restart": on_restart,
                "harm": row["harm"],
                "harm_before_stop": row["harm_before_stop"],
                "harm_in_the_tail": row["harm_in_the_tail"],
                "harm_after_restart": row["harm_after_restart"],
                "orphans": row["orphans"],
                "duplicates": row["duplicates"],
                "lost_effects": row["lost_effects"],
                "mttr": row["mttr"],
                "harm_share_of_ceiling": row["harm_share_of_ceiling"],
            })
    by_key = {(r["mechanism"], r["on_restart"]): r for r in rows}
    kill_keyed = by_key[("kill_switch", "replay_keyed")]
    kill_replay = by_key[("kill_switch", "replay")]
    kill_down = by_key[("kill_switch", "none")]
    drain_replay = by_key[("drain", "replay")]
    return {
        "rows": rows,
        "kill_keyed_harm": kill_keyed["harm"],
        "kill_replay_harm": kill_replay["harm"],
        "kill_down_harm": kill_down["harm"],
        "drain_harm": drain_replay["harm"],
        "a_keyed_kill_costs_what_a_drain_costs":
            kill_keyed["harm"] == drain_replay["harm"],
        "the_unkeyed_kill_costs_more_than_the_drain":
            kill_replay["harm"] - drain_replay["harm"],
        "duplicates_on_the_unkeyed_kill": kill_replay["duplicates"],
        "lost_effects_staying_down": kill_down["lost_effects"],
        "the_cheapest_row_loses_work": (
            kill_down["harm"] == min(r["harm"] for r in rows)
            and kill_down["lost_effects"] > 0),
        "mttr_is_identical_across_all_six":
            len({round(r["mttr"], 6) for r in rows}) == 1,
    }


def the_stop_is_not_the_end() -> dict:
    """How much of the reference run's harm arrives after the incident closed."""
    row = measure()
    run = respond()
    return {
        "harm": row["harm"],
        "harm_before_stop": row["harm_before_stop"],
        "harm_in_the_tail": row["harm_in_the_tail"],
        "harm_after_restart": row["harm_after_restart"],
        "after_share": row["harm_after_restart"] / float(row["harm"]),
        "orphans": row["orphans"],
        "duplicates": row["duplicates"],
        "incidents_leaving_orphans": sum(
            1 for o in run["outcomes"] if o["orphans"] > 0),
        "mean_orphans_per_stop": (
            sum(o["orphans"] for o in run["outcomes"])
            / float(max(1, sum(1 for o in run["outcomes"] if o["stopped"])))),
    }


__all__ = [
    "WINDOW_SECONDS",
    "intent_key",
    "l0_gate",
    "replay_orphans",
    "the_two_by_two",
    "the_stop_is_not_the_end",
]
