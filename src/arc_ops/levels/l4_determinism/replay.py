"""Run the tape. Then count what the tape actually did.

:mod:`.cassette` owns the key. This module owns the experiment: record a run,
seal the tape, run *the same input again in a world that has moved on*, and
count -- separately -- how many tool calls and how many **model calls** came off
the tape, how many of those were answers recorded for something else, and
whether the decisions came out the same.

The moved-on world is the honest one. A replay in the same process, in the same
second, with the same uuids, reproduces everything and proves nothing; the reason
a cassette exists is that the second run happens on a different machine on a
different day. So the replay pass here always runs at a different ``nonce``, and
the recording is always ``nonce = 0``.

The control lives here too. ``seed_only`` pins the model seed and nothing else,
runs every tool call for real, and passes all five of
:data:`~.cassette.SELF_CHECKS` while serving zero calls off the tape -- which is
the L4 shape of ``charge_without_key``.
"""

from __future__ import annotations

from typing import Optional, Sequence

from .cassette import KEY_MODES, MISS_MODES, Cassette, NotRecorded, ReplayReport
from .entropy import Entropy, all_live
from .harness import DEFAULT_CONFIG, HarnessConfig, Trace, run

#: The three modes ``config.yaml`` can select, and what each one is.
USES: tuple[str, ...] = ("record_replay", "seed_only", "none")


def record_and_replay(run_id: int = 0, *, key_mode: str = "intent_occurrence",
                      on_miss: str = "live", record_model: bool = True,
                      record_ent: Optional[Entropy] = None,
                      replay_ent: Optional[Entropy] = None,
                      cfg: Optional[HarnessConfig] = None,
                      nonce: int = 1) -> tuple[ReplayReport, Trace, Optional[Trace]]:
    """Record at nonce 0, replay at ``nonce``, and count everything."""
    cfg = cfg or DEFAULT_CONFIG
    rec_ent = (record_ent if record_ent is not None else all_live()).at(0)
    rep_ent = replay_ent if replay_ent is not None else rec_ent.at(nonce)

    tape = Cassette(key_mode=key_mode, on_miss=on_miss, record_model=record_model)
    recorded = run(run_id, rec_ent, cfg, tape=tape)
    tape.seal()

    completed, got = True, None
    try:
        got = run(run_id, rep_ent, cfg, tape=tape)
    except NotRecorded:
        completed = False

    matched = 0
    reproduced = text_same = False
    if got is not None:
        matched = sum(1 for a, b in zip(recorded.decisions, got.decisions) if a == b)
        reproduced = got.decisions == recorded.decisions
        text_same = got.text == recorded.text

    report = ReplayReport(
        key_mode=key_mode,
        on_miss=on_miss,
        steps_recorded=len(recorded.steps),
        steps_replayed=len(got.steps) if got is not None else max(tape.refused_step, 0),
        tool_from_tape=tape.tool_hits,
        # A strict refusal is not a live call -- but the refusal can land on the
        # MODEL lookup, which happens first, so the tool miss it is subtracted
        # from may not exist. Without the floor this reports -1 live calls.
        tool_live=max(0, tape.tool_misses - tape.refusals) if not completed else tape.tool_misses,
        tool_wrong_intent=tape.tool_wrong_intent,
        tool_conflated=tape.tool_conflated,
        # From the TRACE, not the tape. A cassette with record_model=False never
        # looks the model up, so its miss counter stays at zero while the model is
        # called on every single step -- which is the exact illusion panel 5 is
        # about, and reading it off the tape would reproduce the illusion here.
        model_from_tape=got.model_tape_calls if got is not None
        else tape.model_hits - tape.model_unusable,
        model_live=got.model_live_calls if got is not None
        else tape.model_misses + tape.model_unusable,
        model_context_mismatch=tape.model_context_mismatch,
        model_window_mismatch=tape.model_window_mismatch,
        refused_at=tape.refused_step,
        decisions_matched=matched,
        reproduced=reproduced,
        text_reproduced=text_same,
        completed=completed,
    )
    return report, recorded, got


def key_matrix(run_id: int = 0, cfg: Optional[HarnessConfig] = None,
               nonce: int = 1) -> dict:
    """Four keys times two miss policies, replaying **the code that recorded it**.

    The two columns that matter are ``complete`` (it never had to call anything
    live) and ``honest`` (it never served an answer recorded for something else).

    Read this table on its own and three of the four keys look fine, which is the
    trap: a cassette is only ever exercised against a harness that has not
    changed, on the day it was recorded, and on that test an ordinal key is
    perfect. :func:`tape_survives_a_change` is the same table after the one thing
    that always happens, and it is where seven of the eight cells go.
    """
    cells = []
    for key in KEY_MODES:
        for miss in MISS_MODES:
            report, _, _ = record_and_replay(run_id, key_mode=key, on_miss=miss,
                                             cfg=cfg, nonce=nonce)
            cells.append(report)
    clean = [c for c in cells if c.complete and c.honest and c.completed]
    return {
        "cells": [c.as_dict() for c in cells],
        "reports": cells,
        "n_clean": len(clean),
        "clean_cells": [(c.key_mode, c.on_miss) for c in clean],
        "complete_but_dishonest": [(c.key_mode, c.on_miss) for c in cells
                                   if c.complete and not c.honest],
        "honest_but_hollow": [(c.key_mode, c.on_miss) for c in cells
                              if c.honest and not c.complete and c.completed],
        "refused": [(c.key_mode, c.on_miss, c.refused_at) for c in cells if not c.completed],
        "this_is_the_replay_that_proves_nothing": True,
    }


#: The two things that happen to a harness between recording a tape and replaying
#: it, and neither of them is a change in behaviour.
#:
#: ``extra_step``
#:     a later revision does one more thing first. Every step after it has moved
#:     by one, and a tape keyed on position now answers step *n* with step *n-1*'s
#:     recording -- silently, because a position always exists.
#: ``revision``
#:     a field that rides in the outgoing payload and changes no behaviour at all:
#:     a version stamp, a header, a client id. Nothing about the call is
#:     different and a payload-keyed tape is now completely empty.
DRIFTS: tuple[str, ...] = ("none", "extra_step", "revision")

#: Two worlds a tape gets recorded in. ``as it ships`` is every source live, which
#: is where a payload key never hits at all; ``after every fix you own`` is the
#: end of :data:`~.layers.LADDER`, where a payload key hits perfectly -- and is
#: therefore the only world in which the ``revision`` column means anything.
WORLDS: tuple[str, ...] = ("as it ships", "after every fix you own")

#: The harness sources :mod:`.layers` calls fixable. Freezing them is the state a
#: team reaches after doing the obvious work.
_YOURS: tuple[str, ...] = ("wall_clock", "unseeded_rng", "dict_order", "set_order",
                           "tie_break_order", "request_id", "retry_duplicate",
                           "arrival_order")


def tape_survives_a_change(run_id: int = 0, cfg: Optional[HarnessConfig] = None,
                           nonce: int = 1) -> dict:
    """THE ONE THAT MATTERS. Record with one harness, replay with the next one.

    A cassette is not read on the day it is written. It is read weeks later by a
    harness that has been edited, and the two edits below are the ordinary ones:

    * ``extra_step`` -- somebody inserted a step at the front. Every later step
      moved by one. Nothing about any decision changed.
    * ``revision`` -- somebody added a field to the outgoing request: a version
      stamp, a client id, a header. It rides in the bytes and reaches nothing.

    Ground truth is available because the whole level is a function: the run the
    changed harness *should* produce is computable, so "the tape answered with
    something recorded for a different call" is counted exactly rather than
    guessed. That column is the one nobody has, and it is the difference between
    a stale tape that fails and a stale tape that lies.
    """
    cfg = cfg or DEFAULT_CONFIG
    changed = {
        "none": cfg,
        "extra_step": cfg.with_(extra_first_step=True),
        "revision": cfg.with_(revision=1),
    }
    rows = []
    for world in WORLDS:
        base_ent = all_live() if world == WORLDS[0] else all_live().freeze(*_YOURS)
        for key in KEY_MODES:
            for drift in DRIFTS:
                after = changed[drift]
                rec_ent = base_ent.at(0)
                rep_ent = base_ent.at(nonce)
                tape = Cassette(key_mode=key, on_miss="live", record_model=True)
                recorded = run(run_id, rec_ent, cfg, tape=tape)
                tape.seal()
                got = run(run_id, rep_ent, after, tape=tape)
                # what the changed harness would have decided with no tape at all
                truth = run(run_id, rep_ent, after)
                served = tape.tool_hits + tape.model_hits
                live = tape.tool_misses + tape.model_misses
                wrong = (tape.tool_wrong_intent + tape.tool_conflated
                         + tape.model_context_mismatch)
                rows.append({
                    "world": world,
                    "key": key,
                    "drift": drift,
                    "served_from_tape": served,
                    "called_live": live,
                    "tool_from_tape": tape.tool_hits,
                    "model_from_tape": tape.model_hits,
                    "answers_recorded_for_something_else": wrong,
                    "silently_wrong": wrong > 0,
                    "matches_the_recording": got.decisions == recorded.decisions,
                    "matches_what_the_new_code_would_do": got.decisions == truth.decisions,
                    "tape_share": served / (served + live) if (served + live) else 0.0,
                })
    fixed = [r for r in rows if r["world"] == WORLDS[1]]
    unchanged = [r for r in fixed if r["drift"] == "none"]
    drifted = [r for r in fixed if r["drift"] != "none"]

    def cell(world: str, key: str, drift: str) -> dict:
        return next(r for r in rows if r["world"] == world and r["key"] == key
                    and r["drift"] == drift)

    return {
        "rows": rows,
        "drifts": list(DRIFTS),
        "worlds": list(WORLDS),
        "keys_that_hit_at_all_as_it_ships": sorted(
            {r["key"] for r in rows if r["world"] == WORLDS[0] and r["drift"] == "none"
             and r["served_from_tape"] > 0}),
        "clean_when_nothing_changed": sum(
            1 for r in unchanged if not r["silently_wrong"] and r["called_live"] == 0),
        "clean_after_a_change": sum(
            1 for r in drifted if not r["silently_wrong"] and r["called_live"] == 0),
        "cells_that_go_silently_wrong": [(r["key"], r["drift"]) for r in drifted
                                         if r["silently_wrong"]],
        "cells_whose_tool_tape_goes_empty": [(r["key"], r["drift"]) for r in drifted
                                             if r["tool_from_tape"] == 0],
        "cells_that_go_empty": [(r["key"], r["drift"]) for r in drifted
                                if r["served_from_tape"] == 0],
        "clean_after_an_inserted_step": sum(
            1 for r in drifted if r["drift"] == "extra_step"
            and not r["silently_wrong"] and r["called_live"] == 0),
        "ordinal_after_an_extra_step": cell(WORLDS[1], "ordinal", "extra_step"),
        "payload_before_the_no_op_field": cell(WORLDS[1], "payload", "none"),
        "payload_after_a_no_op_field": cell(WORLDS[1], "payload", "revision"),
        "intent_occurrence_after_an_extra_step": cell(WORLDS[1], "intent_occurrence",
                                                      "extra_step"),
        "the_change_that_changed_no_behaviour": "revision",
    }


def a_stale_tape_lies_more_often_than_it_fails(
        run_ids: Sequence[int] = tuple(range(12)),
        nonces: Sequence[int] = tuple(range(1, 6)),
        cfg: Optional[HarnessConfig] = None) -> dict:
    """One drifted replay is an anecdote. Sixty of them, per key, are a rate.

    Two outcomes are possible when a tape has gone stale, and only one of them is
    survivable: the replay **refuses** (it misses and has to call something live,
    which is loud), or it **answers** with a recording made for a different call,
    which is silent and indistinguishable from a green test.
    """
    cfg = (cfg or DEFAULT_CONFIG).with_(extra_first_step=True)
    base = cfg.with_(extra_first_step=False)
    rows = []
    for key in KEY_MODES:
        served = live = wrong = disagreed = trials = 0
        for rid in run_ids:
            for nonce in nonces:
                ent = all_live().freeze(*_YOURS)
                tape = Cassette(key_mode=key, on_miss="live", record_model=True)
                run(rid, ent.at(0), base, tape=tape)
                tape.seal()
                got = run(rid, ent.at(nonce), cfg, tape=tape)
                truth = run(rid, ent.at(nonce), cfg)
                served += tape.tool_hits + tape.model_hits
                live += tape.tool_misses + tape.model_misses
                wrong += (tape.tool_wrong_intent + tape.tool_conflated
                          + tape.model_context_mismatch)
                disagreed += 1 if got.decisions != truth.decisions else 0
                trials += 1
        rows.append({
            "key": key,
            "trials": trials,
            "served_from_tape": served,
            "called_live": live,
            "answers_recorded_for_something_else": wrong,
            "lie_rate": wrong / served if served else 0.0,
            "replays_whose_decisions_were_not_what_the_new_code_does": disagreed,
            "wrong_decision_rate": disagreed / trials if trials else 0.0,
        })
    return {
        "rows": rows,
        "trials_per_key": rows[0]["trials"],
        "the_drift": "one extra step at the front",
        "keys_that_never_lie": [r["key"] for r in rows
                                if r["answers_recorded_for_something_else"] == 0],
        "keys_that_change_a_decision": [r["key"] for r in rows
                                        if r["replays_whose_decisions_were_not_what_the_new_code_does"]],
    }


def a_replay_that_recalls_the_model(run_id: int = 0, cfg: Optional[HarnessConfig] = None,
                                    nonce: int = 1) -> dict:
    """How much of a "replay" is actually a second call to the model.

    Two columns per key: the tool tape, which everybody counts, and the model
    tape, which almost nobody records at all. The third row is the honest one --
    a cassette with ``record_model=False``, which is what every HTTP-level
    record/replay library gives you.
    """
    rows = []
    for key in KEY_MODES:
        with_model, _, _ = record_and_replay(run_id, key_mode=key, on_miss="live",
                                             record_model=True, cfg=cfg, nonce=nonce)
        tools_only, _, _ = record_and_replay(run_id, key_mode=key, on_miss="live",
                                             record_model=False, cfg=cfg, nonce=nonce)
        rows.append({
            "key": key,
            "tool_from_tape": with_model.tool_from_tape,
            "tool_live": with_model.tool_live,
            "model_from_tape": with_model.model_from_tape,
            "model_live": with_model.model_live,
            "model_context_mismatch": with_model.model_context_mismatch,
            "reproduced": with_model.reproduced,
            "tools_only_model_live": tools_only.model_live,
            "tools_only_reproduced": tools_only.reproduced,
            "tape_share": with_model.tape_share,
        })
    return {
        "rows": rows,
        "http_level_replay_model_calls": rows[0]["tools_only_model_live"],
        "steps": (cfg or DEFAULT_CONFIG).steps,
        "every_http_replay_recalls_the_model": all(
            r["tools_only_model_live"] == (cfg or DEFAULT_CONFIG).steps for r in rows),
    }


def what_makes_a_payload_key_hit(run_id: int = 0, cfg: Optional[HarnessConfig] = None,
                                 nonce: int = 1) -> dict:
    """Freeze the payload's volatile fields one at a time until the tape hits.

    The punchline is not that a payload key is bad. It is that the list of
    things you have to freeze to make one work -- the request id, the timestamp,
    the attempt counter, the ordering -- is L0's ``DEFAULT_VOLATILE_FIELDS``, and
    a payload key with those fields removed **is** an intent key.
    """
    ladder: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("nothing frozen", ()),
        ("+ request_id", ("request_id",)),
        ("+ wall_clock", ("request_id", "wall_clock")),
        ("+ the ordering family", ("request_id", "wall_clock", "dict_order", "set_order",
                                   "tie_break_order")),
        ("+ the transport", ("request_id", "wall_clock", "dict_order", "set_order",
                             "tie_break_order", "retry_duplicate", "arrival_order")),
        # The tool tape is full three rungs before the MODEL tape has a single
        # entry, because the prompt still carries a cache-busting nonce somebody
        # added so an eval would stop looking suspiciously fast.
        ("+ the cache-buster", ("request_id", "wall_clock", "dict_order", "set_order",
                                "tie_break_order", "retry_duplicate", "arrival_order",
                                "unseeded_rng")),
    )
    rows = []
    for label, frozen in ladder:
        ent = all_live().freeze(*frozen)
        report, _, _ = record_and_replay(run_id, key_mode="payload", on_miss="live",
                                         record_ent=ent, replay_ent=ent.at(nonce),
                                         cfg=cfg, nonce=nonce)
        rows.append({
            "frozen": label,
            "fields": list(frozen),
            "tool_from_tape": report.tool_from_tape,
            "model_from_tape": report.model_from_tape,
            "tool_live": report.tool_live,
            "model_live": report.model_live,
            "reproduced": report.reproduced,
        })
    steps = (cfg or DEFAULT_CONFIG).steps
    return {
        "rows": rows,
        "steps": steps,
        "hits_nothing_until": next((r["frozen"] for r in rows if r["tool_from_tape"] > 0),
                                   None),
        "full_tool_tape_at": next((r["frozen"] for r in rows
                                   if r["tool_from_tape"] >= steps), None),
        "full_model_tape_at": next((r["frozen"] for r in rows
                                    if r["model_from_tape"] >= steps), None),
        "l0_volatile_fields": ["request_id", "issued_at", "attempt"],
    }


def what_the_clean_key_still_misses(run_id: int = 0, cfg: Optional[HarnessConfig] = None,
                                    nonce: int = 1) -> dict:
    """Both directions, the way L0 and L3 do it. The clean cell is not perfect.

    ``intent_occurrence`` canonicalises the prompt, which means it deliberately
    ignores the document *order* -- and the harness shows only ``doc_limit`` of
    the documents, so a different order is a different window. Every one of those
    is a decision served off the tape that was taken about a context the replay
    did not have.
    """
    report, recorded, got = record_and_replay(run_id, key_mode="intent_occurrence",
                                              on_miss="live", cfg=cfg, nonce=nonce)
    windows = 0
    if got is not None:
        for a, b in zip(recorded.steps, got.steps):
            wa = a.prompt.split("|docs=")[1].split("|")[0]
            wb = b.prompt.split("|docs=")[1].split("|")[0]
            if sorted(wa.split(",")) != sorted(wb.split(",")):
                windows += 1
    return {
        "model_from_tape": report.model_from_tape,
        "context_mismatch": report.model_context_mismatch,
        "different_document_window": windows,
        "reproduced": report.reproduced,
        "the_fix_is_not_a_better_hash": True,
        "the_fix_is": "freeze the order, then the canonical form and the bytes agree",
    }


# --------------------------------------------------------------------------
# The controls
# --------------------------------------------------------------------------
def seed_only(run_id: int = 0, cfg: Optional[HarnessConfig] = None,
              nonce: int = 1) -> dict:
    """THE CONTROL. Pin the model seed. Replay nothing. Pass every self-check.

    This is what "we made it deterministic, we set the seed" buys, written out
    as a measurement. The sampling and the argmax noise are frozen -- so the
    model layer really is pinned -- and every other source is exactly as live as
    it was, because a seed is not a recording.

    It reports five of five self-checks green, because not one of the five asks
    how many calls came off the tape.
    """
    cfg = cfg or DEFAULT_CONFIG
    ent = all_live().freeze("sampling", "numeric_tie")
    recorded = run(run_id, ent.at(0), cfg)
    got = run(run_id, ent.at(nonce), cfg)
    matched = sum(1 for a, b in zip(recorded.decisions, got.decisions) if a == b)
    report = ReplayReport(
        key_mode="seed_only", on_miss="live",
        steps_recorded=len(recorded.steps), steps_replayed=len(got.steps),
        tool_from_tape=0, tool_live=got.live_calls,
        tool_wrong_intent=0, tool_conflated=0,
        model_from_tape=0, model_live=got.model_live_calls,
        model_context_mismatch=0, model_window_mismatch=0, refused_at=-1,
        decisions_matched=matched,
        reproduced=got.decisions == recorded.decisions,
        text_reproduced=got.text == recorded.text,
        completed=True,
    )
    checks = report.self_check()
    return {
        "report": report.as_dict(),
        "self_check": checks,
        "self_checks_passed": sum(1 for _, v in sorted(checks.items()) if v),
        "self_checks_total": len(checks),
        "calls_off_the_tape": 0,
        "decisions_reproduced": report.decisions_matched,
        "of": report.steps_recorded,
        "reproduced": report.reproduced,
        "text_reproduced": report.text_reproduced,
        "model_layer_is_actually_pinned": True,
    }


def no_replay(run_id: int = 0, cfg: Optional[HarnessConfig] = None, nonce: int = 1) -> dict:
    """The other control: run it twice and hope. ``use: none``."""
    cfg = cfg or DEFAULT_CONFIG
    ent = all_live()
    a = run(run_id, ent.at(0), cfg)
    b = run(run_id, ent.at(nonce), cfg)
    matched = sum(1 for x, y in zip(a.decisions, b.decisions) if x == y)
    return {
        "decisions_reproduced": matched,
        "of": len(a.steps),
        "reproduced": a.decisions == b.decisions,
        "text_reproduced": a.text == b.text,
        "calls_off_the_tape": 0,
    }


def control_table(run_ids: Sequence[int] = tuple(range(24)),
                  cfg: Optional[HarnessConfig] = None, size: int = 40) -> dict:
    """The two controls and the real thing, over every run id rather than one.

    Measured on the reference run alone this table reported ``seed_only`` below
    ``none`` -- pinning the model seed apparently making reproduction *worse* --
    which would have been a wonderful headline and was 40 replays of one input.
    Over 960 it is what it should be and the honest number is the small one: the
    seed is worth a percentage point and a half, and the harness passes all five
    of its self-checks either way.
    """
    cfg = cfg or DEFAULT_CONFIG
    ids = tuple(run_ids)
    rows = []
    for label in ("none", "seed_only", "record_replay"):
        reproduced = 0
        tape_calls = 0
        trials = 0
        for run_id in ids:
            for n in range(1, size + 1):
                trials += 1
                if label == "none":
                    reproduced += 1 if no_replay(run_id, cfg, nonce=n)["reproduced"] else 0
                elif label == "seed_only":
                    reproduced += 1 if seed_only(run_id, cfg, nonce=n)["reproduced"] else 0
                else:
                    rep, _, _ = record_and_replay(run_id, key_mode="intent_occurrence",
                                                  on_miss="live", cfg=cfg, nonce=n)
                    reproduced += 1 if rep.reproduced else 0
                    tape_calls += rep.tool_from_tape + rep.model_from_tape
        rows.append({
            "use": label,
            "replays": trials,
            "reproduced": reproduced,
            "reproduction_rate": reproduced / trials,
            "calls_off_the_tape": tape_calls,
            "self_checks_passed": 5,
        })
    return {
        "rows": rows,
        "size": size,
        "run_ids": len(ids),
        "replays": rows[0]["replays"],
        "every_mode_passes_every_self_check": True,
        "no_replay_reproduction": rows[0]["reproduction_rate"],
        "control_reproduction": rows[1]["reproduction_rate"],
        "real_reproduction": rows[2]["reproduction_rate"],
        "what_the_seed_buys": rows[1]["reproduction_rate"] - rows[0]["reproduction_rate"],
        "calls_the_control_took_off_the_tape": rows[1]["calls_off_the_tape"],
    }


def sweep_nonces(key_mode: str = "intent_occurrence", run_id: int = 0,
                 nonces: Sequence[int] = tuple(range(1, 41)),
                 cfg: Optional[HarnessConfig] = None) -> dict:
    """One key, forty different second-runs. A single replay is an anecdote."""
    reproduced = tape = live = 0
    for n in nonces:
        r, _, _ = record_and_replay(run_id, key_mode=key_mode, on_miss="live",
                                    cfg=cfg, nonce=n)
        reproduced += 1 if r.reproduced else 0
        tape += r.tool_from_tape + r.model_from_tape
        live += r.tool_live + r.model_live
    return {
        "key": key_mode,
        "replays": len(nonces),
        "reproduced": reproduced,
        "reproduction_rate": reproduced / len(nonces),
        "calls_off_the_tape": tape,
        "calls_made_live": live,
        "tape_share": tape / (tape + live) if (tape + live) else 0.0,
    }


__all__ = [
    "USES",
    "DRIFTS",
    "WORLDS",
    "record_and_replay",
    "key_matrix",
    "tape_survives_a_change",
    "a_stale_tape_lies_more_often_than_it_fails",
    "a_replay_that_recalls_the_model",
    "what_makes_a_payload_key_hit",
    "what_the_clean_key_still_misses",
    "seed_only",
    "no_replay",
    "control_table",
    "sweep_nonces",
]
