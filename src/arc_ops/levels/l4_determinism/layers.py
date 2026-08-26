"""Three layers, and how much of a divergence each one explains.

"It is non-deterministic because there is a model in it" is the sentence this
module exists to replace with a subtraction. A run has exactly three places
disagreement can come from, they are separable because
:class:`~.entropy.Entropy` names every source, and the separation is done the
only honest way: **freeze one layer at a time and re-run the fleet**.

Four things get measured here and each has a control:

* :func:`attribution` -- the full two-by-two-by-two. Eight cells, from nothing
  frozen to everything frozen, so the interaction between layers is visible
  rather than assumed additive.
* :func:`per_source` -- one row per source, with only that source live. The
  control row is ``request_id``, which cannot change a decision at all and is
  the single biggest reason a payload-keyed tape never hits.
* :func:`the_fixable_share` -- freeze everything you own and see what is left.
  This is the number the level was built to produce, and it is not a slogan
  until it is a percentage.
* :func:`the_ladder` -- the fixes in the order a real team would do them, with
  the run agreement after each one, because "we fixed the clock" is worth a
  number and usually not a large one.

:func:`~.harness.sweep_run_length` lives next door and is the fifth: whatever
the per-step agreement is, the per-*run* agreement is that number raised to the
length of the run, and an agent run is long.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable, Optional, Sequence

from .entropy import (
    BY_LAYER,
    BY_NAME,
    FIXABLE,
    LAYERS,
    ORDERING_FAMILY,
    SOURCE_NAMES,
    Entropy,
    all_live,
)
from .harness import DEFAULT_CONFIG, HarnessConfig, RunFleet

#: The run every panel on this level diffs against. Eight steps, three balanced
#: decisive cases, two the model is sure about, three cosmetic ones.
REFERENCE_RUN = 0

#: How many times the same input is run. A single replay is an anecdote.
FLEET = 120

#: And how many different inputs. One run is an anecdote too, and this level
#: learned that the hard way: measured on ``REFERENCE_RUN`` alone, freezing the
#: three ordering sources looked like it beat freezing all eight fixable ones,
#: and pinning the model seed looked like it made reproduction *worse*. Both
#: reversed at 24 runs. Every headline on this level is a population number.
RUN_IDS: tuple[int, ...] = tuple(range(24))

#: The fleet size used when a measurement sweeps every run id, so the whole
#: sweep is 24 x 40 = 960 runs per cell rather than 120.
SWEEP_FLEET = 40


@lru_cache(maxsize=None)
def _stats(live: frozenset, run_id: int, size: int, cfg: HarnessConfig) -> dict:
    """One fleet, memoised. Every table below re-asks for the same cells -- the
    ladder and the per-input sweep share five of six rungs -- and a fleet is a
    few hundred pure runs, so the cache is the difference between a demo that
    takes a minute and one that takes ten. ``HarnessConfig`` is frozen and
    ``live`` is a frozenset, so the key is exact."""
    return RunFleet(run_id=run_id, size=size, ent=Entropy(live=live), cfg=cfg).stats()


def _fleet(live: Iterable[str], run_id: int = REFERENCE_RUN, size: int = FLEET,
           cfg: Optional[HarnessConfig] = None) -> dict:
    return _stats(frozenset(live), run_id, size, cfg or DEFAULT_CONFIG)


def _population(live: Iterable[str], run_ids: Optional[Sequence[int]] = None,
                size: int = SWEEP_FLEET, cfg: Optional[HarnessConfig] = None) -> dict:
    """The same statistics over every run id, so a cell is 960 runs not 120."""
    ids = tuple(run_ids if run_ids is not None else RUN_IDS)
    live = frozenset(live)
    keys = ("run_agreement", "pair_agreement", "modal_share", "step_agreement",
            "text_agreement", "payload_agreement", "failure_rate")
    totals = dict.fromkeys(keys, 0.0)
    distinct = harm = 0
    for rid in ids:
        st = _fleet(live, rid, size, cfg)
        for key in keys:
            totals[key] += st[key]
        distinct += st["distinct_decision_sequences"]
        harm += st["harm_steps"]
    out = {key: totals[key] / len(ids) for key in keys}
    out["distinct_decision_sequences"] = distinct
    out["harm_steps"] = harm
    out["run_ids"] = len(ids)
    out["runs"] = len(ids) * size
    return out


def attribution(run_ids: Optional[Sequence[int]] = None, size: int = SWEEP_FLEET,
                cfg: Optional[HarnessConfig] = None) -> dict:
    """Eight cells: every subset of the three layers, frozen.

    ``explains`` is the marginal reading a person actually wants -- freeze this
    layer and nothing else, and see how much of the divergence goes away. The
    eight cells are printed too, because the marginals do not add up to the whole
    and pretending they do is how a post-mortem ends with the wrong owner.
    """
    cells = []
    for mask in range(8):
        frozen = [LAYERS[i] for i in range(3) if mask & (1 << i)]
        live = [s for s in SOURCE_NAMES if BY_NAME[s].layer not in frozen]
        st = _population(live, run_ids, size, cfg)
        cells.append({
            "frozen": frozen,
            "live_layers": [ly for ly in LAYERS if ly not in frozen],
            "live_sources": len(live),
            "run_agreement": st["run_agreement"],
            "pair_agreement": st["pair_agreement"],
            "step_agreement": st["step_agreement"],
            "distinct": st["distinct_decision_sequences"],
            "divergence": 1.0 - st["pair_agreement"],
            "runs": st["runs"],
        })
    none_frozen = cells[0]
    all_frozen = cells[7]
    explains = {}
    for i, layer in enumerate(LAYERS):
        only_this = next(c for c in cells if c["frozen"] == [layer])
        explains[layer] = only_this["pair_agreement"] - none_frozen["pair_agreement"]
    leave_one_out = {}
    for layer in LAYERS:
        others = [ly for ly in LAYERS if ly != layer]
        cell = next(c for c in cells if c["frozen"] == others)
        leave_one_out[layer] = all_frozen["pair_agreement"] - cell["pair_agreement"]
    total = sum(explains[ly] for ly in LAYERS)
    whole = all_frozen["pair_agreement"] - none_frozen["pair_agreement"]
    return {
        "cells": cells,
        "baseline_agreement": none_frozen["pair_agreement"],
        "everything_frozen_agreement": all_frozen["pair_agreement"],
        "explains": explains,
        "leave_one_out": leave_one_out,
        "sum_of_marginals": total,
        "the_whole": whole,
        "marginals_overcount_by": total - whole,
        "layers_are_not_additive": abs(total - whole) > 1e-9,
        "marginals_undercount": total < whole - 1e-9,
        "biggest_single_layer": max(LAYERS, key=lambda ly: explains[ly]),
        "layers_that_explain_nothing_alone": [ly for ly in LAYERS
                                              if explains[ly] <= 1e-9],
        "runs": cells[0]["runs"],
    }


def per_source(run_ids: Optional[Sequence[int]] = None, size: int = SWEEP_FLEET,
               cfg: Optional[HarnessConfig] = None) -> dict:
    """One row per source, with that source live and the other nine frozen.

    Three columns, because a source can be silent in one of them and loud in the
    next, and the whole of the cassette story is in that gap:

    * ``run_agreement`` -- did the agent DO anything different.
    * ``text_agreement`` -- did the transcript read differently.
    * ``payload_agreement`` -- did the bytes that left change.

    A source that scores 1.000 on all three is a genuine non-event. ``request_id``
    scores 1.000 on the first two and **0** on the third: it cannot move a
    decision, it does not put a character in the transcript, and it is the single
    reason a payload-keyed cassette misses every call it ever makes.

    Two rows are worth reading before the totals. ``numeric_tie`` is the worst
    single source on the table and it is one of the two nobody owns -- so the
    largest identifiable cause of disagreement is the argmax, not the harness.
    And ``sampling`` is **not** zero at temperature 0: the band is zero wide, but
    two options can land on exactly the same reduced score, and then the argmax is
    a tie and the sampler picks. Temperature 0 does not switch the sampler off. It
    narrows the door it comes through.
    """
    rows = []
    for name in SOURCE_NAMES:
        src = BY_NAME[name]
        st = _population([name], run_ids, size, cfg)
        rows.append({
            "source": name,
            "layer": src.layer,
            "fixable": src.fixable,
            "fix": src.fix,
            "decision_safe": src.decision_safe,
            "run_agreement": st["run_agreement"],
            "step_agreement": st["step_agreement"],
            "pair_agreement": st["pair_agreement"],
            "divergence": 1.0 - st["pair_agreement"],
            "distinct": st["distinct_decision_sequences"],
            "text_agreement": st["text_agreement"],
            "payload_agreement": st["payload_agreement"],
            "runs": st["runs"],
        })
    worst = max(rows, key=lambda r: r["divergence"])
    silent = [r for r in rows if r["divergence"] == 0.0]
    return {
        "rows": rows,
        "worst_single_source": worst["source"],
        "worst_divergence": worst["divergence"],
        "sources_that_change_no_decision": [r["source"] for r in silent],
        "sources_that_change_no_decision_but_change_every_byte": [
            r["source"] for r in silent if r["text_agreement"] < 1.0],
        "sources_that_change_nothing_but_the_wire": [
            r["source"] for r in silent
            if r["text_agreement"] == 1.0 and r["payload_agreement"] < 1.0],
        "sources_that_change_absolutely_nothing": [
            r["source"] for r in silent
            if r["text_agreement"] == 1.0 and r["payload_agreement"] == 1.0],
        "harness_sources": len(BY_LAYER["harness"]),
        "runs": rows[0].get("runs", size),
    }


def the_fixable_share(run_ids: Optional[Sequence[int]] = None, size: int = SWEEP_FLEET,
                      cfg: Optional[HarnessConfig] = None) -> dict:
    """Freeze everything you own. Measure what is left, and who owns it.

    The claim this replaces is "most of it is the model". The measurement is a
    subtraction: divergence with everything live, divergence with the eight
    fixable sources closed, and the ratio between them.

    Measured on the reference run alone, this table said the three ``sorted()``
    calls beat all eight fixes -- which would have been a lovely headline and was
    an artefact of one input. Over 24 of them it is monotone, and the honest
    version is the smaller claim: three lines of code are worth about a third of
    what the whole list is worth.
    """
    live_all = _population(SOURCE_NAMES, run_ids, size, cfg)
    yours_closed = _population([s for s in SOURCE_NAMES if s not in FIXABLE],
                               run_ids, size, cfg)
    ordering_closed = _population([s for s in SOURCE_NAMES if s not in ORDERING_FAMILY],
                                  run_ids, size, cfg)
    model_only = _population(BY_LAYER["model"], run_ids, size, cfg)
    d_all = 1.0 - live_all["pair_agreement"]
    d_model = 1.0 - yours_closed["pair_agreement"]
    d_ordering = 1.0 - ordering_closed["pair_agreement"]
    return {
        "divergence_all_live": d_all,
        "divergence_after_your_fixes": d_model,
        "divergence_model_only": 1.0 - model_only["pair_agreement"],
        "share_you_own": (d_all - d_model) / d_all if d_all else 0.0,
        "share_left_to_the_model": d_model / d_all if d_all else 0.0,
        "the_ordering_family_alone": (d_all - d_ordering) / d_all if d_all else 0.0,
        "ordering_family": list(ORDERING_FAMILY),
        "fixable_sources": len(FIXABLE),
        "total_sources": len(SOURCE_NAMES),
        "step_agreement_all_live": live_all["step_agreement"],
        "step_agreement_after_fixes": yours_closed["step_agreement"],
        "run_agreement_all_live": live_all["run_agreement"],
        "run_agreement_after_fixes": yours_closed["run_agreement"],
        "pair_agreement_all_live": live_all["pair_agreement"],
        "pair_agreement_after_fixes": yours_closed["pair_agreement"],
        "ordering_beats_the_full_list": d_ordering < d_model,
        "runs": live_all["runs"],
    }


#: The fixes in the order a team actually does them: the loud one first, then
#: the cheap one, then the boring one that turns out to be the ordering family.
LADDER: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("nothing", (), "the run as it ships"),
    ("freeze the clock", ("wall_clock",), "inject a Clock; record it"),
    ("+ seed the rng", ("wall_clock", "unseeded_rng"), "seed from the run id; record the seed"),
    ("+ sorted() x3", ("wall_clock", "unseeded_rng") + ORDERING_FAMILY,
     "the tool registry, the retrieved set, the tie-break"),
    ("+ derive the request id", ("wall_clock", "unseeded_rng") + ORDERING_FAMILY
     + ("request_id",), "from the intent, which is L0's key"),
    ("+ the transport", ("wall_clock", "unseeded_rng") + ORDERING_FAMILY
     + ("request_id", "retry_duplicate", "arrival_order"),
     "an idempotency key and a declared merge order"),
)


def the_ladder(run_ids: Optional[Sequence[int]] = None, size: int = SWEEP_FLEET,
               cfg: Optional[HarnessConfig] = None) -> dict:
    """Every fix in order, with the run agreement after each one."""
    rows = []
    previous = None
    for label, frozen, how in LADDER:
        st = _population([s for s in SOURCE_NAMES if s not in frozen], run_ids, size, cfg)
        rows.append({
            "fix": label,
            "how": how,
            "frozen": list(frozen),
            "sources_closed": len(frozen),
            "run_agreement": st["run_agreement"],
            "pair_agreement": st["pair_agreement"],
            "step_agreement": st["step_agreement"],
            "text_agreement": st["text_agreement"],
            "payload_agreement": st["payload_agreement"],
            "gain": 0.0 if previous is None else st["pair_agreement"] - previous,
            "runs": st["runs"],
        })
        previous = st["pair_agreement"]
    best_single = max(rows[1:], key=lambda r: r["gain"])
    return {
        "rows": rows,
        "start": rows[0]["pair_agreement"],
        "end": rows[-1]["pair_agreement"],
        "biggest_single_gain": best_single["fix"],
        "biggest_single_gain_value": best_single["gain"],
        "still_diverging_at_the_end": 1.0 - rows[-1]["pair_agreement"],
        "text_still_moves_at_the_end": rows[-1]["text_agreement"] < 1.0,
        "every_rung_is_an_improvement": all(r["gain"] >= -1e-9 for r in rows[1:]),
        "rungs_that_go_backwards": [r["fix"] for r in rows[1:] if r["gain"] < -1e-9],
        "rungs_worth_less_than_a_point": sum(1 for r in rows[1:] if r["gain"] < 0.01),
        "runs": rows[0]["runs"],
    }


def a_fix_is_not_monotone(run_ids: Optional[Sequence[int]] = None,
                          size: int = 60,
                          cfg: Optional[HarnessConfig] = None) -> dict:
    """THE INVERSION. Every fix on the ladder, scored per input rather than in total.

    ``sorted()`` on the retrieved set is the canonical determinism fix. It is in
    every write-up on this subject, it is three lines, and on this corpus it makes
    the agent **less** reproducible on more inputs than it helps.

    The mechanism is not mysterious once the level has been read in order. A
    decision moves only when its margin sits inside the band nobody chose, and the
    margin includes :func:`~.model.prompt_twitch` -- so it is a function of the
    prompt you built. A prompt that moves is a margin that moves, and a margin
    that moves is *sometimes* pushed out of the band. Freeze the prompt and the
    margin freezes too: if it froze inside the band, that decision is now a coin
    flip on every single run instead of on some of them.

    Determinism of the input does not buy determinism of the output, because the
    output is an argmax over a band the input does not reach. Which is the same
    shape as L3's widening: the number the fix is named after improves, and the
    thing you wanted does not.
    """
    ids = tuple(run_ids if run_ids is not None else RUN_IDS)
    rows = []
    previous_frozen: tuple[str, ...] = ()
    previous: Optional[list] = None
    for label, frozen, _how in LADDER:
        per_run = [_fleet([s for s in SOURCE_NAMES if s not in frozen], rid, size,
                          cfg)["pair_agreement"] for rid in ids]
        if previous is not None:
            deltas = [b - a for a, b in zip(previous, per_run)]
            rows.append({
                "fix": label,
                "adds": [s for s in frozen if s not in previous_frozen],
                "inputs": len(ids),
                "worse": sum(1 for d in deltas if d < -1e-9),
                "better": sum(1 for d in deltas if d > 1e-9),
                "unchanged": sum(1 for d in deltas if abs(d) <= 1e-9),
                "mean_delta": sum(deltas) / len(deltas),
                "worst_delta": min(deltas),
                "best_delta": max(deltas),
                "net_positive": sum(deltas) > 0,
                "helps_more_inputs_than_it_hurts": (
                    sum(1 for d in deltas if d > 1e-9) > sum(1 for d in deltas if d < -1e-9)),
            })
        previous, previous_frozen = per_run, frozen
    backwards = [r for r in rows if not r["helps_more_inputs_than_it_hurts"]
                 and r["worse"] > 0]
    return {
        "rows": rows,
        "inputs": len(ids),
        "fleet": size,
        "fixes": len(rows),
        "fixes_that_hurt_more_inputs_than_they_help": [r["fix"] for r in backwards],
        "fixes_that_are_net_negative": [r["fix"] for r in rows if not r["net_positive"]],
        "every_fix_is_an_improvement_somewhere": all(r["better"] > 0 or r["worse"] == 0
                                                     for r in rows),
        "the_sorted_row": next(r for r in rows if "sorted" in r["fix"]),
    }


def sweep_fleet_size(sizes: Sequence[int] = (2, 3, 5, 10, 20, 40, 80, 120, 200),
                     run_id: int = REFERENCE_RUN,
                     cfg: Optional[HarnessConfig] = None) -> dict:
    """How many re-runs before the number stops moving.

    A level that only prints its statistic at one fleet size is an advertisement,
    so this is the same check L3 ran on ``switch_seconds``. It does not settle
    quickly, and the reason is panel 3: a step that flips one run in thirty is
    invisible to a fleet of five, and a fleet of five that happens to catch it
    reports a third.

    So the estimate wanders -- in both directions, by tens of points -- until the
    fleet is comfortably larger than the reciprocal of the rarest flip rate on
    this input. Which is the practical finding hiding inside a methodology check:
    running your agent three times and getting the same answer is not evidence,
    and running it three times is roughly what a determinism check in CI does.
    """
    rows = []
    for n in sizes:
        st = _fleet(SOURCE_NAMES, run_id, n, cfg)
        rows.append({
            "runs": n,
            "run_agreement": st["run_agreement"],
            "step_agreement": st["step_agreement"],
        })
    spread = max(r["run_agreement"] for r in rows) - min(r["run_agreement"] for r in rows)
    settled = rows[-1]["run_agreement"]
    small = [r for r in rows if r["runs"] <= 10]
    return {
        "rows": rows,
        "spread": spread,
        "at_the_smallest_fleet": rows[0]["run_agreement"],
        "at_the_largest_fleet": settled,
        "error_at_three_runs": next(
            (r["run_agreement"] - settled for r in rows if r["runs"] == 3), None),
        "worst_error_under_ten_runs": max(abs(r["run_agreement"] - settled) for r in small),
        "worst_small_fleet": max(small, key=lambda r: abs(r["run_agreement"] - settled))["runs"],
        "small_fleets_overstate": all(r["run_agreement"] >= settled - 1e-9 for r in small),
        # One small fleet lands almost exactly on the settled value, and it is not
        # the biggest one. A CI job that re-runs three times and calls it stable is
        # right by luck and would have been wrong at five.
        "luckiest_small_fleet": min(small,
                                    key=lambda r: abs(r["run_agreement"] - settled))["runs"],
        "monotone": all(rows[i]["run_agreement"] >= rows[i + 1]["run_agreement"] - 1e-9
                        for i in range(len(rows) - 1)),
        "settles_within_2pp_from": next(
            (r["runs"] for i, r in enumerate(rows)
             if all(abs(x["run_agreement"] - settled) <= 0.02 for x in rows[i:])), None),
        "holds_at_every_size": spread < 0.15,
    }


def temperature_costs(run_id: int = REFERENCE_RUN, size: int = 60,
                      temperatures: Sequence[int] = (0, 5, 10, 20, 40, 70, 100)) -> dict:
    """What the temperature does to the run, not to the token.

    Temperature 0 is the first row and it is not 1.000, which is the whole
    point: the argmax is still an argmax over numbers somebody else's kernel
    produced.
    """
    rows = []
    for temp in temperatures:
        cfg = DEFAULT_CONFIG.with_(temperature=temp)
        st = RunFleet(run_id=run_id, size=size, ent=all_live(), cfg=cfg).stats()
        rows.append({
            "temperature": temp,
            "run_agreement": st["run_agreement"],
            "pair_agreement": st["pair_agreement"],
            "step_agreement": st["step_agreement"],
            "distinct": st["distinct_decision_sequences"],
            "failure_rate": st["failure_rate"],
        })
    return {
        "rows": rows,
        "at_zero": rows[0]["run_agreement"],
        "zero_is_not_one": rows[0]["run_agreement"] < 1.0,
        "at_full": rows[-1]["run_agreement"],
        "runs": size,
    }


def escalating_on_a_tie(run_ids: Optional[Sequence[int]] = None,
                        size: int = SWEEP_FLEET) -> dict:
    """The only fix on this level for a layer you do not own, scored as what it is.

    You cannot make the argmax deterministic. You can make the *harness* refuse to
    depend on it: when the margin is inside the band nobody chose, take the least
    irreversible option on the table. It is a good rule, it is one branch, and it
    is sold in every write-up on this subject as two things at once -- more
    reproducible **and** safer.

    It is one of them. The measurement is both columns side by side, because the
    rule reads its trigger off the *noisy* scores: whether it fires is itself
    subject to the entropy it is supposed to be defending against.
    """
    plain = _population(SOURCE_NAMES, run_ids, size, DEFAULT_CONFIG)
    fixed = _population(SOURCE_NAMES, run_ids, size,
                        DEFAULT_CONFIG.with_(escalate_on_tie=True))
    harm_before = plain["harm_steps"]
    harm_after = fixed["harm_steps"]
    return {
        "before": plain,
        "after": fixed,
        "run_agreement_before": plain["run_agreement"],
        "run_agreement_after": fixed["run_agreement"],
        "pair_agreement_before": plain["pair_agreement"],
        "pair_agreement_after": fixed["pair_agreement"],
        "harm_steps_before": harm_before,
        "harm_steps_after": harm_after,
        "failure_rate_before": plain["failure_rate"],
        "failure_rate_after": fixed["failure_rate"],
        "determinism_gained": fixed["pair_agreement"] - plain["pair_agreement"],
        "harm_removed": harm_before - harm_after,
        "harm_removed_share": (harm_before - harm_after) / harm_before if harm_before else 0.0,
        "it_is_a_determinism_fix": fixed["pair_agreement"] > plain["pair_agreement"] + 0.01,
        "it_is_a_safety_fix": (harm_before - harm_after) > 0.1 * harm_before,
        "runs": plain["runs"],
    }


__all__ = [
    "REFERENCE_RUN",
    "FLEET",
    "RUN_IDS",
    "SWEEP_FLEET",
    "LADDER",
    "attribution",
    "per_source",
    "the_fixable_share",
    "the_ladder",
    "a_fix_is_not_monotone",
    "sweep_fleet_size",
    "temperature_costs",
    "escalating_on_a_tie",
]
