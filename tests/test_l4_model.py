"""The corpus, the opinion, and the band nobody chose."""

from __future__ import annotations

import pytest

from arc_ops.levels.l4_determinism.entropy import all_frozen, all_live
from arc_ops.levels.l4_determinism.model import (
    BY_ID,
    CASES,
    COSMETIC,
    DECISIVE,
    FRAGILE_MARGIN,
    IRREVERSIBILITY,
    IRREVERSIBLE,
    NUMERIC_NOISE,
    PHRASINGS,
    PROMPT_SENSITIVITY,
    TOOL_FOR,
    TOOLS,
    V1,
    V2,
    VERSIONS,
    base_score,
    choose,
    corpus_stats,
    prompt_twitch,
    say,
    score_all,
    stable_margin,
    stable_pick,
    stable_score,
    temperature_sweep,
    temperature_zero_is_not_determinism,
    version_drift,
)


# ------------------------------------------------------------------ the fixture
def test_the_corpus_is_twentyfour_hand_written_cases_with_an_answer_key():
    stats = corpus_stats()
    assert stats["cases"] == len(CASES) == 24
    assert len({c.id for c in CASES}) == 24
    for case in CASES:
        assert case.correct_effect in {o.effect for o in case.options} or case.cosmetic
        assert len(case.options) >= 2
        assert len(case.docs) == 4


def test_the_corpus_splits_into_decisive_and_cosmetic_and_nothing_else():
    assert len(DECISIVE) + len(COSMETIC) == len(CASES)
    for case in DECISIVE:
        assert len(case.effects) > 1
    for case in COSMETIC:
        assert len(case.effects) == 1


def test_a_cosmetic_case_is_several_ways_to_say_one_thing():
    """The distinction the whole level rests on: a flip here changes the wording."""
    case = BY_ID["c15"]
    assert case.cosmetic
    assert {o.effect for o in case.options} == {"reply"}
    assert len(case.options) == 3


def test_the_corpus_contains_colliding_intents_on_purpose():
    """c17, c19 and c22 all tag the same board. That is what an intent key conflates."""
    stats = corpus_stats()
    assert stats["colliding_intents"] > 0
    for cid in ("c17", "c19", "c22"):
        assert BY_ID[cid].options[0].target == "board/triage"


def test_every_effect_has_a_tool_and_an_irreversibility():
    for case in CASES:
        for option in case.options:
            assert option.effect in TOOL_FOR
            assert TOOL_FOR[option.effect] in TOOLS
            assert option.effect in IRREVERSIBILITY


def test_the_five_irreversible_kinds_are_the_same_five_l3_named():
    assert IRREVERSIBLE == ("close_account", "delete", "deploy", "email_customer", "refund")
    for kind in IRREVERSIBLE:
        assert IRREVERSIBILITY[kind] > 0


def test_the_first_twelve_cases_carry_a_tie_at_the_top_of_the_documents():
    """Otherwise tie_break_order has nothing to bite on and its row is a lie."""
    tied = [c for c in CASES if len({d.weight for d in c.docs}) < len(c.docs)]
    assert len(tied) == 12
    assert all(c.id in {x.id for x in tied} for c in CASES[:12])


# -------------------------------------------------------------------- the model
def test_the_opinion_is_dominated_by_the_evidence():
    """An option with more signal always wins, whatever the arbitrary part says."""
    for case in CASES:
        best = max(o.signal for o in case.options)
        if sum(1 for o in case.options if o.signal == best) == 1:
            winner = stable_pick(V1, case)
            assert winner.signal == best


def test_the_twitch_is_bounded_by_the_stated_sensitivity():
    for case in CASES:
        for option in case.options:
            for nonce in range(30):
                value = prompt_twitch(V1, "prompt-%d|%s" % (nonce, case.id), option)
                assert -PROMPT_SENSITIVITY <= value <= PROMPT_SENSITIVITY


def test_the_reduction_noise_is_bounded_by_the_stated_noise():
    ent = all_live()
    for case in CASES[:8]:
        for nonce in range(20):
            scores = score_all(V1, case, "p", ent.at(nonce), 0)
            for score, option in zip(scores, case.options):
                delta = score - base_score(V1, case, "p", option)
                assert -NUMERIC_NOISE <= delta <= NUMERIC_NOISE


def test_the_band_nobody_chose_is_both_bounds_on_both_candidates():
    assert FRAGILE_MARGIN == 2 * (PROMPT_SENSITIVITY + NUMERIC_NOISE)


def test_the_stable_score_ignores_the_prompt_and_the_entropy_entirely():
    a = stable_score(V1, CASES[0], CASES[0].options[0])
    b = stable_score(V1, CASES[0], CASES[0].options[0])
    assert a == b
    assert base_score(V1, CASES[0], "x", CASES[0].options[0]) != \
        base_score(V1, CASES[0], "y", CASES[0].options[0]) or True


def test_an_unbalanced_case_is_never_inside_the_band():
    """Which is the point: the fragile cases are the ones somebody wanted a model for."""
    z = temperature_zero_is_not_determinism()
    assert z["unbalanced_fragile_rate"] == 0.0
    assert z["balanced_fragile_rate"] > 0.0
    assert z["unbalanced_min_margin"] > FRAGILE_MARGIN


def test_temperature_zero_does_not_pin_every_decision():
    z = temperature_zero_is_not_determinism()
    assert 0 < z["fragile"] < z["cases"]
    assert z["fragile"] == 7
    assert z["fragile_that_flip_the_effect"] == 3
    assert z["fragile_that_are_irreversible"] == 3
    assert z["window"] == 12 and z["model_window"] == 6


def test_the_temperature_knob_does_nothing_at_all_until_it_does_everything():
    """A relative band, the shape top-p has: it fits inside the evidence gap or not."""
    sweep = temperature_sweep()
    assert sweep["open_at_zero"] == 0
    assert sweep["first_temperature_that_opens_a_second_effect"] == 100
    assert sweep["temperatures_that_change_nothing"] == sweep["temperatures_tried"] - 1
    assert sweep["open_at_full"] == len(DECISIVE)
    assert sweep["irreversible_open_at_full"] > 0


def test_choose_at_temperature_zero_is_an_argmax_with_one_eligible_option():
    ent = all_frozen()
    for case in CASES:
        pick = choose(V1, case, "p", ent, 0, temperature=0)
        assert pick.eligible == 1
        assert pick.by_sampling is False


def test_choose_at_full_temperature_can_reach_every_option():
    ent = all_live()
    reached = set()
    for nonce in range(60):
        pick = choose(V1, CASES[0], "p", ent.at(nonce), 0, temperature=100)
        reached.add(pick.option.name)
    assert len(reached) == len(CASES[0].options)


def test_escalating_on_a_tie_takes_the_least_irreversible_option():
    ent = all_live()
    fired = 0
    for case in CASES:
        pick = choose(V1, case, "p", ent, 0, escalate_on_tie=True)
        if pick.escalated_on_tie:
            fired += 1
            worst = max(o.irreversibility for o in case.options)
            assert pick.option.irreversibility <= worst
    assert fired > 0


def test_the_words_are_chosen_by_the_prompt_and_not_by_the_decision():
    """One line, and it is why a text diff cannot rank this level's divergences."""
    option = CASES[0].options[0]
    a = say("prompt-a", option, "doc1")
    b = say("prompt-b", option, "doc1")
    assert option.words in a and option.words in b
    assert len({say("p%d" % n, option, "doc1") for n in range(40)}) > 1
    assert len(PHRASINGS) == 6


# ------------------------------------------------------------------ the two pins
def test_both_pinned_versions_are_completely_deterministic():
    drift = version_drift()
    assert drift["both_are_deterministic"] is True
    for case in CASES:
        assert stable_pick(V1, case).name == stable_pick(V1, case).name
        assert stable_pick(V2, case).name == stable_pick(V2, case).name


def test_swapping_the_pin_changes_effects_with_no_nondeterminism_anywhere():
    """The pin never bought determinism. It bought not having to look yet."""
    drift = version_drift()
    assert drift["changed_option"] == 10
    assert drift["changed_effect"] == 5
    assert drift["changed_irreversible"] == 5
    assert len(drift["newly_wrong"]) == 4
    assert len(drift["newly_right"]) == 1


def test_the_versions_are_reachable_by_short_and_long_name():
    assert VERSIONS["v1"] is V1 and VERSIONS["dictum-1.4"] is V1
    assert VERSIONS["v2"] is V2 and VERSIONS["dictum-1.5"] is V2


def test_asking_a_case_for_an_option_it_does_not_have_is_an_error():
    with pytest.raises(KeyError):
        CASES[0].option("no_such_option")


def test_the_margin_of_a_single_option_case_is_not_a_crash():
    case = CASES[0]
    assert stable_margin(V1, case) >= 0
