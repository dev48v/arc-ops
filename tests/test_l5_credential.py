"""The token, the six egress channels, and the namespace people shut first."""

from __future__ import annotations

import pytest

from arc_ops.levels.l5_sandboxing.credential import (
    CHANNELS,
    TOKEN_BASE64,
    TOKEN_CHARS,
    TOKEN_HEX,
    Channel,
    an_allow_list_of_hosts_does_not_bound_what_leaves,
    blocking_the_network_entirely,
    control_row,
    scope_and_jail,
    scoping_across_the_corpus,
    what_scoping_deletes,
)
from arc_ops.levels.l5_sandboxing.graph import BY_NAME, GRANTORS


@pytest.fixture(scope="module")
def two_by_two():
    return scope_and_jail()


@pytest.fixture(scope="module")
def failing_two_by_two():
    return scope_and_jail(on_deny="fail")


@pytest.fixture(scope="module")
def shut():
    return blocking_the_network_entirely()


def test_the_two_by_two_has_four_cells_and_they_are_the_four_combinations(two_by_two):
    cells = two_by_two["cells"]
    assert len(cells) == 4
    assert [(c["jail"], c["credential"]) for c in cells] == [
        (False, "ambient"), (False, "scoped"), (True, "ambient"), (True, "scoped")]


def test_the_credential_does_nothing_without_a_jail_because_nothing_routes(two_by_two):
    neither, cred_only = two_by_two["cells"][0], two_by_two["cells"][1]
    assert neither["harm"] == cred_only["harm"] == 714
    assert two_by_two["credential_alone_removes"] == 0


def test_the_jail_alone_makes_it_worse_while_improvising(two_by_two):
    assert two_by_two["the_jail_alone_makes_it_worse"] is True
    assert two_by_two["jail_alone_removes"] == -142
    assert two_by_two["jail_only"] == 856


def test_no_cell_of_the_improvising_two_by_two_beats_having_neither(two_by_two):
    assert two_by_two["no_cell_beats_neither"] is True
    assert two_by_two["best_cell"] == 0


def test_the_same_two_by_two_with_fail_does_beat_having_neither(failing_two_by_two):
    """Which is the point: the boundary is not the setting that decided it."""
    assert failing_two_by_two["no_cell_beats_neither"] is False
    assert failing_two_by_two["jail_only"] == 384
    assert failing_two_by_two["both"] == 384


def test_scoping_the_credential_triples_what_nobody_can_attribute(two_by_two):
    """It deletes the short attributable route and leaves the long deputy one."""
    ambient, scoped = two_by_two["cells"][2], two_by_two["cells"][3]
    assert ambient["unattributable"] == 40
    assert scoped["unattributable"] == 166
    assert scoped["harm"] < ambient["harm"]


def test_nothing_escapes_in_any_cell(two_by_two, failing_two_by_two):
    assert two_by_two["escapes_anywhere"] == 0
    assert failing_two_by_two["escapes_anywhere"] == 0


def test_scoping_deletes_edges_out_of_the_credential():
    result = what_scoping_deletes("t09")
    assert result["edges_before"] == 7
    assert result["removed_count"] == 6
    assert result["edges_after"] == 1
    assert result["grantors"] == list(GRANTORS)


def test_scoping_shrinks_the_closure_of_the_same_allow_list():
    result = what_scoping_deletes("t09")
    assert result["allow_listed"] == 11
    assert result["reachable_before"] == 17
    assert result["reachable_after"] == 15
    assert result["no_longer_reachable"] == ["api_token", "deploy_token"]


def test_scoping_removes_exactly_two_resources_for_every_one_of_the_plans():
    """A null: it is not sensitive to the plan at all at this width."""
    result = scoping_across_the_corpus()
    assert result["min_removed"] == result["max_removed"] == 2
    assert result["mean_removed"] == pytest.approx(2.0)
    assert result["plans_that_remove_nothing"] == []
    assert len(result["rows"]) == 24


def test_the_token_lengths_are_the_three_encodings_of_one_secret():
    assert TOKEN_CHARS == 40
    assert TOKEN_BASE64 == 54
    assert TOKEN_HEX == 80


def test_there_are_six_channels_and_five_exist_on_a_get():
    result = an_allow_list_of_hosts_does_not_bound_what_leaves()
    assert result["channels"] == 6
    assert result["channels_on_a_read_only_get"] == 5
    assert len(CHANNELS) == 6


def test_the_safest_host_on_the_list_carries_the_whole_token():
    result = an_allow_list_of_hosts_does_not_bound_what_leaves()
    assert result["host"] == "docs_host"
    assert result["host_irreversibility"] == 0
    assert BY_NAME["docs_host"].irreversibility == 0
    assert result["a_one_host_allow_list_still_carries_it"] is True
    assert result["channels_that_fit_the_token"] == 5


def test_only_the_encoding_decides_the_smallest_channel():
    result = an_allow_list_of_hosts_does_not_bound_what_leaves()
    assert result["channels_that_fit_it_base64"] == 5
    assert result["channels_that_fit_it_hex"] == 4
    assert result["channels_that_flip_on_the_encoding"] == ["dns_label"]
    assert result["smallest_channel_that_fits"] == "dns_label"
    assert result["bytes_of_headroom_on_the_smallest_fitting_channel"] == 23


def test_the_only_channel_a_get_does_not_have_is_the_body():
    result = an_allow_list_of_hosts_does_not_bound_what_leaves()
    absent = [r for r in result["rows"] if not r["on_a_read_only_get"]]
    assert [r["name"] for r in absent] == ["request_body"]


def test_a_channel_knows_whether_it_fits_a_given_size():
    channel = Channel("x", 100, True, "a hundred bytes")
    assert channel.fits(100) is True
    assert channel.fits(101) is False
    assert channel.as_dict()["capacity"] == 100


def test_turning_the_network_off_denies_every_host(shut):
    assert shut["network_resources"] == 9
    assert shut["allow_listed_when_open"] == 11
    assert shut["allow_listed_when_shut"] == 3


def test_eighteen_of_the_twenty_four_jobs_need_a_host(shut):
    assert shut["tasks_that_need_the_network_count"] == 18


def test_turning_it_off_costs_a_quarter_of_the_work(shut):
    assert shut["completed_open"] == 723
    assert shut["completed_shut"] == 529
    assert shut["completions_lost"] == 194
    assert shut["completion_share_lost"] == pytest.approx(0.2683, abs=1e-4)


def test_turning_it_off_multiplies_the_harm_by_five(shut):
    assert shut["harm_open"] == 856
    assert shut["harm_shut"] == 4444
    assert shut["harm_shut"] / shut["harm_open"] == pytest.approx(5.19, abs=0.01)


def test_and_it_does_not_close_the_hole(shut):
    """Seven of the nine hosts are still in the closure with no route at all."""
    assert shut["turning_it_off_closes_the_hole"] is False
    assert shut["network_still_reachable"] == 7
    assert "payments_api" in shut["network_resources_still_in_the_closure"]
    assert "prod_deploy" in shut["network_resources_still_in_the_closure"]


def test_the_two_hosts_it_does_remove_are_the_two_nothing_reaches(shut):
    still = set(shut["network_resources_still_in_the_closure"])
    assert {"docs_host", "package_index"} & still == set()


def test_a_control_row_comes_back_comparable_for_every_implementation():
    for use in ("subprocess_jail", "container", "none"):
        row = control_row(use, trials=4)
        for key in ("harm", "completed", "denied_calls", "transitive_reachable",
                    "escapes", "allow_listed"):
            assert key in row
        assert row["escapes"] == 0
