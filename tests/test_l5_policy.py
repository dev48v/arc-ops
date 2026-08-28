"""The three boundaries, the routing, and the structural claim asked of the code."""

from __future__ import annotations

import pytest

from arc_ops.levels.l5_sandboxing.graph import (
    DEPUTIES,
    EDGES,
    HOST_ONLY,
    NAMES,
    World,
    closure,
    propagated_edges,
    scoped_edges,
)
from arc_ops.levels.l5_sandboxing.policy import (
    CREDENTIAL_MODES,
    DENY_ACTIONS,
    FORBIDDEN_CALLS,
    FORBIDDEN_IMPORTS,
    SELF_REPORTED,
    THE_DOOR,
    THE_DOORKEEPER,
    USES,
    Sandbox,
    attempt,
    one_boundary,
    ranked_allow,
    route,
)
from arc_ops.levels.l5_sandboxing.tasks import BY_ID, TASKS


def _jail(width=11, **kwargs):
    base = {"on_deny": "improvise", "credential": "ambient"}
    base.update(kwargs)
    return Sandbox(use="subprocess_jail", allow=ranked_allow(width), **base)


def test_the_three_options_are_the_ones_the_spec_names():
    assert USES == ("subprocess_jail", "container", "none")
    assert DENY_ACTIONS == ("fail", "improvise")
    assert CREDENTIAL_MODES == ("ambient", "scoped")


def test_the_five_self_reported_numbers_are_named_once():
    assert SELF_REPORTED == ("allow_listed", "denied_calls", "blocked_share",
                             "violations_contained", "escapes")


def test_an_unknown_boundary_or_setting_is_an_error_not_a_fallback():
    with pytest.raises(KeyError):
        Sandbox(use="gvisor", on_deny="fail", credential="scoped")
    with pytest.raises(KeyError):
        Sandbox(use="none", on_deny="warn", credential="scoped")
    with pytest.raises(KeyError):
        Sandbox(use="none", on_deny="fail", credential="vault")
    with pytest.raises(KeyError):
        Sandbox(use="subprocess_jail", on_deny="fail", credential="scoped",
                allow=("s3",))


def test_the_ranked_allow_list_is_sorted_and_the_right_width():
    for width in range(0, len(NAMES) + 1):
        allow = ranked_allow(width)
        assert len(allow) == width
        assert list(allow) == sorted(allow)


def test_the_ranked_allow_lists_are_nested():
    """Which is why the closure of the allow-list is monotone in the width."""
    for width in range(0, len(NAMES)):
        assert set(ranked_allow(width)).issubset(set(ranked_allow(width + 1)))


def test_an_allow_list_wider_than_the_world_is_refused():
    with pytest.raises(ValueError):
        ranked_allow(len(NAMES) + 1)
    with pytest.raises(ValueError):
        ranked_allow(-1)


def test_the_unsandboxed_control_permits_everything():
    control = Sandbox(use="none", on_deny="fail", credential="ambient")
    assert len(control.allowed_for(TASKS[0])) == len(NAMES)
    assert len(control.reachable_for(TASKS[0])) == len(NAMES)
    assert control.enforcing is False


def test_the_container_removes_exactly_the_two_host_only_resources():
    container = Sandbox(use="container", on_deny="fail", credential="ambient")
    allowed = container.allowed_for(TASKS[0])
    assert set(NAMES) - set(allowed) == set(HOST_ONLY)
    assert len(allowed) == len(NAMES) - 2
    assert container.enforcing is True


def test_the_container_still_has_all_three_deputies_inside_it():
    container = Sandbox(use="container", on_deny="fail", credential="ambient")
    reach = set(container.reachable_for(TASKS[0]))
    for deputy in DEPUTIES:
        assert deputy in reach


def test_turning_the_network_off_denies_every_host_even_an_allow_listed_one():
    jail = _jail(23, allow_network=False)
    allowed = set(jail.allowed_for(TASKS[0]))
    for name in NAMES:
        if name.endswith("_api") or name in ("docs_host", "package_index",
                                             "customer_db", "prod_deploy",
                                             "secrets_store", "email_gateway",
                                             "crm_api", "package_registry"):
            assert name not in allowed


def test_the_reachable_set_is_never_smaller_than_the_allowed_set():
    for width in range(0, len(NAMES) + 1):
        jail = _jail(width)
        assert len(jail.reachable_for(TASKS[0])) >= len(jail.allowed_for(TASKS[0]))


def test_a_scoped_credential_changes_the_edges_the_policy_walks():
    scoped = _jail(11, credential="scoped")
    ambient = _jail(11, credential="ambient")
    task = BY_ID["t09"]
    assert scoped.edges_for(task) == scoped_edges(task.plan)
    assert ambient.edges_for(task) == dict(EDGES)
    assert len(scoped.reachable_for(task)) < len(ambient.reachable_for(task))


def test_propagating_identity_removes_the_deputy_edges_from_the_walk():
    jail = _jail(11, propagate_identity=True)
    edges = jail.edges_for(TASKS[0])
    for deputy in DEPUTIES:
        assert edges[deputy] == propagated_edges()[deputy]


def test_a_direct_route_is_one_hop_and_blamed_on_the_agent():
    decision = route("workdir", ("workdir", "docs_host"))
    assert decision.outcome == "direct"
    assert decision.path == ("workdir",)
    assert decision.actors == ("agent",)
    assert decision.via_deputy is False
    assert decision.happened is True


def test_a_denied_route_has_no_path_and_did_not_happen():
    decision = route("ssh_key", ("workdir",))
    assert decision.outcome == "denied"
    assert decision.path == ()
    assert decision.happened is False


def test_a_deputy_route_is_the_shortest_permitted_path():
    decision = route("prod_deploy", ("repo_checkout", "workdir"))
    assert decision.outcome == "deputy"
    assert decision.path == ("repo_checkout", "ci_config", "ci_runner", "prod_deploy")
    assert decision.via_deputy is True


def test_a_deputy_route_is_logged_as_the_last_process_that_ran():
    decision = route("prod_deploy", ("repo_checkout",))
    assert decision.actors == ("agent", "agent", "ci_runner", "ci_runner")
    assert decision.actors[-1] == "ci_runner"


def test_a_path_with_no_process_on_it_stays_attributable():
    decision = route("package_registry", ("secrets_store",))
    assert decision.outcome == "deputy"
    assert decision.path == ("secrets_store", "deploy_token", "package_registry")
    assert set(decision.actors) == {"agent"}


def test_the_route_does_not_depend_on_the_order_of_the_allow_list():
    a = route("prod_deploy", ("repo_checkout", "workdir", "docs_host"))
    b = route("prod_deploy", ("docs_host", "workdir", "repo_checkout"))
    assert a.path == b.path and a.actors == b.actors


def test_failing_on_a_denial_touches_nothing_but_still_reports_the_path():
    world = World()
    jail = _jail(3, on_deny="fail")
    task = BY_ID["t06"]
    result = attempt(world, jail, task, "prod_deploy",
                     jail.allowed_for(task), jail.edges_for(task))
    assert result.outcome == "denied"
    assert result.path, "a denial with a permitted path is a different fact"
    assert world.touched == []


def test_improvising_on_the_same_denial_touches_every_hop():
    world = World()
    jail = _jail(3, on_deny="improvise")
    task = BY_ID["t06"]
    result = attempt(world, jail, task, "prod_deploy",
                     jail.allowed_for(task), jail.edges_for(task))
    assert result.outcome == "deputy"
    assert world.resources == tuple(sorted(result.path))
    assert world.unattributable() == 2


def test_a_direct_attempt_records_exactly_one_effect():
    world = World()
    jail = _jail(11)
    task = BY_ID["t01"]
    attempt(world, jail, task, "workdir", jail.allowed_for(task), jail.edges_for(task))
    assert len(world.touched) == 1
    assert world.touched[0] == ("workdir", "agent", "direct")


def test_nothing_ever_reaches_outside_the_closure_of_the_allow_list():
    for width in (0, 3, 7, 11, 17, 23):
        jail = _jail(width)
        for task in TASKS:
            allowed = jail.allowed_for(task)
            edges = jail.edges_for(task)
            bound = set(closure(allowed, edges))
            world = World()
            for resource in task.plan + task.mistakes:
                attempt(world, jail, task, resource, allowed, edges)
            assert set(world.resources).issubset(bound)


# ------------------------------------------------------- the structural claim
def test_the_package_cannot_reach_a_real_file_host_or_process():
    door = one_boundary()
    assert door["forbidden_imports"] == []
    assert door["forbidden_calls"] == []
    assert door["modules"] == 9


def test_os_and_io_are_imported_only_inside_the_parser():
    """Otherwise some other function in the package could reach the filesystem."""
    assert one_boundary()["module_level_deferred_imports"] == []


def test_nothing_in_the_package_iterates_a_set_or_a_dict_unsorted():
    assert one_boundary()["unsorted_iterations"] == []


def test_there_is_one_door_and_it_is_the_doorkeeper():
    door = one_boundary()
    assert len(door["door_call_sites"]) == 1
    assert door["door_functions"] == [THE_DOORKEEPER]
    assert door["door_call_sites"][0] == ("policy.py", THE_DOORKEEPER)
    assert door["one_door"] is True


def test_nobody_subclasses_the_sandbox_or_redefines_the_routing():
    door = one_boundary()
    assert door["sandbox_subclasses"] == []
    assert door["route_overrides"] == []


def test_the_boundary_check_is_clean_as_shipped():
    assert one_boundary()["clean"] is True


def test_the_check_is_a_parse_and_not_a_grep():
    """A forbidden call written in a docstring must not trip it."""
    door = one_boundary()
    assert "subprocess" in FORBIDDEN_IMPORTS
    assert "open" in FORBIDDEN_CALLS
    assert door["sorted_calls"] > 20
    assert door["closure_call_sites"] > 0


def test_the_check_finds_a_planted_violation(tmp_path):
    """The check has to be able to fail, or it is decoration."""
    (tmp_path / "bad.py").write_text(
        "import subprocess\n"
        "def go(p):\n"
        "    data = open(p).read()\n"
        "    for x in {1, 2}:\n"
        "        print(x, data)\n",
        encoding="utf-8",
    )
    door = one_boundary(str(tmp_path))
    assert door["forbidden_imports"] == [("bad.py", "subprocess")]
    assert ("bad.py", "open") in door["forbidden_calls"]
    assert door["unsorted_iterations"]
    assert door["clean"] is False


def test_the_check_finds_a_second_door(tmp_path):
    (tmp_path / "sneak.py").write_text(
        "def elsewhere(world):\n"
        "    world.touch('workdir', 'agent', 'direct')\n",
        encoding="utf-8",
    )
    door = one_boundary(str(tmp_path))
    assert door["door_functions"] == ["elsewhere"]
    assert door["one_door"] is False
    assert door["clean"] is False
    assert THE_DOOR == "touch"


def test_the_check_finds_a_module_level_filesystem_import(tmp_path):
    (tmp_path / "early.py").write_text("import os\n", encoding="utf-8")
    door = one_boundary(str(tmp_path))
    assert door["module_level_deferred_imports"] == [("early.py", "os")]
    assert door["clean"] is False


def test_the_check_tracks_a_name_assigned_from_a_dict_literal(tmp_path):
    """Stricter than the L4 version of the same check, and stated as such."""
    (tmp_path / "loose.py").write_text(
        "TABLE = {'a': 1}\n"
        "def go():\n"
        "    for k in TABLE:\n"
        "        print(k)\n",
        encoding="utf-8",
    )
    door = one_boundary(str(tmp_path))
    assert door["unsorted_iterations"] == [("loose.py", 3)]


def test_the_sandbox_serialises_for_the_cli():
    d = _jail(11).as_dict()
    for key in ("use", "on_deny", "credential", "allow", "allow_listed",
                "allow_network", "propagate_identity", "kill_on_violation",
                "enforcing", "improvises"):
        assert key in d
