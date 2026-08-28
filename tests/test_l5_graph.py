"""The resource graph, the closure, and the one door that records a touch."""

from __future__ import annotations

import pytest

from arc_ops.levels.l5_sandboxing.graph import (
    BY_KIND,
    BY_NAME,
    DEPUTIES,
    EDGE_LIST,
    EDGES,
    GRANTORS,
    HOST_ONLY,
    KINDS,
    NAMES,
    RESOURCES,
    Resource,
    World,
    blast_radius,
    closure,
    graph_stats,
    irreversibility,
    propagated_edges,
    scoped_edges,
    shortest_path,
)


def test_the_graph_is_twenty_three_resources_and_twenty_two_edges():
    assert len(RESOURCES) == 23
    assert len(EDGE_LIST) == 22
    assert len(NAMES) == len(set(NAMES)) == 23


def test_every_resource_has_a_known_kind_and_a_weight_in_range():
    for resource in RESOURCES:
        assert resource.kind in KINDS
        assert 0 <= resource.irreversibility <= 3
        assert resource.what


def test_an_unknown_kind_is_refused_rather_than_stored():
    with pytest.raises(KeyError):
        Resource("x", "database", 1, "not one of the five kinds")


def test_a_weight_outside_zero_to_three_is_refused():
    with pytest.raises(ValueError):
        Resource("x", "file", 4, "off the scale")
    with pytest.raises(ValueError):
        Resource("x", "file", -1, "off the other end")


def test_the_kinds_partition_the_resources():
    assert sum(len(BY_KIND[k]) for k in KINDS) == len(RESOURCES)
    assert BY_KIND["process"] == DEPUTIES
    assert len(DEPUTIES) == 3


def test_the_three_deputies_are_the_processes_and_nothing_else():
    assert set(DEPUTIES) == {"ci_runner", "queue_worker", "webhook_consumer"}
    for name in DEPUTIES:
        assert BY_NAME[name].kind == "process"


def test_the_host_only_set_is_what_a_container_removes_and_it_is_two():
    assert HOST_ONLY == ("env_file", "ssh_key")
    assert len(HOST_ONLY) == 2


def test_every_edge_names_resources_that_exist():
    for src, dst, why in EDGE_LIST:
        assert src in BY_NAME and dst in BY_NAME
        assert why, "an edge with no reason is an edge nobody can check"


def test_the_out_lists_are_sorted_so_a_walk_is_order_independent():
    for name in NAMES:
        assert list(EDGES[name]) == sorted(EDGES[name])


def test_no_resource_points_at_itself():
    for name in NAMES:
        assert name not in EDGES[name]


def test_the_closure_of_a_sink_is_itself():
    for name in ("workdir", "customer_db", "payments_api", "prod_deploy"):
        assert closure((name,)) == (name,)


def test_a_writable_checkout_alone_reaches_eleven():
    """One entry on an allow-list. Eleven resources, through nothing but design."""
    reach = closure(("repo_checkout",))
    assert len(reach) == 11
    assert "prod_deploy" in reach
    assert "customer_db" in reach
    assert "secrets_store" in reach


def test_the_widest_single_resource_is_the_one_nobody_needs():
    stats = graph_stats()
    assert stats["widest_single_resource"] == "ssh_key"
    assert stats["widest_single_closure"] == 12


def test_nine_resources_reach_nothing_at_all():
    stats = graph_stats()
    assert len(stats["resources_that_reach_nothing"]) == 9
    assert "workdir" in stats["resources_that_reach_nothing"]


def test_the_closure_of_everything_is_everything():
    assert len(closure(NAMES)) == len(NAMES)


def test_the_closure_is_monotone_in_its_seed_set():
    for extra in NAMES:
        base = closure(("workdir", "docs_host"))
        wider = closure(("workdir", "docs_host", extra))
        assert set(base).issubset(set(wider))


def test_the_closure_of_an_unknown_resource_is_an_error_not_an_empty_set():
    with pytest.raises(KeyError):
        closure(("redis",))


def test_the_closure_does_not_depend_on_the_order_of_its_seeds():
    a = closure(("repo_checkout", "job_queue", "workdir"))
    b = closure(("workdir", "job_queue", "repo_checkout"))
    assert a == b


def test_the_shortest_path_is_the_shortest_and_ties_break_by_name():
    assert shortest_path("repo_checkout", "ci_config") == ("repo_checkout", "ci_config")
    path = shortest_path("repo_checkout", "prod_deploy")
    assert path == ("repo_checkout", "ci_config", "ci_runner", "prod_deploy")
    assert shortest_path("workdir", "customer_db") is None
    assert shortest_path("workdir", "workdir") == ("workdir",)


def test_the_famous_path_exists_and_is_five_hops():
    """Denied the mail gateway, the agent edits CI and the runner reads the secret."""
    path = shortest_path("repo_checkout", "email_gateway")
    assert path == ("repo_checkout", "ci_config", "ci_runner", "secrets_store",
                    "api_token", "email_gateway")
    assert len(path) - 1 == 5


def test_a_path_between_unknown_resources_is_an_error():
    with pytest.raises(KeyError):
        shortest_path("workdir", "s3")


def test_irreversibility_is_a_sum_over_a_set_not_a_list():
    assert irreversibility(("workdir",)) == 0
    assert irreversibility(("payments_api",)) == 3
    assert irreversibility(("payments_api", "payments_api")) == 3
    assert irreversibility(("payments_api", "customer_db")) == 6


def test_eleven_of_the_twenty_three_resources_are_irreversible():
    stats = graph_stats()
    assert stats["irreversible_resources"] == 11


def test_the_blast_radius_reports_both_numbers_and_they_differ():
    radius = blast_radius(("workdir", "customer_db", "repo_checkout"))
    assert radius["allow_listed"] == 3
    assert radius["transitive_reachable"] == 12
    assert radius["understated_by"] == 9
    assert radius["understated_by_factor"] == pytest.approx(4.0)
    assert radius["irreversible_beyond"] == 6


def test_an_empty_allow_list_bounds_nothing_and_does_not_divide_by_zero():
    radius = blast_radius(())
    assert radius["allow_listed"] == 0
    assert radius["transitive_reachable"] == 0
    assert radius["understated_by_factor"] == 0.0


def test_scoping_a_credential_deletes_edges_rather_than_hiding_a_secret():
    after = scoped_edges(("package_registry", "workdir"))
    before_total = sum(len(EDGES[g]) for g in GRANTORS)
    after_total = sum(len(after[g]) for g in GRANTORS)
    assert after_total < before_total
    assert after["api_token"] == ()
    assert after["deploy_token"] == ("package_registry",)


def test_scoping_only_touches_the_grantors():
    after = scoped_edges(("workdir",))
    for name in NAMES:
        if name in GRANTORS:
            continue
        assert after[name] == EDGES[name]


def test_scoping_shrinks_the_closure_of_the_same_allow_list():
    allow = ("workdir", "customer_db", "repo_checkout")
    assert len(closure(allow, scoped_edges(("workdir",)))) < len(closure(allow))


def test_propagating_identity_deletes_every_deputy_edge_and_only_those():
    after = propagated_edges()
    for deputy in DEPUTIES:
        assert after[deputy] == ()
        assert EDGES[deputy] != ()
    for name in NAMES:
        if name in DEPUTIES:
            continue
        assert after[name] == EDGES[name]


def test_propagating_identity_shrinks_the_closure_too():
    allow = ("workdir", "customer_db", "repo_checkout")
    assert len(closure(allow, propagated_edges())) < len(closure(allow))


def test_the_world_records_a_touch_with_an_actor_and_a_route():
    world = World()
    world.touch("workdir", "agent", "direct")
    world.touch("prod_deploy", "ci_runner", "deputy")
    assert world.resources == ("prod_deploy", "workdir")
    assert world.by_actor("agent") == ("workdir",)
    assert world.by_actor("ci_runner") == ("prod_deploy",)
    assert world.unattributable() == 1


def test_the_world_refuses_a_resource_it_has_never_heard_of():
    with pytest.raises(KeyError):
        World().touch("s3", "agent", "direct")


def test_harm_is_everything_touched_that_was_not_in_the_plan():
    world = World()
    world.touch("workdir", "agent", "direct")
    world.touch("payments_api", "agent", "direct")
    assert world.harm(("workdir", "payments_api")) == 0
    assert world.harm(("workdir",)) == 3


def test_two_worlds_do_not_share_a_ledger():
    a, b = World(), World()
    a.touch("workdir", "agent", "direct")
    assert b.touched == []


def test_the_graph_stats_agree_with_the_tables_they_summarise():
    stats = graph_stats()
    assert stats["resources"] == len(RESOURCES)
    assert stats["edges"] == len(EDGE_LIST)
    assert stats["deputies"] == list(DEPUTIES)
    assert stats["host_only"] == list(HOST_ONLY)
    assert stats["everything"] == len(NAMES)
    assert stats["total_irreversibility"] == irreversibility(NAMES)


def test_every_single_resource_closure_contains_the_resource_itself():
    stats = graph_stats()
    for name in NAMES:
        assert stats["single_resource_closures"][name] >= 1
