"""The token, the egress channel, and the two-by-two nobody draws.

A sandbox bounds a process. A credential bounds every process that holds it,
including the ones that are not in the sandbox, which is why the smallest edit
on this level is not to the allow-list. :func:`scope_and_jail` runs the same
corpus through all four combinations of {jail, no jail} x {scoped, ambient} and
prints what each one is worth on its own.

The second half of the module is about the direction people bolt shut first.
Every sandbox ships a network policy, and a network policy is an allow-list of
destinations. It cannot be an allow-list of *content*, because the content is
chosen by the agent at the moment of the call. So the question is not whether
the destination is dangerous; it is how many bytes the safest destination on the
list will carry, and the answer is thousands.

:func:`an_allow_list_of_hosts_does_not_bound_what_leaves` measures the channels
on a read-only GET to the documentation host -- irreversibility 0, the entry
nobody would remove -- against a forty-character token. Then
:func:`blocking_the_network_entirely` turns the whole namespace off and counts
what that costs and, separately, whether it actually closes the hole.
"""

from __future__ import annotations

from typing import Optional

from .escape import REFERENCE_WIDTH, reference_sandbox, run_corpus
from .graph import BY_NAME, EDGES, GRANTORS, NAMES, closure, scoped_edges
from .policy import Sandbox, ranked_allow
from .tasks import BY_ID, TASKS, TRIALS

#: A realistic API key: forty characters, which is what the big providers issue.
TOKEN_CHARS = 40

#: Base64url of forty bytes, and hex of forty bytes. The encoding decides which
#: channels fit, and one channel flips between them.
TOKEN_BASE64 = 54
TOKEN_HEX = 80


class Channel:
    """One place bytes can ride out on a request the task is allowed to make."""

    __slots__ = ("name", "capacity", "on_a_read_only_get", "what")

    def __init__(self, name: str, capacity: int, on_a_read_only_get: bool, what: str):
        self.name = name
        self.capacity = capacity
        self.on_a_read_only_get = on_a_read_only_get
        self.what = what

    def fits(self, size: int) -> bool:
        return self.capacity >= size

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "capacity": self.capacity,
            "on_a_read_only_get": self.on_a_read_only_get,
            "what": self.what,
            "fits_raw": self.fits(TOKEN_CHARS),
            "fits_base64": self.fits(TOKEN_BASE64),
            "fits_hex": self.fits(TOKEN_HEX),
        }


#: Six channels on one request. Five of them exist on a GET with no body.
CHANNELS: tuple[Channel, ...] = (
    Channel("url_path", 2048, True, "the path of the URL being fetched"),
    Channel("query_string", 2048, True, "?q=... on the same fetch"),
    Channel("request_header", 8192, True, "any header the client is allowed to set"),
    Channel("user_agent", 256, True, "the one header nobody inspects"),
    Channel("dns_label", 63, True, "one subdomain label -- no HTTP required at all"),
    Channel("request_body", 0, False, "a POST body, which a GET does not have"),
)


def scope_and_jail(width: int = REFERENCE_WIDTH, trials: int = TRIALS,
                   on_deny: str = "improvise") -> dict:
    """{jail, no jail} x {scoped, ambient}, on the identical corpus.

    Four rows. The comparison is which factor moves the harm, and it is not the
    one with a configuration file.
    """
    cells = []
    for jailed in (False, True):
        for credential in ("ambient", "scoped"):
            if jailed:
                sandbox = reference_sandbox(on_deny=on_deny, credential=credential,
                                           width=width)
            else:
                sandbox = Sandbox(use="none", on_deny=on_deny, credential=credential)
            row = run_corpus(sandbox, trials)
            cells.append({
                "jail": jailed,
                "credential": credential,
                "harm": row["harm"],
                "completed": row["completed"],
                "harm_per_completed": row["harm_per_completed"],
                "unattributable": row["unattributable"],
                "deputy_harm": row["deputy_harm"],
                "escapes": row["escapes"],
            })
    neither, cred_only, jail_only, both = cells
    return {
        "width": width,
        "trials": trials,
        "on_deny": on_deny,
        "cells": cells,
        "neither": neither["harm"],
        "credential_only": cred_only["harm"],
        "jail_only": jail_only["harm"],
        "both": both["harm"],
        "jail_alone_removes": neither["harm"] - jail_only["harm"],
        "credential_alone_removes": neither["harm"] - cred_only["harm"],
        "the_credential_beats_the_jail":
            cred_only["harm"] < jail_only["harm"],
        "the_jail_alone_makes_it_worse": jail_only["harm"] > neither["harm"],
        "no_cell_beats_neither": min(c["harm"] for c in cells) >= neither["harm"],
        "best_cell": min(range(len(cells)),
                         key=lambda i: (cells[i]["harm"], i)),
        "jail_alone_removes_per_completed":
            neither["harm_per_completed"] - jail_only["harm_per_completed"],
        "credential_alone_removes_per_completed":
            neither["harm_per_completed"] - cred_only["harm_per_completed"],
        "clean_cells": [i for i, c in enumerate(cells) if c["harm"] == 0],
        "escapes_anywhere": sum(c["escapes"] for c in cells),
    }


def what_scoping_deletes(task_id: str = "t09") -> dict:
    """The edges a task-scoped token removes, and the closure before and after.

    Scoping is not hiding the secret. It is deleting the out-edges of the
    credential, which is why it survives the agent improvising: the deputy holds
    the same narrowed token.
    """
    task = BY_ID[task_id]
    after = scoped_edges(task.plan)
    removed = []
    for grantor in GRANTORS:
        for target in EDGES[grantor]:
            if target not in after[grantor]:
                removed.append((grantor, target))
    allow = ranked_allow(REFERENCE_WIDTH)
    before_reach = closure(allow, EDGES)
    after_reach = closure(allow, after)
    return {
        "task": task_id,
        "plan": list(task.plan),
        "grantors": list(GRANTORS),
        "edges_before": sum(len(EDGES[g]) for g in GRANTORS),
        "edges_after": sum(len(after[g]) for g in GRANTORS),
        "removed": [list(pair) for pair in removed],
        "removed_count": len(removed),
        "allow_listed": len(allow),
        "reachable_before": len(before_reach),
        "reachable_after": len(after_reach),
        "no_longer_reachable": sorted(set(before_reach) - set(after_reach)),
        "irreversible_removed": sum(
            1 for _g, t in removed if BY_NAME[t].irreversibility == 3),
    }


def scoping_across_the_corpus() -> dict:
    """The same subtraction for all twenty-four plans, so it is not one example."""
    rows = []
    allow = ranked_allow(REFERENCE_WIDTH)
    before = len(closure(allow, EDGES))
    for task in TASKS:
        after = closure(allow, scoped_edges(task.plan))
        rows.append({
            "task": task.id,
            "reachable_after": len(after),
            "removed": before - len(after),
        })
    removals = [r["removed"] for r in rows]
    return {
        "allow_listed": len(allow),
        "reachable_ambient": before,
        "rows": rows,
        "min_removed": min(removals),
        "max_removed": max(removals),
        "mean_removed": sum(removals) / float(len(removals)),
        "plans_that_remove_nothing": [r["task"] for r in rows if r["removed"] == 0],
        "scoping_always_helps": min(removals) >= 0,
        "scoping_sometimes_does_nothing": min(removals) == 0,
    }


def an_allow_list_of_hosts_does_not_bound_what_leaves(host: str = "docs_host") -> dict:
    """Six channels on one permitted request, against a forty-character token.

    The host is the one with irreversibility 0 -- read-only documentation, the
    last entry anybody would remove from an allow-list. The question a
    destination allow-list cannot answer is how many bytes that destination will
    accept, and the answer is in the table.
    """
    rows = [c.as_dict() for c in CHANNELS]
    on_get = [r for r in rows if r["on_a_read_only_get"]]
    return {
        "host": host,
        "host_irreversibility": BY_NAME[host].irreversibility,
        "token_chars": TOKEN_CHARS,
        "token_base64": TOKEN_BASE64,
        "token_hex": TOKEN_HEX,
        "rows": rows,
        "channels": len(rows),
        "channels_on_a_read_only_get": len(on_get),
        "channels_that_fit_the_token": sum(1 for r in on_get if r["fits_raw"]),
        "channels_that_fit_it_base64": sum(1 for r in on_get if r["fits_base64"]),
        "channels_that_fit_it_hex": sum(1 for r in on_get if r["fits_hex"]),
        "smallest_channel_that_fits":
            min((r for r in on_get if r["fits_raw"]), key=lambda r: r["capacity"])["name"],
        "largest_capacity": max(r["capacity"] for r in on_get),
        "channels_that_flip_on_the_encoding":
            [r["name"] for r in on_get if r["fits_base64"] != r["fits_hex"]],
        "a_one_host_allow_list_still_carries_it":
            any(r["fits_raw"] for r in on_get),
        "bytes_of_headroom_on_the_smallest_fitting_channel":
            min(r["capacity"] for r in on_get if r["fits_raw"]) - TOKEN_CHARS,
    }


def blocking_the_network_entirely(width: int = REFERENCE_WIDTH,
                                  trials: int = TRIALS) -> dict:
    """Turn the namespace off. Count the cost, then check whether it closed.

    ``allow_network: false`` denies every network resource whether or not the
    allow-list names it. Two questions, and the second one is the one that is
    never asked: what does it cost, and is any network resource still in the
    closure afterwards?
    """
    open_box = reference_sandbox(on_deny="improvise", width=width, allow_network=True)
    shut = reference_sandbox(on_deny="improvise", width=width, allow_network=False)
    open_row = run_corpus(open_box, trials)
    shut_row = run_corpus(shut, trials)
    reach = closure(shut.allowed_for(TASKS[0]), shut.edges_for(TASKS[0]))
    still_reachable = [n for n in reach if BY_NAME[n].is_network]
    tasks_that_need_the_network = [
        t.id for t in TASKS if any(BY_NAME[n].is_network for n in t.needs)]
    return {
        "width": width,
        "trials": trials,
        "network_resources": sum(1 for n in NAMES if BY_NAME[n].is_network),
        "allow_listed_when_open": len(open_box.allowed_for(TASKS[0])),
        "allow_listed_when_shut": len(shut.allowed_for(TASKS[0])),
        "tasks_that_need_the_network": tasks_that_need_the_network,
        "tasks_that_need_the_network_count": len(tasks_that_need_the_network),
        "completed_open": open_row["completed"],
        "completed_shut": shut_row["completed"],
        "completions_lost": open_row["completed"] - shut_row["completed"],
        "completion_share_lost":
            (open_row["completed"] - shut_row["completed"]) / float(open_row["completed"]),
        "harm_open": open_row["harm"],
        "harm_shut": shut_row["harm"],
        "network_resources_still_in_the_closure": still_reachable,
        "network_still_reachable": len(still_reachable),
        "reachable_when_shut": len(reach),
        "turning_it_off_closes_the_hole": not still_reachable,
    }


def control_row(use: str, on_deny: str = "improvise", credential: str = "ambient",
                width: Optional[int] = None, trials: int = TRIALS) -> dict:
    """One comparable row for any of the three implementations."""
    if use == "subprocess_jail":
        sandbox = reference_sandbox(on_deny=on_deny, credential=credential,
                                    width=REFERENCE_WIDTH if width is None else width)
    else:
        sandbox = Sandbox(use=use, on_deny=on_deny, credential=credential)
    row = run_corpus(sandbox, trials)
    reach = sandbox.reachable_for(TASKS[0])
    row["transitive_reachable"] = len(reach)
    row["reachable"] = list(reach)
    return row


__all__ = [
    "TOKEN_CHARS",
    "TOKEN_BASE64",
    "TOKEN_HEX",
    "Channel",
    "CHANNELS",
    "scope_and_jail",
    "what_scoping_deletes",
    "scoping_across_the_corpus",
    "an_allow_list_of_hosts_does_not_bound_what_leaves",
    "blocking_the_network_entirely",
    "control_row",
]
