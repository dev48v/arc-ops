"""``arc-ops levels`` / ``arc-ops l0`` / ``arc-ops config``."""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

from . import __version__
from .config import DEFAULT_PATH, load
from .levels.l0_idempotency.demo import main as l0_demo
from .levels.l1_retry_budgets.demo import main as l1_demo
from .levels.l2_cost_caps.demo import main as l2_demo
from .levels.l2_cost_caps.run import REFERENCE_RUN
from .levels.l3_approval_gates.demo import main as l3_demo
from .levels.l3_approval_gates.gate import one_door
from .levels.l4_determinism.demo import main as l4_demo
from .levels.l4_determinism.entropy import one_clock
from .levels.l5_sandboxing.demo import main as l5_demo
from .levels.l5_sandboxing.policy import one_boundary
from .levels.l6_audit_trails.demo import main as l6_demo
from .levels.l6_audit_trails.recorder import one_record
from .levels.l7_queues.demo import main as l7_demo
from .levels.l7_queues.locks import one_lease
from .levels.l8_incident_response.demo import main as l8_demo
from .levels.l8_incident_response.switch import one_switch
from .registry import LEVELS, build


def _levels() -> int:
    for spec in LEVELS:
        mark = "built" if spec.built else "planned"
        print("L%d  %-22s [%s]" % (spec.index, spec.title, mark))
        print("     %s" % spec.question)
        if spec.options:
            print("     options: %s (default %s)" % (", ".join(spec.options), spec.default))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="arc-ops", description="Arc Ops - run agents safely.")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--config", default=DEFAULT_PATH)
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("levels", help="list the nine levels and what is built")
    sub.add_parser("config", help="print the parsed config")
    sub.add_parser("l0", help="run every L0 measurement")
    sub.add_parser("l1", help="run every L1 measurement")
    sub.add_parser("l2", help="run every L2 measurement")
    sub.add_parser("l3", help="run every L3 measurement")
    sub.add_parser("l4", help="run every L4 measurement")
    sub.add_parser("l5", help="run every L5 measurement")
    sub.add_parser("l6", help="run every L6 measurement")
    sub.add_parser("l7", help="run every L7 measurement")
    sub.add_parser("l8", help="run every L8 measurement")

    args = parser.parse_args(argv)
    if args.command == "levels":
        return _levels()
    if args.command == "config":
        cfg = load(args.config)
        for key in sorted(cfg):
            print("%s: %s" % (key, cfg[key]))
        store = build(0, cfg)
        print("\nl0 store  -> %s(window_seconds=%s)"
              % (type(store).__name__, store.window_seconds))
        policy = build(1, cfg)
        print("l1 policy -> %s" % policy.as_dict())
        print("l1 fleet ceiling at 100 req/tick -> %.1f  (the per-call limit alone allows %.1f)"
              % (policy.fleet_ceiling(100.0), 100.0 * (1 + policy.max_retries)))
        cost = build(2, cfg)
        print("l2 policy -> %s" % cost.as_dict())
        print("l2 ceiling %d checked at %s -> worst case %d + %d, because the largest "
              "indivisible billing unit of the reference run cannot be stopped once it "
              "has started"
              % (cost.max_cost_cents, cost.check_at, cost.max_cost_cents,
                 REFERENCE_RUN.largest_unit))
        gate = build(3, cfg)
        print("l3 policy -> %s" % gate.as_dict())
        door = one_door()
        print("l3 rung %d binds %s; %d line in the package reaches the world, in %s(), "
              "and %d irreversible kind(s) are not covered by this policy"
              % (gate.rung, ", ".join(gate.gate_class.BINDS) or "nothing",
                 door["commit_call_sites"], ", ".join(door["in_functions"]),
                 len(gate.uncovered_kinds())))
        replay = build(4, cfg)
        print("l4 policy -> %s" % replay.as_dict())
        clock = one_clock()
        print("l4 key %r with on_miss %r; %d modules parsed, %d unsorted iterations, "
              "%d forbidden imports, %d entropy draw sites -- and %d source(s) this "
              "policy leaves live"
              % (replay.key, replay.on_miss, clock["modules"],
                 len(clock["unsorted_iterations"]), len(clock["forbidden_imports"]),
                 clock["entropy_call_sites"], len(replay.uncovered_sources())))
        jail = build(5, cfg)
        print("l5 policy -> %s" % jail.as_dict())
        boundary = one_boundary()
        print("l5 allow-list %d bounds %d resources (%+d beyond it, %d unsandboxed "
              "deputies inside); %d modules parsed, %d call site(s) on World.touch in "
              "%s, %d forbidden imports, %d unsorted iterations"
              % (len(jail.allowed()), len(jail.reachable()), jail.understated_by(),
                 len(jail.uncovered_deputies()), boundary["modules"],
                 len(boundary["door_call_sites"]), ", ".join(boundary["door_functions"]),
                 len(boundary["forbidden_imports"]),
                 len(boundary["unsorted_iterations"])))
        book = build(6, cfg)
        print("l6 policy -> %s" % book.as_dict())
        pen = one_record()
        print("l6 schema of %d fields declares %d term(s) and can read %d; %d "
              "modules parsed, %d call site(s) on Journal.write in %s, %d "
              "forbidden imports, %d unsorted iterations, reconstructor blind: %s"
              % (len(book.declared()), len(book.usable_terms()) + len(book.blind_terms()),
                 len(book.usable_terms()), pen["modules"], len(pen["pen_call_sites"]),
                 ", ".join(pen["pen_functions"]), len(pen["forbidden_imports"]),
                 len(pen["unsorted_iterations"]), pen["the_reconstructor_is_blind"]))
        queue = build(7, cfg)
        print("l7 policy -> %s" % queue.as_dict())
        gate = one_lease()
        print("l7 lease %ds over %d workers redelivers %d task(s) on an idle "
              "crash-free system; %d modules parsed, %d call site(s) taking a "
              "message in %s, %d call site(s) changing the world in %s, %d "
              "forbidden imports, %d unsorted iterations, no concurrency here: %s"
              % (queue.effective_lease, queue.workers,
                 queue.false_redelivery_floor(), gate["modules"],
                 len(gate["door_call_sites"]), ", ".join(gate["door_functions"]),
                 len(gate["write_call_sites"]), ", ".join(gate["write_functions"]),
                 len(gate["forbidden_imports"]), len(gate["unsorted_iterations"]),
                 gate["there_is_no_concurrency_here"]))
        siren = build(8, cfg)
        print("l8 policy -> %s" % siren.as_dict())
        switch = one_switch()
        print("l8 confirm window %d at threshold %d never hears %d incident(s) "
              "worth %d; %d modules parsed, %d call site(s) that can stop an "
              "agent in %s, %d call site(s) that record harm in %s, %d forbidden "
              "imports, %d unsorted iterations, there is no clock here: %s"
              % (siren.confirm_ticks, siren.alert_threshold,
                 siren.silence()["never_paged"], siren.silence()["silent_harm"],
                 switch["modules"], len(switch["switch_call_sites"]),
                 ", ".join(switch["switch_functions"]),
                 len(switch["ledger_call_sites"]),
                 ", ".join(switch["ledger_functions"]),
                 len(switch["forbidden_imports"]),
                 len(switch["unsorted_iterations"]),
                 switch["there_is_no_clock_here"]))
        return 0
    if args.command == "l0":
        return l0_demo()
    if args.command == "l1":
        return l1_demo()
    if args.command == "l2":
        return l2_demo()
    if args.command == "l3":
        return l3_demo()
    if args.command == "l4":
        return l4_demo()
    if args.command == "l5":
        return l5_demo()
    if args.command == "l6":
        return l6_demo()
    if args.command == "l7":
        return l7_demo()
    if args.command == "l8":
        return l8_demo()
    parser.print_help()
    return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
