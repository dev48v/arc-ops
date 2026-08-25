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
        return 0
    if args.command == "l0":
        return l0_demo()
    if args.command == "l1":
        return l1_demo()
    if args.command == "l2":
        return l2_demo()
    if args.command == "l3":
        return l3_demo()
    parser.print_help()
    return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
