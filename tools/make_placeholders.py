"""Generate the placeholder packages for the levels that are not built yet.

Run once per level shape change:  python tools/make_placeholders.py
Keeping them generated means nine level modules cannot drift apart by hand.

A level that has SHIPPED is listed in :data:`BUILT` and is never overwritten --
this script would otherwise happily replace a finished level with a stub that
raises, which is the single worst thing a code generator in this repo could do.
``tests/test_config_and_registry.py`` asserts that :data:`BUILT` and the registry
agree, so the two cannot drift either.
"""

from __future__ import annotations

import io
import os

HERE = os.path.dirname(os.path.abspath(__file__))
LEVELS_DIR = os.path.join(HERE, "..", "src", "arc_ops", "levels")

#: Levels that are implemented. Refuse to generate over these.
BUILT = frozenset({0, 1, 2, 3, 4, 5, 6, 7, 8})

# index, slug, title, question, teaser, control, options, default
TABLE = [
    (
        1,
        "retry_budgets",
        "Retry budgets",
        "When a dependency is failing, do my retries make it worse?",
        "Retries that amplify an outage against retries that do not. Jitter, "
        "circuit breakers, and the thundering herd measured rather than asserted.",
        "A fixed-interval retry loop with no budget, so the amplification factor is a number.",
        ("token_bucket", "circuit_breaker", "none"),
        "token_bucket",
    ),
    (
        2,
        "cost_caps",
        "Cost caps",
        "Can a run be stopped mid-flight, or do I only find out on the invoice?",
        "A ceiling that actually aborts a run, not a dashboard you read afterwards. "
        "Token accounting per step, hard abort against soft warn.",
        "A run with accounting but no enforcement, to show what the dashboard-only version costs.",
        ("hard_abort", "soft_warn", "none"),
        "hard_abort",
    ),
    (
        3,
        "approval_gates",
        "Approval gates",
        "What must never fire without a human, and where is that enforced?",
        "The gate lives in the harness, not in the prompt. A model that is asked "
        "nicely to stop is not a control.",
        "An unguarded tool router that executes the same irreversible action, to prove the gate is load-bearing.",
        ("harness_gate", "prompt_only", "none"),
        "harness_gate",
    ),
    (
        4,
        "determinism",
        "Determinism & replay",
        "Can I re-run this transcript and get the same decisions?",
        "Re-run a transcript and diff the decisions. What is genuinely reproducible "
        "once a model is in the loop, and what only looks it.",
        "A replay that pins the seed but not the tool responses, which reproduces almost nothing.",
        ("record_replay", "seed_only", "none"),
        "record_replay",
    ),
    (
        5,
        "sandboxing",
        "Sandboxing",
        "What can this agent reach when it is wrong?",
        "Filesystem, network, credentials. Blast radius by construction rather "
        "than by good behaviour.",
        "An unsandboxed tool host running the identical task, to measure what it could touch.",
        ("subprocess_jail", "container", "none"),
        "subprocess_jail",
    ),
    (
        6,
        "audit_trails",
        "Audit trails",
        "Can I reconstruct why it did that, from logs alone?",
        "Completeness as a measurable property: replay the decision from the record "
        "with nothing left in memory.",
        "A log that records outcomes but not inputs, so the reconstruction visibly fails.",
        ("event_log", "summary_log", "none"),
        "event_log",
    ),
    (
        7,
        "queues",
        "Queues & concurrency",
        "Two agents, one resource. Who wins, and does the state survive?",
        "Leases, locks, and the interleaving that corrupts state. Visibility timeouts "
        "and the redelivery they cause.",
        "A lease-free worker pool over the same queue, to count the corrupted interleavings.",
        ("lease", "advisory_lock", "none"),
        "lease",
    ),
    (
        8,
        "incident_response",
        "Incident response",
        "How fast does a wrong agent actually stop?",
        "Kill switch, rollback, containment. Time-to-stop measured from the moment "
        "the decision is made, not from the moment somebody notices.",
        "A stop signal delivered by config reload, to measure the lag a poll interval buys you.",
        ("kill_switch", "drain", "none"),
        "kill_switch",
    ),
]

TEMPLATE = '''"""L{index} -- {title}. PLACEHOLDER.

    {question}

{teaser}

Not built yet. The descriptor below is real and ``build()`` raises
:class:`arc_ops.levels.LevelNotBuilt`, so ``config.yaml`` can name this level
and ``arc-ops levels`` can list it before a line of it exists. When the level
ships it will also ship the control named in :data:`SPEC`:

    {control}
"""

from __future__ import annotations

from .. import LevelSpec, placeholder

SPEC = LevelSpec(
    index={index},
    slug={slug!r},
    title={title!r},
    question={question!r},
    teaser={teaser!r},
    control={control!r},
    built=False,
    options={options!r},
    default={default!r},
)

build = placeholder(SPEC)

__all__ = ["SPEC", "build"]
'''


def main() -> int:
    for index, slug, title, question, teaser, control, options, default in TABLE:
        pkg = os.path.join(LEVELS_DIR, "l%d_%s" % (index, slug))
        if index in BUILT:
            print("skipped", pkg, "-- L%d is built" % index)
            continue
        os.makedirs(pkg, exist_ok=True)
        body = TEMPLATE.format(
            index=index,
            slug=slug,
            title=title,
            question=question,
            teaser=teaser,
            control=control,
            options=options,
            default=default,
        )
        with io.open(os.path.join(pkg, "__init__.py"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(body)
        print("wrote", pkg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
