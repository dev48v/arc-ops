"""L7 -- Queues & concurrency. PLACEHOLDER.

    Two agents, one resource. Who wins, and does the state survive?

Leases, locks, and the interleaving that corrupts state. Visibility timeouts and the redelivery they cause.

Not built yet. The descriptor below is real and ``build()`` raises
:class:`arc_ops.levels.LevelNotBuilt`, so ``config.yaml`` can name this level
and ``arc-ops levels`` can list it before a line of it exists. When the level
ships it will also ship the control named in :data:`SPEC`:

    A lease-free worker pool over the same queue, to count the corrupted interleavings.
"""

from __future__ import annotations

from .. import LevelSpec, placeholder

SPEC = LevelSpec(
    index=7,
    slug='queues',
    title='Queues & concurrency',
    question='Two agents, one resource. Who wins, and does the state survive?',
    teaser='Leases, locks, and the interleaving that corrupts state. Visibility timeouts and the redelivery they cause.',
    control='A lease-free worker pool over the same queue, to count the corrupted interleavings.',
    built=False,
    options=('lease', 'advisory_lock', 'none'),
    default='lease',
)

build = placeholder(SPEC)

__all__ = ["SPEC", "build"]
