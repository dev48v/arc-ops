"""L5 -- Sandboxing. PLACEHOLDER.

    What can this agent reach when it is wrong?

Filesystem, network, credentials. Blast radius by construction rather than by good behaviour.

Not built yet. The descriptor below is real and ``build()`` raises
:class:`arc_ops.levels.LevelNotBuilt`, so ``config.yaml`` can name this level
and ``arc-ops levels`` can list it before a line of it exists. When the level
ships it will also ship the control named in :data:`SPEC`:

    An unsandboxed tool host running the identical task, to measure what it could touch.
"""

from __future__ import annotations

from .. import LevelSpec, placeholder

SPEC = LevelSpec(
    index=5,
    slug='sandboxing',
    title='Sandboxing',
    question='What can this agent reach when it is wrong?',
    teaser='Filesystem, network, credentials. Blast radius by construction rather than by good behaviour.',
    control='An unsandboxed tool host running the identical task, to measure what it could touch.',
    built=False,
    options=('subprocess_jail', 'container', 'none'),
    default='subprocess_jail',
)

build = placeholder(SPEC)

__all__ = ["SPEC", "build"]
