"""L4 -- Determinism & replay. PLACEHOLDER.

    Can I re-run this transcript and get the same decisions?

Re-run a transcript and diff the decisions. What is genuinely reproducible once a model is in the loop, and what only looks it.

Not built yet. The descriptor below is real and ``build()`` raises
:class:`arc_ops.levels.LevelNotBuilt`, so ``config.yaml`` can name this level
and ``arc-ops levels`` can list it before a line of it exists. When the level
ships it will also ship the control named in :data:`SPEC`:

    A replay that pins the seed but not the tool responses, which reproduces almost nothing.
"""

from __future__ import annotations

from .. import LevelSpec, placeholder

SPEC = LevelSpec(
    index=4,
    slug='determinism',
    title='Determinism & replay',
    question='Can I re-run this transcript and get the same decisions?',
    teaser='Re-run a transcript and diff the decisions. What is genuinely reproducible once a model is in the loop, and what only looks it.',
    control='A replay that pins the seed but not the tool responses, which reproduces almost nothing.',
    built=False,
    options=('record_replay', 'seed_only', 'none'),
    default='record_replay',
)

build = placeholder(SPEC)

__all__ = ["SPEC", "build"]
