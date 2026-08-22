"""L2 -- Cost caps. PLACEHOLDER.

    Can a run be stopped mid-flight, or do I only find out on the invoice?

A ceiling that actually aborts a run, not a dashboard you read afterwards. Token accounting per step, hard abort against soft warn.

Not built yet. The descriptor below is real and ``build()`` raises
:class:`arc_ops.levels.LevelNotBuilt`, so ``config.yaml`` can name this level
and ``arc-ops levels`` can list it before a line of it exists. When the level
ships it will also ship the control named in :data:`SPEC`:

    A run with accounting but no enforcement, to show what the dashboard-only version costs.
"""

from __future__ import annotations

from .. import LevelSpec, placeholder

SPEC = LevelSpec(
    index=2,
    slug='cost_caps',
    title='Cost caps',
    question='Can a run be stopped mid-flight, or do I only find out on the invoice?',
    teaser='A ceiling that actually aborts a run, not a dashboard you read afterwards. Token accounting per step, hard abort against soft warn.',
    control='A run with accounting but no enforcement, to show what the dashboard-only version costs.',
    built=False,
    options=('hard_abort', 'soft_warn', 'none'),
    default='hard_abort',
)

build = placeholder(SPEC)

__all__ = ["SPEC", "build"]
