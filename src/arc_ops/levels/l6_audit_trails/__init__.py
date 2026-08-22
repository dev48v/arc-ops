"""L6 -- Audit trails. PLACEHOLDER.

    Can I reconstruct why it did that, from logs alone?

Completeness as a measurable property: replay the decision from the record with nothing left in memory.

Not built yet. The descriptor below is real and ``build()`` raises
:class:`arc_ops.levels.LevelNotBuilt`, so ``config.yaml`` can name this level
and ``arc-ops levels`` can list it before a line of it exists. When the level
ships it will also ship the control named in :data:`SPEC`:

    A log that records outcomes but not inputs, so the reconstruction visibly fails.
"""

from __future__ import annotations

from .. import LevelSpec, placeholder

SPEC = LevelSpec(
    index=6,
    slug='audit_trails',
    title='Audit trails',
    question='Can I reconstruct why it did that, from logs alone?',
    teaser='Completeness as a measurable property: replay the decision from the record with nothing left in memory.',
    control='A log that records outcomes but not inputs, so the reconstruction visibly fails.',
    built=False,
    options=('event_log', 'summary_log', 'none'),
    default='event_log',
)

build = placeholder(SPEC)

__all__ = ["SPEC", "build"]
