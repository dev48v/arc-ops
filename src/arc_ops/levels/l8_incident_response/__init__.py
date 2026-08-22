"""L8 -- Incident response. PLACEHOLDER.

    How fast does a wrong agent actually stop?

Kill switch, rollback, containment. Time-to-stop measured from the moment the decision is made, not from the moment somebody notices.

Not built yet. The descriptor below is real and ``build()`` raises
:class:`arc_ops.levels.LevelNotBuilt`, so ``config.yaml`` can name this level
and ``arc-ops levels`` can list it before a line of it exists. When the level
ships it will also ship the control named in :data:`SPEC`:

    A stop signal delivered by config reload, to measure the lag a poll interval buys you.
"""

from __future__ import annotations

from .. import LevelSpec, placeholder

SPEC = LevelSpec(
    index=8,
    slug='incident_response',
    title='Incident response',
    question='How fast does a wrong agent actually stop?',
    teaser='Kill switch, rollback, containment. Time-to-stop measured from the moment the decision is made, not from the moment somebody notices.',
    control='A stop signal delivered by config reload, to measure the lag a poll interval buys you.',
    built=False,
    options=('kill_switch', 'drain', 'none'),
    default='kill_switch',
)

build = placeholder(SPEC)

__all__ = ["SPEC", "build"]
