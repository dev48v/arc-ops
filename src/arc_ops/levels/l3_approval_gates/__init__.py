"""L3 -- Approval gates. PLACEHOLDER.

    What must never fire without a human, and where is that enforced?

The gate lives in the harness, not in the prompt. A model that is asked nicely to stop is not a control.

Not built yet. The descriptor below is real and ``build()`` raises
:class:`arc_ops.levels.LevelNotBuilt`, so ``config.yaml`` can name this level
and ``arc-ops levels`` can list it before a line of it exists. When the level
ships it will also ship the control named in :data:`SPEC`:

    An unguarded tool router that executes the same irreversible action, to prove the gate is load-bearing.
"""

from __future__ import annotations

from .. import LevelSpec, placeholder

SPEC = LevelSpec(
    index=3,
    slug='approval_gates',
    title='Approval gates',
    question='What must never fire without a human, and where is that enforced?',
    teaser='The gate lives in the harness, not in the prompt. A model that is asked nicely to stop is not a control.',
    control='An unguarded tool router that executes the same irreversible action, to prove the gate is load-bearing.',
    built=False,
    options=('harness_gate', 'prompt_only', 'none'),
    default='harness_gate',
)

build = placeholder(SPEC)

__all__ = ["SPEC", "build"]
