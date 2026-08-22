"""L1 -- Retry budgets. PLACEHOLDER.

    When a dependency is failing, do my retries make it worse?

Retries that amplify an outage against retries that do not. Jitter, circuit breakers, and the thundering herd measured rather than asserted.

Not built yet. The descriptor below is real and ``build()`` raises
:class:`arc_ops.levels.LevelNotBuilt`, so ``config.yaml`` can name this level
and ``arc-ops levels`` can list it before a line of it exists. When the level
ships it will also ship the control named in :data:`SPEC`:

    A fixed-interval retry loop with no budget, so the amplification factor is a number.
"""

from __future__ import annotations

from .. import LevelSpec, placeholder

SPEC = LevelSpec(
    index=1,
    slug='retry_budgets',
    title='Retry budgets',
    question='When a dependency is failing, do my retries make it worse?',
    teaser='Retries that amplify an outage against retries that do not. Jitter, circuit breakers, and the thundering herd measured rather than asserted.',
    control='A fixed-interval retry loop with no budget, so the amplification factor is a number.',
    built=False,
    options=('token_bucket', 'circuit_breaker', 'none'),
    default='token_bucket',
)

build = placeholder(SPEC)

__all__ = ["SPEC", "build"]
