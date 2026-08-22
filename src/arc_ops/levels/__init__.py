"""The nine levels of Arc Ops, L0 -> L8.

Arc Rector answers *what do I build on*. Arc Ops answers *how do I run an agent
that touches real systems without getting paged*. The two series deliberately
do not overlap: evaluation, retrieval, embeddings and guardrails belong to Arc
Rector, and nothing in this package tries to own them.

One level ships per run. A level that is not built yet is a real module with a
real descriptor and a ``build()`` that raises :class:`LevelNotBuilt` -- so
``config.yaml`` can name it, ``arc-ops levels`` can list it, and the day it is
implemented nothing above it has to change.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional


class LevelNotBuilt(NotImplementedError):
    """This level is a placeholder. The interface is real; the body is not."""


@dataclass(frozen=True)
class LevelSpec:
    index: int
    slug: str
    title: str
    question: str
    teaser: str
    control: str
    built: bool = False
    options: tuple[str, ...] = ()
    default: str = ""

    @property
    def module(self) -> str:
        return "arc_ops.levels.l%d_%s" % (self.index, self.slug.replace("-", "_"))

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "slug": self.slug,
            "title": self.title,
            "question": self.question,
            "teaser": self.teaser,
            "control": self.control,
            "built": self.built,
            "options": list(self.options),
            "default": self.default,
        }


def placeholder(spec: LevelSpec) -> Callable[..., Any]:
    """Return a ``build`` that refuses politely and says exactly what is missing."""

    def build(*_args: Any, **_kwargs: Any) -> Optional[Any]:
        raise LevelNotBuilt(
            "L%d %s is not built yet. %s" % (spec.index, spec.title, spec.teaser)
        )

    build.__doc__ = "Placeholder for L%d %s." % (spec.index, spec.title)
    return build
