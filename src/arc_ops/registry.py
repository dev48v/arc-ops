"""The nine level specs, and how a config line becomes an object.

One table. ``config.yaml`` names an implementation per level, the registry
resolves it, and a level that is not built yet resolves to a placeholder that
raises rather than to a silent no-op. Silence is the failure mode this whole
series exists to remove.
"""

from __future__ import annotations

from typing import Any, Mapping

from .levels import LevelNotBuilt, LevelSpec
from .levels.l0_idempotency.store import STORES
from .levels.l1_retry_budgets import SPEC as L1
from .levels.l1_retry_budgets import build as _build_l1
from .levels.l2_cost_caps import SPEC as L2
from .levels.l2_cost_caps import build as _build_l2
from .levels.l3_approval_gates import SPEC as L3
from .levels.l3_approval_gates import build as _build_l3
from .levels.l4_determinism import SPEC as L4
from .levels.l4_determinism import build as _build_l4
from .levels.l5_sandboxing import SPEC as L5
from .levels.l5_sandboxing import build as _build_l5
from .levels.l6_audit_trails import SPEC as L6
from .levels.l6_audit_trails import build as _build_l6
from .levels.l7_queues import SPEC as L7
from .levels.l7_queues import build as _build_l7
from .levels.l8_incident_response import SPEC as L8
from .levels.l8_incident_response import build as _build_l8

#: L0 spec lives here rather than in its package because ``registry`` is what
#: the CLI and the config reader import; the eight planned levels keep theirs
#: next to the placeholder so ``tools/make_placeholders.py`` owns one file each.
L0 = LevelSpec(
    index=0,
    slug="idempotency",
    title="Idempotency",
    question="If a tool call is retried, does the effect happen twice?",
    teaser=(
        "Replay the same tool call and prove exactly one effect. Intent-derived "
        "keys, an atomic claim, and a dedup window that is a parameter."
    ),
    control="charge_without_key: the same handler with no key, which double-charges by a measured amount.",
    built=True,
    options=("memory", "sqlite", "unsafe"),
    default="memory",
)

LEVELS: tuple[LevelSpec, ...] = (L0, L1, L2, L3, L4, L5, L6, L7, L8)
BY_INDEX: dict[int, LevelSpec] = {spec.index: spec for spec in LEVELS}


def built_levels() -> tuple[LevelSpec, ...]:
    return tuple(spec for spec in LEVELS if spec.built)


def spec_for(index: int) -> LevelSpec:
    if index not in BY_INDEX:
        raise KeyError("Arc Ops has levels 0-8; there is no L%s" % index)
    return BY_INDEX[index]


def build_l0_store(config: Mapping[str, Any]) -> Any:
    """Turn the ``l0_idempotency`` block of the config into a live store."""
    block = dict(config.get("l0_idempotency", {}) or {})
    use = str(block.get("use", L0.default))
    if use not in STORES:
        raise KeyError(
            "l0_idempotency.use = %r; options are %s" % (use, ", ".join(sorted(STORES)))
        )
    settings = dict(block.get("settings", {}) or {})
    window = settings.get("window_seconds")
    if window is None:
        raise KeyError(
            "l0_idempotency.settings.window_seconds is required -- the dedup window "
            "is a policy decision and this project refuses to pick one for you"
        )
    kwargs: dict[str, Any] = {}
    if use == "sqlite":
        kwargs["path"] = str(settings.get("path", ":memory:"))
    return STORES[use](float(window), **kwargs)


def build_l1_policy(config: Mapping[str, Any]) -> Any:
    """Turn the ``l1_retry_budgets`` block of the config into a live policy.

    Thin on purpose: the required-setting checks live next to the code that uses
    them, in :func:`arc_ops.levels.l1_retry_budgets.build`, so a level cannot be
    wired up correctly here and validated nowhere.
    """
    return _build_l1(config)


def build_l2_policy(config: Mapping[str, Any]) -> Any:
    """Turn the ``l2_cost_caps`` block of the config into a live cost policy.

    Thin for the same reason :func:`build_l1_policy` is: the required-setting
    checks live next to the code that reads them, so a level cannot be wired up
    here and validated nowhere.
    """
    return _build_l2(config)


def build_l3_policy(config: Mapping[str, Any]) -> Any:
    """Turn the ``l3_approval_gates`` block of the config into a live approval policy.

    Thin for the same reason :func:`build_l1_policy` is: the required-setting
    checks live next to the code that reads them, so a level cannot be wired up
    here and validated nowhere.
    """
    return _build_l3(config)


def build_l5_policy(config: Mapping[str, Any]) -> Any:
    """Turn the ``l5_sandboxing`` block of the config into a live sandbox policy.

    Thin for the same reason :func:`build_l1_policy` is: the required-setting
    checks live next to the code that reads them, so a level cannot be wired up
    here and validated nowhere.
    """
    return _build_l5(config)


def build_l6_policy(config: Mapping[str, Any]) -> Any:
    """Turn the ``l6_audit_trails`` block of the config into a live audit policy.

    Thin for the same reason :func:`build_l1_policy` is: the required-setting
    checks live next to the code that reads them, so a level cannot be wired up
    here and validated nowhere.
    """
    return _build_l6(config)


def build_l7_policy(config: Mapping[str, Any]) -> Any:
    """Turn the ``l7_queues`` block of the config into a live queue policy.

    Thin for the same reason :func:`build_l1_policy` is: the required-setting
    checks live next to the code that reads them, so a level cannot be wired up
    here and validated nowhere.
    """
    return _build_l7(config)


def build_l8_policy(config: Mapping[str, Any]) -> Any:
    """Turn the ``l8_incident_response`` block of the config into a live policy.

    Thin for the same reason :func:`build_l1_policy` is: the required-setting
    checks live next to the code that reads them, so a level cannot be wired up
    here and validated nowhere.
    """
    return _build_l8(config)


def build_l4_policy(config: Mapping[str, Any]) -> Any:
    """Turn the ``l4_determinism`` block of the config into a live replay policy.

    Thin for the same reason :func:`build_l1_policy` is: the required-setting
    checks live next to the code that reads them, so a level cannot be wired up
    here and validated nowhere.
    """
    return _build_l4(config)


#: One entry per built level. A level that is not in here raises, which is why
#: adding a level is a two-line change and forgetting to add it is not silent.
BUILDERS: dict[int, Any] = {
    0: build_l0_store,
    1: build_l1_policy,
    2: build_l2_policy,
    3: build_l3_policy,
    4: build_l4_policy,
    5: build_l5_policy,
    6: build_l6_policy,
    7: build_l7_policy,
    8: build_l8_policy,
}


def build(index: int, config: Mapping[str, Any]) -> Any:
    """Build whichever level the caller asked for, or say why it cannot."""
    spec = spec_for(index)
    builder = BUILDERS.get(index)
    if builder is not None:
        return builder(config)
    raise LevelNotBuilt("L%d %s is not built yet. %s" % (spec.index, spec.title, spec.teaser))
