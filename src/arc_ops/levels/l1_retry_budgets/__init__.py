"""L1 -- Retry budgets. BUILT.

    When a dependency is failing, do my retries make it worse?

Retries that ride out an outage instead of amplifying it. The whole level is one
sentence: **a retry limit that is per-call does not bound anything the dependency
feels.** ``max_retries=3`` multiplies by a client count nobody chose, and the
product is the offered load during exactly the minute the dependency cannot
serve it.

Five things are measured rather than asserted, each with a control:

* :mod:`.storm` -- naive retries turn a ten-tick capacity dip into an outage that
  outlives its own cause. The amplification factor and the recovery lag are
  numbers.
* :mod:`.budget` -- a fraction-of-successful-traffic budget against a per-call
  count, with the *same* ``max_retries``, printing the ceiling each imposes.
* :mod:`.backoff` -- the retry-arrival histogram. Exponential backoff leaves a
  synchronised population synchronised; the collision count says by how much.
* :mod:`.breaker` -- both halves of a circuit breaker: what it saves when the
  dependency is down and what it sheds when the dependency is fine.
* :mod:`.classify` -- retry only what is retryable, and the ambiguous class that
  is an L0 question arriving through L1 door. It imports L0 real ledger and
  counts the double charge in cents.

The control this level ships is :class:`.budget.NoBudget`, wired through
:data:`.storm.default_configs` as ``no_budget`` and selectable from
``config.yaml`` as ``use: none``. It is not a straw man: identical backoff,
identical per-call limit, identical traffic, and a measured amplification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

from .. import LevelSpec
from .backoff import BACKOFFS, JITTER_MODES, Backoff
from .breaker import CircuitBreaker
from .budget import Budget, NoBudget, TokenBucketBudget

SPEC = LevelSpec(
    index=1,
    slug="retry_budgets",
    title="Retry budgets",
    question="When a dependency is failing, do my retries make it worse?",
    teaser=(
        "Retries that amplify an outage against retries that do not. Jitter, "
        "circuit breakers, and the thundering herd measured rather than asserted."
    ),
    control=(
        "no_budget: the identical retry loop with the budget removed, which drives "
        "a measured amplification factor and an outage that outlives its cause."
    ),
    built=True,
    options=("token_bucket", "circuit_breaker", "none"),
    default="token_bucket",
)

#: ``use`` values, and what each one wires up.
USES = ("token_bucket", "circuit_breaker", "none")


@dataclass
class RetryPolicy:
    """A live retry policy: a per-call limit, a schedule, a budget, a breaker.

    Four parts, and only one of them is the thing people configure. The per-call
    limit is the *least* important of the four and the only one most codebases
    have.
    """

    use: str
    max_retries: int
    backoff: Backoff
    budget: Budget
    breaker: Optional[CircuitBreaker] = None

    @property
    def budget_ratio(self) -> Optional[float]:
        return getattr(self.budget, "ratio", None)

    def fleet_ceiling(self, offered_per_tick: float) -> float:
        """What this policy permits the whole fleet to offer, per unit load."""
        return self.budget.ceiling(offered_per_tick, self.max_retries)

    def as_dict(self) -> dict[str, Any]:
        return {
            "use": self.use,
            "max_retries": self.max_retries,
            "backoff": self.backoff.name,
            "jitter": self.backoff.jitter,
            "budget": self.budget.name,
            "budget_ratio": self.budget_ratio,
            "breaker": None if self.breaker is None else self.breaker.failure_threshold,
        }


def build(config: Mapping[str, Any]) -> RetryPolicy:
    """Turn the ``l1_retry_budgets`` block of the config into a live policy.

    Two settings are required and have **no default anywhere in the stack**:
    ``budget_ratio`` and ``jitter``. Both are policy decisions with an outage on
    one side, exactly like L0 ``window_seconds``, and a library that picks one
    for you has made your capacity decision on your behalf.
    """
    block = dict(config.get("l1_retry_budgets", {}) or {})
    use = str(block.get("use", SPEC.default))
    if use not in USES:
        raise KeyError("l1_retry_budgets.use = %r; options are %s" % (use, ", ".join(USES)))
    settings = dict(block.get("settings", {}) or {})

    ratio = settings.get("budget_ratio")
    if ratio is None:
        raise KeyError(
            "l1_retry_budgets.settings.budget_ratio is required -- the fraction of "
            "successful traffic you are willing to spend on retries is a capacity "
            "decision and this project refuses to pick one for you"
        )
    jitter = settings.get("jitter")
    if jitter is None:
        raise KeyError(
            "l1_retry_budgets.settings.jitter is required -- 'none' is a valid and "
            "measured answer, but it has to be chosen out loud"
        )
    if jitter not in JITTER_MODES:
        raise KeyError("jitter = %r; options are %s" % (jitter, ", ".join(JITTER_MODES)))

    max_retries = int(settings.get("max_retries", 3))
    if max_retries < 0:
        raise ValueError("max_retries cannot be negative")

    backoff = Backoff(
        name="exponential_%s_jitter" % jitter if jitter != "none" else "exponential",
        base=float(settings.get("base_ticks", 4.0)),
        cap=float(settings.get("cap_ticks", 64.0)),
        exponential=bool(settings.get("exponential", True)),
        jitter=str(jitter),
    )

    budget: Budget
    if use == "none":
        budget = NoBudget()
    else:
        budget = TokenBucketBudget(
            ratio=float(ratio), min_tokens=float(settings.get("min_tokens", 10.0))
        )

    breaker = None
    if use == "circuit_breaker":
        threshold = settings.get("failure_threshold")
        if threshold is None:
            raise KeyError(
                "l1_retry_budgets.settings.failure_threshold is required when "
                "use = circuit_breaker -- how many failures mean 'down' is the "
                "trade this level measures in both directions"
            )
        breaker = CircuitBreaker(
            failure_threshold=int(threshold),
            cooldown=int(settings.get("cooldown_ticks", 5)),
            probes=int(settings.get("half_open_probes", 1)),
        )

    return RetryPolicy(
        use=use, max_retries=max_retries, backoff=backoff, budget=budget, breaker=breaker
    )


__all__ = ["SPEC", "USES", "RetryPolicy", "build", "BACKOFFS"]
