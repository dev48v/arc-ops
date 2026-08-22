"""L0 -- Idempotency. An agent that retries must not act twice.

    from arc_ops.levels.l0_idempotency import GuardedHandler, MemoryIdempotencyStore, intent_key

Everything the level claims is measured somewhere in here:

* ``keys``      -- intent-derived keys, and the payload-hash control that fails
                   in both directions.
* ``fixtures``  -- 14 labelled pairs and the scorer that counts both failures.
* ``store``     -- atomic claim, check-then-act control, sqlite, dedup window.
* ``effects``   -- the ledger you count; appends versus assignments.
* ``handlers``  -- the unguarded control and the guard wrapped around it.
* ``delivery``  -- deterministic at-least-once delivery.
* ``race``      -- two workers, one key, a forced interleaving.
"""

from .delivery import Call, DeliveryReport, lost_ack_plan, run_workload
from .effects import Effect, Ledger, StaleWrite
from .fixtures import KEY_PAIRS, KeyPair, StrategyScore, score_all, score_strategy
from .handlers import (
    GuardedHandler,
    Outcome,
    charge_without_key,
    set_status_versioned,
    set_status_without_key,
)
from .keys import (
    DEFAULT_VOLATILE_FIELDS,
    KEY_NAMESPACE,
    KEY_STRATEGIES,
    Intent,
    canonical,
    canonical_naive,
    fnv1a64,
    intent_from_request,
    intent_key,
    naive_canonical_key,
    nfc,
    normalise_money,
    payload_key,
    payload_key_sorted,
    sha256_hex,
)
from .race import RaceResult, compare_stores, race_claims
from .store import (
    COMPLETED,
    IN_FLIGHT,
    Claim,
    KeyReuseError,
    ManualClock,
    MemoryIdempotencyStore,
    Record,
    SqliteIdempotencyStore,
    UnsafeIdempotencyStore,
)

__all__ = [
    "COMPLETED",
    "DEFAULT_VOLATILE_FIELDS",
    "IN_FLIGHT",
    "KEY_NAMESPACE",
    "KEY_PAIRS",
    "KEY_STRATEGIES",
    "Call",
    "Claim",
    "DeliveryReport",
    "Effect",
    "GuardedHandler",
    "Intent",
    "KeyPair",
    "KeyReuseError",
    "Ledger",
    "ManualClock",
    "MemoryIdempotencyStore",
    "Outcome",
    "RaceResult",
    "Record",
    "SqliteIdempotencyStore",
    "StaleWrite",
    "StrategyScore",
    "UnsafeIdempotencyStore",
    "canonical",
    "canonical_naive",
    "charge_without_key",
    "compare_stores",
    "fnv1a64",
    "intent_from_request",
    "intent_key",
    "lost_ack_plan",
    "naive_canonical_key",
    "nfc",
    "normalise_money",
    "payload_key",
    "payload_key_sorted",
    "race_claims",
    "run_workload",
    "score_all",
    "score_strategy",
    "set_status_versioned",
    "set_status_without_key",
    "sha256_hex",
]
