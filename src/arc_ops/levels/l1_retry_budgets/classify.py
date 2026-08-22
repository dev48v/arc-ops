"""Retry only what is retryable -- and the door this level shares with L0.

Three classes of failure, and only one of them is a retry question:

* **retryable** -- 503, 429, 502, 504, a reset connection. The dependency said
  "not now". Trying again is the correct move and the only cost is load.
* **non-retryable** -- 400, 401, 403, 404, 409, 422. The request is wrong.
  Retrying it is pure amplification with a *zero* chance of success, so every
  attempt after the first is waste by construction, and it is counted that way.
* **ambiguous** -- a timeout, a lost acknowledgement. The client has no idea
  whether the effect landed. This is the interesting one, and it is not a retry
  question at all: it is an L0 question arriving through the L1 door. Retrying it
  is safe if and only if the call carries an idempotency key.

That last line is why this is a series and not nine unrelated posts, so it is not
argued here -- it is executed. The measurement below imports L0 real ``Ledger``,
``charge_without_key`` and ``GuardedHandler`` and runs the *same* retry policy
through both, then counts the money. A retry policy without an idempotency key is
a double-charge policy, and the difference is in cents.

The result is a two-by-two, and it has the same shape as L0 own
key-versus-compare-and-set table: neither mechanism substitutes for the other. A
retry classifier does nothing about a duplicate effect. An idempotency key does
nothing about four attempts at a 400.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

from ..l0_idempotency.effects import Ledger
from ..l0_idempotency.handlers import GuardedHandler, charge_without_key
from ..l0_idempotency.store import MemoryIdempotencyStore

RETRYABLE = ("503", "502", "504", "429", "connection_reset")
NON_RETRYABLE = ("400", "401", "403", "404", "409", "422")
AMBIGUOUS = ("timeout", "lost_ack")

WINDOW = 24 * 3600.0


def classify(status: str) -> str:
    """Which of the three classes a failure belongs to. Refuses to guess."""
    if status in RETRYABLE:
        return "retryable"
    if status in NON_RETRYABLE:
        return "non_retryable"
    if status in AMBIGUOUS:
        return "ambiguous"
    raise KeyError(
        "%r is not a classified failure. A retry policy that defaults an unknown "
        "status to retryable is how a 400 gets sent four times." % status
    )


# ---------------------------------------------------------------------------
# policies
# ---------------------------------------------------------------------------
def retry_everything(status: str, idempotent: bool) -> bool:
    """THE CONTROL. ``if not response.ok: retry`` -- the line everybody writes."""
    return True


def retry_retryable_only(status: str, idempotent: bool) -> bool:
    """Correct about the request, still wrong about the effect.

    It stops hammering a 400, and it declines to retry a timeout at all -- which
    is safe, and quietly gives up on work that a keyed retry would have resolved.
    """
    return classify(status) == "retryable"


def retry_retryable_or_idempotent(status: str, idempotent: bool) -> bool:
    """The whole rule: retryable always, ambiguous only when there is a key."""
    kind = classify(status)
    if kind == "retryable":
        return True
    if kind == "ambiguous":
        return idempotent
    return False


POLICIES: dict[str, Callable[[str, bool], bool]] = {
    "retry_everything": retry_everything,
    "retry_retryable_only": retry_retryable_only,
    "retry_retryable_or_idempotent": retry_retryable_or_idempotent,
}


# ---------------------------------------------------------------------------
# the workload
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FailedCall:
    """One tool call that did not come back cleanly.

    ``effect_landed`` is the ground truth the client cannot see. It is the answer
    key and it is kept out of every policy, exactly as L0 keeps ``Call.label``
    away from its handlers.
    """

    id: str
    status: str
    amount_cents: int
    #: does the CALL carry an idempotency key
    keyed: bool
    #: did the effect commit before the reply was lost
    effect_landed: bool
    #: would a retry have been answered successfully
    retry_helps: bool

    @property
    def kind(self) -> str:
        return classify(self.status)


#: Twelve failed calls: five retryable, four non-retryable, three ambiguous. The
#: ambiguous three DID land their effect -- that is what a lost acknowledgement
#: is -- and two of the three carry no idempotency key.
WORKLOAD: tuple[FailedCall, ...] = (
    FailedCall("c01", "503", 4200, True, False, True),
    FailedCall("c02", "503", 4900, True, False, True),
    FailedCall("c03", "429", 5600, True, False, True),
    FailedCall("c04", "504", 7100, True, False, True),
    FailedCall("c05", "connection_reset", 8800, True, False, True),
    FailedCall("c06", "400", 3300, True, False, False),
    FailedCall("c07", "401", 2100, True, False, False),
    FailedCall("c08", "404", 6400, True, False, False),
    FailedCall("c09", "422", 1500, True, False, False),
    FailedCall("c10", "timeout", 9500, False, True, True),
    FailedCall("c11", "lost_ack", 12000, False, True, True),
    FailedCall("c12", "lost_ack", 7700, True, True, True),
)

#: The intended effect: one charge per ambiguous call, because those already
#: committed. Nothing else in the workload ever touched the ledger.
INTENDED_CENTS = sum(c.amount_cents for c in WORKLOAD if c.effect_landed)


@dataclass
class PolicyScore:
    policy: str
    guarded: bool
    attempts: int
    retries: int
    wasted_retries: int
    recovered: int
    resolved: int
    #: ambiguous calls the policy declined to retry, so the client never learned
    #: whether the effect landed. Safe, and not the same thing as correct.
    client_uncertain: int
    duplicate_effects: int
    duplicate_cents: int
    charged_cents: int

    @property
    def overcharge_cents(self) -> int:
        return self.charged_cents - INTENDED_CENTS

    def as_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "guarded": self.guarded,
            "attempts": self.attempts,
            "retries": self.retries,
            "wasted_retries": self.wasted_retries,
            "recovered": self.recovered,
            "resolved": self.resolved,
            "client_uncertain": self.client_uncertain,
            "duplicate_effects": self.duplicate_effects,
            "duplicate_cents": self.duplicate_cents,
            "charged_cents": self.charged_cents,
            "overcharge_cents": self.overcharge_cents,
        }


def _request(call: FailedCall) -> Mapping[str, Any]:
    return {
        "operation": "charge",
        "resource": "acct:alice/invoice:%s" % call.id,
        "actor": "billing-agent",
        "payload": {"amount_cents": call.amount_cents, "currency": "USD"},
    }


def score_policy(
    policy: str,
    *,
    max_retries: int = 3,
    guarded: bool = False,
    workload: tuple[FailedCall, ...] = WORKLOAD,
) -> PolicyScore:
    """Run one retry policy over the workload and count what it cost.

    ``guarded=True`` puts L0 :class:`GuardedHandler` underneath the same policy.
    The policy is byte-for-byte unchanged; only the handler below it changes.
    That is the whole point -- the retry decision and the idempotency guarantee
    are two mechanisms, and this measures what each one does without the other.
    """
    decide = POLICIES[policy]
    ledger = Ledger()
    store = MemoryIdempotencyStore(WINDOW)
    guard = GuardedHandler(ledger=ledger, store=store, inner=charge_without_key)

    def call_dependency(call: FailedCall) -> bool:
        """Perform the effect. Returns True when a NEW effect landed."""
        if guarded:
            return bool(guard(_request(call)).executed)
        charge_without_key(ledger, _request(call))
        return True

    attempts = retries = wasted = recovered = resolved = uncertain = 0
    duplicate_effects = 0
    duplicate_cents = 0

    for call in workload:
        attempts += 1  # the original call, which failed
        if call.effect_landed:
            # the ambiguous case: the effect DID commit, the reply was lost
            call_dependency(call)
        settled = False
        for _ in range(max_retries):
            if not decide(call.status, call.keyed):
                break
            retries += 1
            attempts += 1
            if call.kind == "non_retryable":
                wasted += 1
                continue  # it will fail identically every time, by definition
            if call.kind == "ambiguous":
                if call_dependency(call):
                    duplicate_effects += 1
                    duplicate_cents += call.amount_cents
                settled = True
                break
            if call.retry_helps:
                recovered += 1
                settled = True
                break
        # An ambiguous call is resolved when exactly one effect exists for it,
        # whether the client found that out or not.
        if call.kind == "ambiguous":
            resolved += 1 if ledger.count("charge", "acct:alice/invoice:%s" % call.id) == 1 else 0
            if not settled:
                uncertain += 1
        elif call.kind == "retryable":
            resolved += 1 if settled else 0
        else:
            resolved += 1  # nothing to do; the request was simply wrong
    return PolicyScore(
        policy=policy,
        guarded=guarded,
        attempts=attempts,
        retries=retries,
        wasted_retries=wasted,
        recovered=recovered,
        resolved=resolved,
        client_uncertain=uncertain,
        duplicate_effects=duplicate_effects,
        duplicate_cents=duplicate_cents,
        charged_cents=sum(ledger.balances.values()),
    )


def score_all(*, max_retries: int = 3) -> list[PolicyScore]:
    """Every policy, without an idempotency key and then with L0 key."""
    out: list[PolicyScore] = []
    for guarded in (False, True):
        for name in POLICIES:
            out.append(score_policy(name, max_retries=max_retries, guarded=guarded))
    return out


def interaction_matrix(*, max_retries: int = 3) -> dict[str, dict[str, int]]:
    """The two-by-two: L1 classifier and L0 key, present or absent.

    Read the diagonal. Neither mechanism covers the other failure, which is the
    same conclusion L0 reached about keys and compare-and-set.
    """
    out: dict[str, dict[str, int]] = {}
    for label, policy, guarded in (
        ("neither", "retry_everything", False),
        ("l1_only", "retry_retryable_or_idempotent", False),
        ("l0_only", "retry_everything", True),
        ("both", "retry_retryable_or_idempotent", True),
    ):
        s = score_policy(policy, max_retries=max_retries, guarded=guarded)
        out[label] = {
            "wasted_retries": s.wasted_retries,
            "duplicate_effects": s.duplicate_effects,
            "overcharge_cents": s.overcharge_cents,
            "client_uncertain": s.client_uncertain,
            "attempts": s.attempts,
        }
    return out


def class_table() -> list[dict[str, Any]]:
    """The workload, labelled, for printing."""
    return [
        {
            "id": c.id,
            "status": c.status,
            "class": c.kind,
            "keyed": c.keyed,
            "effect_landed": c.effect_landed,
            "retry_helps": c.retry_helps,
            "amount_cents": c.amount_cents,
        }
        for c in WORKLOAD
    ]
