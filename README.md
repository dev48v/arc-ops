# Arc Ops

**How do I run an agent that touches real systems without getting paged?**

Nine levels. Each one ships a measured demonstration and a **control** — a
deliberately unguarded version of the same code, run over the same input — so
every guard is *proved* load-bearing rather than assumed. If the control does
not fail, the guard was never worth anything.

Python, **standard library only**. No paid API, no service to sign up for, no
`pip install` beyond pytest if you want to run the tests. MIT.

> Sibling of [Arc Rector](https://github.com/dev48v/arc-rector), which answers
> *what do I build on*. Arc Ops answers *how do I run it*. Deliberately zero
> overlap: evaluation, retrieval, embeddings and guardrails belong to Arc
> Rector and nothing here tries to own them.

```bash
git clone https://github.com/dev48v/arc-ops && cd arc-ops
python -m arc_ops.levels.l0_idempotency.demo   # every number below, recomputed
python -m pytest -q                            # 113 tests, no network, no model
```

---

## The nine levels

| L | Level | The question | Status |
|---|---|---|---|
| **0** | **Idempotency** | If a tool call is retried, does the effect happen twice? | ✅ **built** |
| 1 | Retry budgets | When a dependency is failing, do my retries make it worse? | planned |
| 2 | Cost caps | Can a run be stopped mid-flight, or do I only find out on the invoice? | planned |
| 3 | Approval gates | What must never fire without a human, and where is that enforced? | planned |
| 4 | Determinism & replay | Can I re-run this transcript and get the same decisions? | planned |
| 5 | Sandboxing | What can this agent reach when it is wrong? | planned |
| 6 | Audit trails | Can I reconstruct *why it did that* from logs alone? | planned |
| 7 | Queues & concurrency | Two agents, one resource. Who wins, and does the state survive? | planned |
| 8 | Incident response | How fast does a wrong agent actually stop? | planned |

`config.yaml` names an implementation for all nine today. Selecting an unbuilt
one raises `LevelNotBuilt` rather than quietly doing nothing — silence is the
failure mode this whole series exists to remove.

```bash
arc-ops levels     # what is built, what is planned, and the options per level
arc-ops config     # parse config.yaml and build the L0 store it names
arc-ops l0         # run every L0 measurement
```

---

## L0 — Idempotency

An agent that retries a tool call must not perform the effect twice. You do not
get to opt out of retrying: when a call can fail *after* the effect commits and
*before* the acknowledgement arrives, the caller genuinely cannot tell "it never
ran" from "it ran and the reply was lost". At-least-once delivery is what is
left. Everything below is measured by `python -m arc_ops.levels.l0_idempotency.demo`.

### 1. At-least-once delivery plus a non-idempotent handler = duplicate effects

Eight invoices, delivered under one fixed loss plan that turns 8 intents into
14 attempts. `charge_without_key` is the control: no key, no store, it just
charges the card.

| handler | intents | attempts | effects | duplicates | **missing** | charged |
|---|---|---|---|---|---|---|
| **no guard (control)** | 8 | 14 | **14** | 6 | 0 | 94,000¢ |
| intent key | 8 | 14 | **8** | 0 | 0 | 48,500¢ |
| payload hash, stable bodies | 8 | 14 | 6 | 0 | **2** | 40,100¢ |
| payload hash, stamped request id | 8 | 14 | **14** | 6 | 0 | 94,000¢ |
| intent key, stamped request id | 8 | 14 | **8** | 0 | 0 | 48,500¢ |

The guard is worth exactly **45,500¢** on this workload — the difference
between the two ledgers, not a claim about one.

### 2. The key must be derived from the intent, not the payload bytes

Fourteen hand-labelled pairs of wire requests (`fixtures.KEY_PAIRS`). Seven
mean the same thing and must collapse to one key; seven mean different things
and must not. Both error directions are counted separately, because they cost
completely different things.

| strategy | correct | missed dedup | **wrong dedup** |
|---|---|---|---|
| hash the body | 4/14 | 7 | **3** |
| hash the sorted body | 6/14 | 5 | **3** |
| intent-shaped, untyped encoding | 12/14 | 0 | **2** |
| **intent key** | **14/14** | 0 | 0 |

* **Missed dedup** — key order, a stamped `client_request_id`, a `sent_at`
  timestamp, `4200` cents versus `"42.00"`, NFC versus NFD in a memo. Same
  intent, different bytes, so the effect happens twice. Loud.
* **Wrong dedup** — three pairs have *byte-identical bodies* and different
  meanings, because the invoice, the account and the actor are not in the body.
  A body hash merges them, the second call gets a 200 carrying the first call
  receipt, and an invoice nobody ever charged looks exactly like success.
  Silent, and much worse.

Two properties of the canonical encoding earn their keep on this set: **type
tags** (`["vip","eu"]` is not `"vip,eu"`) and **length-prefixed strings**
(`{"note":"x","tag":"y"}` is not `{"note=x,tag":"y"}`). Drop either and the
`naive_canonical` control is what you get.

### 3. Natural versus enforced idempotency

* **An append** — `charge`. Replayed three times, three effects, a balance of
  12,600¢. Nothing about the operation can make itself safe; safety has to come
  from outside, from a key. That is *enforced* idempotency.
* **An assignment** — `set_status`. Replayed three times, three *writes* and
  **one state**, because the state is a function of the last write and not of
  the number of writes. That is *natural* idempotency and it is genuinely free.

The trap is thinking natural idempotency means replay-safe. It bounds the
**count**, not the **order**. Replay `status=paid (v2)` after `status=shipped
(v3)` has already landed and the order goes backwards, with no duplicate
anywhere to show for it. The fix is a different mechanism — compare-and-set on
a version — and it is not interchangeable with a key:

| | duplicate append | out-of-order assignment |
|---|---|---|
| idempotency key | fixed | not addressed |
| compare-and-set | not addressed | fixed |

### 4. Two workers, one key

A lease expiring is indistinguishable from a worker that died, so a queue will
hand the same message to two consumers. The harness does not run it a thousand
times and hope: a `threading.Barrier` forces every worker to read before any
worker writes, which makes the failure **deterministic** and therefore
assertable.

| store | acquired | effects | safe |
|---|---|---|---|
| check-then-act (control) | **2** | **2** | ✗ |
| atomic claim (in-memory) | 1 | 1 | ✓ |
| atomic claim (sqlite `UNIQUE`) | 1 | 1 | ✓ |

Both stores are interface-identical and behave identically on one thread. That
is exactly why the broken one ships: nothing in the calling code changes.

### 5. The dedup window is a parameter

`window_seconds` is a required constructor argument on every store and has **no
default anywhere in the stack** — `build_l0_store` raises if the config omits
it. It is a policy decision with money on both sides:

* too short — a slow retry lands outside the window and re-executes;
* too long — the store grows without bound, and a genuinely new but identical
  call (this month invoice, again next month) is silently swallowed.

Two stores with the same key and the same delay disagree about the same replay.
That disagreement *is* the parameter.

---

## Repo layout

```
config.yaml                          one line per level says what is wired
src/arc_ops/
  config.py                          a YAML subset reader with no dependency
  registry.py                        the nine LevelSpecs, and config -> object
  cli.py                             arc-ops levels | config | l0
  levels/
    l0_idempotency/
      keys.py                        canonical form, intent keys, 3 controls
      fixtures.py                    14 labelled pairs + the two-direction scorer
      store.py                       atomic claim | check-then-act | sqlite
      effects.py                     the ledger you count; appends vs assignments
      handlers.py                    charge_without_key (control) + GuardedHandler
      delivery.py                    deterministic at-least-once delivery
      race.py                        two workers, one key, forced interleaving
      demo.py                        every measurement, printed
    l1_retry_budgets/ ... l8_incident_response/    placeholders that raise
tests/                               113 tests, no network, no model
```

## Honest scope

This is a **teaching repo with working code**, not a framework and not
production-ready. The stores are an in-memory dict and a single sqlite file;
a real deployment needs the same claim against Postgres or Redis with the
timeouts, connection handling and observability that implies. The delivery
simulator is deterministic on purpose — it models lost acknowledgements, not a
real broker. What *is* real: the key derivation, the canonical form, the atomic
claim, the window arithmetic and every number on this page.

MIT © Devanshu Biswas.
