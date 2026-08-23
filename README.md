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
python -m arc_ops.levels.l0_idempotency.demo   # every L0 number below, recomputed
python -m arc_ops.levels.l1_retry_budgets.demo # every L1 number below, recomputed
python -m arc_ops.levels.l2_cost_caps.demo     # every L2 number below, recomputed
python -m pytest -q                            # 369 tests, no network, no model
```

---

## The nine levels

| L | Level | The question | Status |
|---|---|---|---|
| **0** | **Idempotency** | If a tool call is retried, does the effect happen twice? | ✅ **built** |
| **1** | **Retry budgets** | When a dependency is failing, do my retries make it worse? | ✅ **built** |
| **2** | **Cost caps** | Can a run be stopped mid-flight, or do I only find out on the invoice? | ✅ **built** |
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
arc-ops config     # parse config.yaml, build the L0 store, the L1 policy and the L2 cap
arc-ops l0         # run every L0 measurement
arc-ops l1         # run every L1 measurement
arc-ops l2         # run every L2 measurement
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

## L1 — Retry budgets

Retries that ride out an outage instead of amplifying it. One sentence: **a retry
limit that is per-call does not bound anything the dependency feels.**
`max_retries=3` multiplies by a client count nobody chose, and the product is the
offered load during exactly the minute the dependency cannot serve it. Everything
below is measured by `python -m arc_ops.levels.l1_retry_budgets.demo`.

### 1. Naive retries turn a ten-tick dip into a thirty-nine-tick outage

A dependency serving 120 requests/tick drops to 40 for ten ticks, under a steady
100 intents/tick. The dip *by itself* can only fail 600 requests. Four fleets,
identical traffic, and an identical `max_retries=3` in the first three:

| config | ampl | peak | × normal | failures | after the cause cleared | damage × | recovery lag |
|---|---|---|---|---|---|---|---|
| **no_budget (control)** | 1.76 | **289** | 2.89 | **4,543** | **2,989** | **7.57×** | **+29 ticks** |
| no_budget, no jitter | 1.47 | 260 | 2.60 | 2,840 | 1,800 | 4.73× | +20 ticks |
| budget, ratio 0.1 | 1.02 | 137 | 1.37 | **730** | **0** | 1.22× | **+0** |
| budget + breaker | 0.84 | 131 | 1.31 | 1,224 | 201 | 2.04× | +2 ticks |

The amplification factor is the *least* interesting column. The one that matters
is **2,443**: requests that first arrived *after* the dependency was already
healthy and were failed anyway. Those requests had nothing to do with the
incident. That is the difference between a dip and an outage, and it is what
metastable failure means — the system stays down after the cause is gone,
sustained entirely by its own recovery attempts.

**The honest half, which points the other way.** The control permanently loses
**0** intents; the budget permanently drops **594** of the 600 the dip doomed. The
unbudgeted fleet *does* eventually rescue everything it set out to rescue — by
inflicting roughly 3,800 extra failures on traffic that was never involved. A
budget does not make the incident smaller. It decides who pays for it.

### 2. A budget is not a count

Identical `max_retries=3` in every row. The per-call limit is not what separates
them:

| limit | fleet ceiling at 100 req/tick | retries allowed during a *total* outage (1,000 calls) |
|---|---|---|
| no budget (control) | **400** = 4.00× normal | **3,000** |
| `max_retries=3` only | **400** = 4.00× normal | **3,000** |
| budget ratio 0.1 | **110** = 1.10× normal | **10** |
| budget ratio 0.25 | 125 = 1.25× normal | 25 |

Retries are funded by successes: each success mints `ratio` tokens and each retry
spends one. So during a **total** outage there are no successes, the bucket drains
to its floor, and retries stop *by construction* — 10 instead of 3,000, a factor
of 300. A retry count cannot do this. With nothing succeeding at all it still
permits three retries per call, forever.

Sweeping the per-call limit shows what it actually is:

| `max_retries` | no budget: lost / recovery lag | with a budget: lost / recovery lag |
|---|---|---|
| 0 | 600 / +0 | 600 / +0 |
| 1 | 425 / **+8** | 594 / +0 |
| 2 | 105 / **+24** | 594 / +0 |
| 3 | 0 / **+29** | 594 / +0 |
| 5 | 0 / **+29** | 594 / +0 |
| 8 | 0 / **+29** | 594 / +0 |

Without a budget the setting **saturates at 3** — turning it up to 5 or 8 changes
nothing at all, and turning it *down* only helps by losing requests. With a budget
it stops mattering entirely. A knob that only works by dropping traffic and then
stops responding is not a safety control.

### 3. Jitter is load-bearing; exponential backoff alone is not enough

200 clients fail at the same instant, because whatever broke broke for all of them
at once. Where do their retries land?

| schedule | peak slot | slots used | spread | fully synchronised rounds | overflow past 60 spare |
|---|---|---|---|---|---|
| fixed | **200** | 3 | 9 | **3 of 3** | 420 |
| exponential, no jitter | **200** | 3 | 25 | **3 of 3** | 420 |
| exponential + equal jitter | 100 | 20 | 25 | 0 | 80 |
| exponential + full jitter | 78 | 26 | 26 | 0 | 23 |
| decorrelated jitter | **33** | 80 | 94 | 0 | **0** |

Fixed and exponential have the **same peak**. A deterministic delay applied to a
synchronised population produces a synchronised population: exponential backoff
spreads retries across *rounds*, and the axis the dependency feels is *clients*.
Jitter is the only thing in the table that touches the second axis.

A result that went the other way from expected: against 60 spare capacity, **full
jitter is still not enough** — a peak of 78 against 60 re-fails 23 requests. Only
decorrelated jitter, where each client walks from its own last delay rather than
from the attempt number, gets absorbed.

### 4. A circuit breaker changes the failure mode; it does not remove one

Four phases: healthy (2% errors), partially degraded (30% errors, one shard of
three), fully down, then healed with nothing telling the breaker.

| threshold | false trips while healthy | trips while 30% broken | answers thrown away | load saved while down | detect | recover |
|---|---|---|---|---|---|---|
| 2 | **0** | 9 | **114** | 152 | +0 | +3 |
| 3 | **0** | 5 | **63** | 152 | +0 | +0 |
| 5 | **0** | 0 | 0 | 150 | +1 | +0 |
| 10 | **0** | 0 | 0 | 145 | +2 | +2 |
| 20 | **0** | 0 | 0 | 135 | +4 | +4 |

The false-trip worry turns out to be largely misplaced: a consecutive-failure
breaker trips **zero** times against a healthy dependency at 2%, and it takes a
**10%** background error rate before a threshold-3 breaker trips at all. The real
cost is *partial* failure. A breaker has one lever and it is all-or-nothing, so a
dependency that is 30% broken has 100% of its traffic shed — and the 114 answers a
threshold-2 breaker threw away were answers that *existed*. They are counted, not
estimated: the ground-truth outcome is drawn for every request, including the ones
the breaker refused to send.

Recovery is the half-open probe and nothing else. Being open is precisely the state
in which a breaker learns nothing, so the lag is a property of the cooldown:

```
t11  down     open   sent=False shed     -> open
t12  healthy  open   sent=False shed     -> open      # already fixed. nobody knows.
t13  healthy  open   sent=False shed     -> open
t14  healthy  open   sent=True  success  -> closed    # the probe, and only the probe
```

### 5. Retry only what is retryable — and the door L1 shares with L0

Three classes, and only one of them is a retry question. **Retryable** (503, 429,
502, 504, reset): try again. **Non-retryable** (400, 401, 403, 404, 409, 422): the
request is wrong, so every attempt after the first is waste *by construction*.
**Ambiguous** (timeout, lost acknowledgement): the client cannot tell whether the
effect landed — which is not an L1 question at all. It is L0 arriving through the
L1 door, and retrying is safe if and only if the call carries an idempotency key.

Twelve failed calls: five retryable, four non-retryable, and three ambiguous whose
effects *did* commit. The measurement imports L0 real `Ledger`, `GuardedHandler`
and `charge_without_key`, and runs the **same** policy through both:

| policy | L0 key | attempts | wasted | recovered | duplicates | overcharge |
|---|---|---|---|---|---|---|
| `retry_everything` (control) | no | 32 | **12** | 5 | **3** | **29,200¢** |
| `retry_retryable_only` | no | 17 | 0 | 5 | 0 | 0 |
| `retry_retryable_or_idempotent` | no | 18 | 0 | 5 | **1** | **7,700¢** |
| `retry_everything` | **yes** | 32 | **12** | 5 | 0 | 0 |
| `retry_retryable_or_idempotent` | **yes** | 18 | 0 | 5 | 0 | 0 |

All three policies rescue **exactly the same five calls**. They do not differ in
what they fix; they differ in what they break. And the two-by-two has the same
shape as L0 own key-versus-compare-and-set table:

| | wasted attempts | duplicate effects |
|---|---|---|
| neither | 12 | 3 (29,200¢) |
| L1 classifier only | 0 | **1 (7,700¢)** |
| L0 key only | **12** | 0 |
| both | 0 | 0 |

Neither mechanism covers the other failure. A retry classifier does nothing about
a duplicate effect; an idempotency key does nothing about four attempts at a 400.

There is a third cost the safe-looking policy pays instead. `retry_retryable_only`
never retries an ambiguous call, so it produces zero duplicates and leaves **3**
calls where the client never learns whether the effect landed. Safe is not the same
as correct.

### 6. Two settings with no default anywhere

`budget_ratio` and `jitter` are both required by `build()` and have no default
anywhere in the stack — the same rule as L0 `window_seconds`. `jitter: none` is a
legal and measured answer; it just has to be chosen out loud. `arc-ops config`
prints the live policy and both ceilings side by side.

---

## L2 — Cost caps

A ceiling that actually stops a run, not a bill you read afterwards. One sentence:
**a cap is a number *and* a place, and the place is the half nobody writes down.**
`max_cost = $5` says nothing about what happens when the fifth dollar is spent
halfway through a tool call that cannot be interrupted. Everything below is
measured by `python -m arc_ops.levels.l2_cost_caps.demo`.

The reference run is a month-end close: 6 steps, 8 calls, **72 billing units, 741
cents** — and **400 of those 741 cents are one indivisible unit**, a bulk reprice
that bills once and cannot be stopped once it has started. That single attribute
drives most of the level.

### 1. A dashboard is not a cap

Three delays sit between a budget being exceeded and anything reacting, and they
compose: reporting granularity, aggregation lag, poll interval. Ceiling 250 cents,
identical work:

| observer | reacted at tick | ticks late | spend | overrun |
|---|---|---|---|---|
| **after the run (control)** | 72 | 41 | **741** | **491** |
| poll 10, lag 5, per step | 50 | 19 | 626 | 376 |
| poll 1, lag 5, per chunk | 36 | 5 | 551 | 301 |
| poll 1, lag 0, per step | 41 | 10 | 581 | 331 |
| poll 1, lag 0, per chunk | 31 | **0** | **521** | **271** |

Enforcing at all is worth **220¢** on this run; making the telemetry instant is
worth another **105¢**. And the best observer money can buy still overruns by
**271**, because the 400-cent call had already started.

**The measurement that makes "we have a spend dashboard" not an answer: the cost
of a fixed delay is not fixed.** Sweep the ceiling across all 741 possible values
with the observer held constant at one tick of lag:

| one tick of lag | marginal cost |
|---|---|
| cheapest ceiling | **3¢** |
| dearest ceiling (110) | **400¢** |
| spread | **133×** |

Same delay, same poll rate, one tick late in every single row. Only the money
moves, because a uniform delay applied to a non-uniform burn rate produces a
non-uniform bill. Seconds are the wrong unit for this and cents are the right one.

A second thing people get backwards: **a slow poll swallows the lag entirely.** At
poll 10 and poll 20, removing five ticks of aggregation lag is worth **exactly
zero** — the enforcer was not going to look during it anyway.

### 2. Where you check decides what you can stop

Same ceiling, four places, identical work. `run_end` is the control — perfect
accounting with no authority to act on it:

| check at | ceiling 100 → bill | overrun | ceiling 250 → bill | overrun |
|---|---|---|---|---|
| **run_end (control)** | 741 | **641** | 741 | **491** |
| step | 121 | 21 | 581 | 331 |
| call | 109 | 9 | **521** | **271** |
| chunk | **101** | **1** | **521** | **271** |

Read the ceiling-250 column twice. **Per-chunk and per-call are identical**,
because the unit that crosses the line is the 400-cent reprice and no cap can
split it. Swept across all 741 possible ceilings:

| check at | mean overrun | max overrun | exact at | worst bill |
|---|---|---|---|---|
| run_end (control) | 370.00 | 740 | 1 ceiling | 741× |
| step | 163.65 | 459 | 6 | 24× |
| call | 129.96 | **399** | 8 | 24× |
| chunk | 108.66 | **399** | 72 | **4.27× (ceiling 122)** |

**The finest granularity you can build has exactly the same worst case as the
cheapest one**, and it is byte-identical at **445 of 741 ceilings (60%)**. It saves
21.3¢ per ceiling on average — real, and not where anybody thinks it is. Fine
granularity helps in the cheap region; the money is in the calls nothing can
split. A ceiling of **122¢ produces a bill of 521¢** however finely it is checked,
and no cap on this run can ever beat `cap + 400`.

### 3. Estimation before the call, not accounting after it

Accounting cannot refuse a call: it knows the spend *before*, and what matters is
the spend *after*. A pre-flight estimate can refuse — and it is wrong in both
directions. Fleet of 200 runs, ceiling 1,200¢, estimator error ±60%:

| safety × | completed | overrun | false refusals | tasks lost to caution |
|---|---|---|---|---|
| 50% | 129 | **1,894** | 0 | 0 |
| 100% | 128 | 419 | 17 | 1 |
| 150% | 120 | 27 | 45 | 9 |
| **200%** | 107 | **0** | **70** | **22** |
| 300% | 80 | 0 | 110 | 49 |

A **perfect** estimator (zero error, safety 100%) produces **0 overrun and 0 false
refusals** — so every overrun above is an *information* problem, not an enforcement
one. But once the estimator has any error at all, **no safety multiplier zeroes
both**: getting the overrun to zero costs 70 false refusals out of 200 runs and 22
tasks that would have finished. A false refusal never appears on the invoice, which
is exactly why a level about invoices has to count it.

The errors are also not evenly distributed. At safety 100%, **322 of the 419 cents
of overrun (77%) come from calls that cannot be interrupted**, though those calls
are only 42% of the spend. Under-estimating a stream is cheap; under-estimating an
indivisible purchase is the whole breach.

| estimator error | cheapest safety × with zero overrun |
|---|---|
| ±0% | 100% (and zero false refusals) |
| ±20% | 125% |
| ±60% | 200% |
| ±80% | **no multiplier in the sweep achieves it** |

### 4. A hard abort leaves partial work — and the cap does not save money

Half a task is worth nothing to whoever asked for it, so the number is not spend.
It is **cost per completed task**. Fleet of 200, no cap at all: 200 completed,
209,244¢, **1,046¢ per delivered task**.

| cap | completed | spend | wasted | waste % | cost/task | vs control |
|---|---|---|---|---|---|---|
| 400 | 24 | 94,031 | **84,520** | **90%** | **3,918** | **3.74×** |
| 800 | 87 | 155,187 | 100,424 | 65% | 1,784 | 1.71× |
| 1,200 | 142 | 188,730 | 74,327 | 39% | 1,329 | 1.27× |
| 2,000 | 195 | 207,836 | 10,637 | 5% | 1,066 | 1.02× |
| 2,500 | 200 | 209,244 | 0 | 0% | 1,046 | 1.00× |

**Every ceiling that changes anything at all makes cost per delivered task worse
than having no cap.** Not one row in the sweep improves it. At cap 400 the cap
"saved" 115,213¢ of spend and **90% of everything it did spend bought nothing**. A
cap does not reduce cost; it reclassifies it from delivered work into waste. Who
absorbs that is not the budget owner — it is whoever asked for the task that died
at ninety per cent, and their loss appears nowhere in the spend report the cap was
installed to improve.

**And retrying is worse than doing nothing.** 58 runs aborted at ceiling 1,200:

| recovery | attempts | finished | spend | every attempt identical |
|---|---|---|---|---|
| drop | 58 | **0** | 74,327 | — |
| **restart** | 696 | **0** | **891,924** | **yes** |
| resume from checkpoint | 116 | **58** | **102,198** | no |

Restarting under the same ceiling **never finishes anything, ever**: attempt twelve
bills the identical amount as attempt one, because it fails in the identical place.
It is not slow recovery, it is a loop with an invoice — 8.7× the spend for zero
deliveries. Resume finishes all 58 for **1.08× the uncapped price**, which makes
the cap very nearly free.

Checkpoints are not free either. Against the honest alternative — eat the wasted
first attempt, then rerun with the cap lifted (74,327 + 94,841 = **169,168¢**) —
408 checkpoints were written and the **breakeven is 164¢ per step**. Above that,
writing the state down costs more than the work the state saves.

### 5. The L0 door: a resumed run must not re-do effects

Resuming replays the step that was in flight, and the calls inside it that had
already committed their effects commit them again. That is a duplicate effect
caused by a *cost control*, and L2 cannot fix it. Real L0 `Ledger`, real
`GuardedHandler`, money in cents:

| recovery | L0 key | replayed calls | duplicate effects | duplicate ¢ |
|---|---|---|---|---|
| restart | no | 666 | **259** | **662,900** |
| restart | **yes** | 666 | 0 | **0** |
| resume | no | 49 | **18** | **44,900** |
| resume | **yes** | 49 | 0 | **0** |

Checkpointing cuts the duplicated money by **93.2%** and **not to zero**. Only the
key removes it. And the key does nothing about the 891,924¢ a restart re-spends.
Neither mechanism covers the other failure — the same conclusion L0 reached about
keys and compare-and-set, and L1 reached about classifiers and keys.

### 6. Concurrency defeats a naive counter

One budget, eight workers, 200¢ each, 1,000¢ cap. The check and the act are two
operations, so a `threading.Barrier` forces every read before any write and the
failure is deterministic rather than flaky — the same harness L0 uses on its claim
race:

| meter | admitted | committed | **counter says** | overspend | counter wrong by |
|---|---|---|---|---|---|
| **check_then_act (control)** | 8 | **1,600** | **200** | **600** | **1,400** |
| atomic reservation | 5 | **1,000** | 1,000 | **0** | **0** |
| sharded (cap ÷ workers) | **0** | **0** | 0 | 0 | 0 |

Two failures, not one. The budget is overspent by 60% **and the counter reports 200
of the 1,600 cents**, so the overspend is invisible on the very meter installed to
catch it. The overspend is `N × cost − cap` exactly, at every worker count.

The plausible fix is worse in the other direction. Sharding the budget removes the
race by making the budget unusable: past **6 workers** (`cap ÷ cost + 1`, predicted
and measured) a 1,000¢ budget **cannot fund a single 200¢ call** and refuses
everything while spending nothing. Only the atomic reservation spends exactly the
budget and reports it correctly.

### 7. Two settings with no default anywhere

`max_cost_cents` and `check_at` are both required by `build()` and have no default
anywhere in the stack — the same rule as L0 `window_seconds` and L1 `budget_ratio`.
`check_at: run_end` is a legal and measured answer (it is what a dashboard is); it
just has to be chosen out loud. `estimate_safety` is required only when
`use: hard_abort`, because only a policy that refuses calls needs a pre-flight
number. **Both controls must still state the ceiling they are ignoring**, so a
control row and an enforcing row are comparable numbers rather than two different
experiments.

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
    l1_retry_budgets/
      rng.py                         one seeded LCG, shared with the browser port
      backoff.py                     fixed | exponential | equal | full | decorrelated
      budget.py                      token bucket, count-only, NoBudget (control)
      breaker.py                     the state machine and both halves of its trade
      storm.py                       the tick-by-tick metastable simulation
      classify.py                    retryable | non-retryable | ambiguous, and L0
      demo.py                        every measurement, printed
    l2_cost_caps/
      run.py                         calls, steps, runs; interruptible or not
      meter.py                       run_end (control) | step | call | chunk
      observe.py                     poll interval, aggregation lag, granularity
      estimate.py                    pre-flight estimates and both error curves
      abort.py                       cost per completed task, resume vs restart, L0
      race.py                        one budget, N workers, forced interleaving
      demo.py                        every measurement, printed
    l3_approval_gates/ ... l8_incident_response/    placeholders that raise
tools/make_placeholders.py           refuses to overwrite a level that is built
tests/                               369 tests, no network, no model
```

## Honest scope

This is a **teaching repo with working code**, not a framework and not
production-ready. The stores are an in-memory dict and a single sqlite file;
a real deployment needs the same claim against Postgres or Redis with the
timeouts, connection handling and observability that implies. The delivery
simulator is deterministic on purpose — it models lost acknowledgements, not a
real broker.

The L1 storm is a discrete-tick queue simulation and not a network: no propagation
delay, no connection pools, no partial responses, FIFO against a fixed per-tick
capacity. Numbers out of it are exact and reproducible, and they are *not*
forecasts for your service. What *is* real and portable: the ceiling arithmetic,
the fact that a success-funded budget self-extinguishes during a total outage, the
histogram showing that exponential backoff leaves a synchronised fleet
synchronised, and the two-by-two with L0.

The L2 cost model is integer cents over a synthetic run shape, not a token
counter wired to a provider price list: no rate limits, no cache hits, no
per-model tiers, and the checkpoint overhead is a flat per-step number rather
than a serialisation cost. What *is* real and portable: an uninterruptible call
cannot be stopped by any cap however finely it is checked, a fixed telemetry
delay does not have a fixed price, a hard abort converts spend into waste rather
than removing it, a restart under the same ceiling makes no progress at all, and
a shared budget guarded by check-then-act overspends *and* misreports.

MIT © Devanshu Biswas.
