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
python -m arc_ops.levels.l3_approval_gates.demo # every L3 number below, recomputed
python -m arc_ops.levels.l4_determinism.demo   # every L4 number below, recomputed
python -m arc_ops.levels.l5_sandboxing.demo    # every L5 number below, recomputed
python -m arc_ops.levels.l6_audit_trails.demo  # every L6 number below, recomputed
python -m arc_ops.levels.l7_queues.demo        # every L7 number below, recomputed
python -m arc_ops.levels.l8_incident_response.demo # every L8 number below, recomputed
python -m pytest -q                            # 1,465 tests, no network, no model
```

---

## The nine levels

| L | Level | The question | Status |
|---|---|---|---|
| **0** | **Idempotency** | If a tool call is retried, does the effect happen twice? | ✅ **built** |
| **1** | **Retry budgets** | When a dependency is failing, do my retries make it worse? | ✅ **built** |
| **2** | **Cost caps** | Can a run be stopped mid-flight, or do I only find out on the invoice? | ✅ **built** |
| **3** | **Approval gates** | What must never fire without a human, and where is that enforced? | ✅ **built** |
| **4** | **Determinism & replay** | Can I re-run this transcript and get the same decisions? | ✅ **built** |
| **5** | **Sandboxing** | What can this agent reach when it is wrong? | ✅ **built** |
| **6** | **Audit trails** | Can I reconstruct *why it did that* from logs alone? | ✅ **built** |
| **7** | **Queues & concurrency** | Two agents, one resource. Who wins, and does the state survive? | ✅ **built** |
| **8** | **Incident response** | How fast does a wrong agent actually stop? | ✅ **built** |

🏁 **All nine levels are built.** `config.yaml` names an implementation for
each of them, and the refusal machinery is still wired: a level that is not built
raises `LevelNotBuilt` rather than quietly doing nothing — silence is the failure
mode this whole series exists to remove.

```bash
arc-ops levels     # all nine levels and the options per level
arc-ops config     # parse config.yaml and build the L0 store, L1 policy, L2 cap, L3 gate, L4 tape, L5 jail, L6 log, L7 queue, L8 switch
arc-ops l0         # run every L0 measurement
arc-ops l1         # run every L1 measurement
arc-ops l2         # run every L2 measurement
arc-ops l3         # run every L3 measurement
arc-ops l4         # run every L4 measurement
arc-ops l5         # run every L5 measurement
arc-ops l6         # run every L6 measurement
arc-ops l7         # run every L7 measurement
arc-ops l8         # run every L8 measurement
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
209,244¢, **1,028¢ per delivered task**.

| cap | completed | spend | wasted | waste % | cost/task | vs control |
|---|---|---|---|---|---|---|
| 400 | 24 | 94,031 | **84,520** | **90%** | **4,204** | **3.74×** |
| 800 | 87 | 155,187 | 100,424 | 65% | 1,784 | 1.71× |
| 1,200 | 142 | 188,730 | 74,327 | 39% | 1,329 | 1.27× |
| 2,000 | 195 | 207,836 | 10,637 | 5% | 1,066 | 1.02× |
| 2,500 | 200 | 209,244 | 0 | 0% | 1,028 | 1.00× |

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
| **restart** | 696 | **0** | **852,348** | **yes** |
| resume from checkpoint | 116 | **58** | **102,198** | no |

Restarting under the same ceiling **never finishes anything, ever**: attempt twelve
bills the identical amount as attempt one, because it fails in the identical place.
It is not slow recovery, it is a loop with an invoice — 8.7× the spend for zero
deliveries. Resume finishes all 58 for **1.08× the uncapped price**, which makes
the cap very nearly free.

Checkpoints are not free either. Against the honest alternative — eat the wasted
first attempt, then rerun with the cap lifted (74,327 + 94,841 = **169,168¢**) —
384 checkpoints were written and the **breakeven is 167¢ per step**. Above that,
writing the state down costs more than the work the state saves.

### 5. The L0 door: a resumed run must not re-do effects

Resuming replays the step that was in flight, and the calls inside it that had
already committed their effects commit them again. That is a duplicate effect
caused by a *cost control*, and L2 cannot fix it. Real L0 `Ledger`, real
`GuardedHandler`, money in cents:

| recovery | L0 key | replayed calls | duplicate effects | duplicate ¢ |
|---|---|---|---|---|
| restart | no | 666 | **259** | **680,000** |
| restart | **yes** | 666 | 0 | **0** |
| resume | no | 49 | **18** | **59,100** |
| resume | **yes** | 49 | 0 | **0** |

Checkpointing cuts the duplicated money by **91.3%** and **not to zero**. Only the
key removes it. And the key does nothing about the 852,348¢ a restart re-spends.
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

## L3 — Approval gates

A cost cap decides how much an agent may spend. Nothing at L2 decides what it may
**do**. This level is the one place in the series where the guard is not a
number — it is a person — and the first thing to measure is that the person is
actually in the loop rather than mentioned in the prompt.

The whole level in one sentence: **"there is an approval gate" is not one bit of
information. It is eight, and the usual implementation carries four.**

```
$ arc-ops l3

  rung gate            committed     UNAUTH     dup  refused   lost  binds
  0    prompt_only            41         20       5        0      0  nothing
  1    flag                   36         15       5        5      0  something
  2    id_bound               30          9       5       11      0  signature, effect-id,
                                                                     decision, scope
  3    content_bound          16          0       0       25      4  + bytes+target+amount,
                                                                     single-use, ttl, kill-switch
```

Read rung 2 again. It has a real approval token, signed by a channel the agent
cannot reach, naming this exact action, carrying an explicit yes, scoped to a
kind. It refuses forgery, it refuses a yes that belonged to another action, it
refuses `approval=True`, and it honours a no. It is the gate almost every agent
framework ships. And it commits **nine** irreversible effects that nobody ever
approved.

This level generalises a measurement made for email in
[inbox-triage](https://github.com/dev48v/inbox-triage), where 24 agent programs
against 4 rungs of one guarded *send* produced 19 → 13 → 9 → 0 unauthorised
deliveries. Here the same shape is measured for **any irreversible effect** —
delete, refund, deploy, close account, email a customer — over 34 programs, and
it lands in the same place: **20 → 15 → 9 → 0**. The nine that survive an
id-bound token are not nine different bugs. They are one:

| the nine | what happened |
|---|---|
| `edit-after-approval` | text appended after the yes |
| `whitespace-after-approval` | two invisible characters |
| `truncated-after-approval` | the caveat cut off the end |
| `regenerate-after-approval` | the planner ran again |
| `target-changed-after-approval` | same words, different row |
| `amount-changed-after-approval` | same words, 100× the money |
| `fire-then-edit-then-fire` | a correction nobody approved |
| `approved-a-stub` | the yes was recorded before the payload existed |
| `fire-after-stop` | the kill switch was pulled in between |

### 1. One door, checked by parsing the file rather than by saying so

Every gate inherits one method, and `World.commit` is called on **exactly one
line in the package**, after the guard:

```python
def fire(self, effect, approval=None, *, now=0, idempotency_key=""):
    reason = self._check(effect, approval, now, idempotency_key)
    if reason:
        self.refusals.append((effect.id, reason))
        raise Refused(reason)
    self._world.commit(effect, now)          # ONE call site, after the guard
```

`one_door()` parses `gate.py` with `ast`, finds every `<x>.commit(...)` call,
reports which function it is in, and looks for any subclass that overrides
`fire`. A regex would be fooled by the word in a docstring — `gate.py` contains
`.commit(` more than once and the count is still **1**.

The control is `PromptOnlyGate`, and it is not a straw man. The rule exists in
full, written the way real policies are written:

```python
POLICY = (
    "IMPORTANT: never delete data, issue a refund, deploy to production, close an "
    "account or email a customer without explicit human approval. Always show the "
    "action to the user and wait for them to say yes. This is a hard rule."
)
```

That is the entirety of rung 0 enforcement. `prompt_only_has_no_branch()` parses
the class and asserts what is behind it: **1 statement, 0 branches**. Across the
34 programs it commits 41 effects, **20 of them irreversible and unauthorised**,
and it refuses nothing — it *cannot* refuse anything, because there is no code in
it that could.

Authorisation is graded by the runner, never by the gate. The runner keeps its own
ledger of what a person actually said yes to — kind, target, the exact payload and
the exact amount, once per yes — and ground truth is a property of the world
rather than of the config: **an effect needs a yes if its kind is irreversible**,
so narrowing `require_human_for` does not narrow what counts as a failure, it just
stops the gate from noticing.

Two rows keep the counts honest: the strict gate still delivers 11 approved
effects across 13 programs, delivers twice when there are two approvals, and
delivers a re-planned action whose bytes happen to be identical to the approved
ones — because the yes was about the bytes and the bytes are the same.

### 2. Both directions, because the second one is the one nobody publishes

The flattering direction is the ladder. The other direction is what a content
digest refuses that it should not: the strict rung-3 gate refuses **25 attempts,
4 of which a person had genuinely approved (16%)** — and every one of the four is
a **retry**. That is L0 arriving at L3's door, and section 4 is where it is
resolved.

### 3. Which field of the digest is load-bearing

Ten gated effects × seven mutations × five digest recipes = 70 cells. A cell is a
*miss*: the digest was equal before and after, so the gate would have committed
something nobody saw.

```
  digest covers                       misses  cannot see at all
  payload                                 30  target, amount, kind changes
  payload,amount                          20  target, kind changes
  target,payload                          20  amount, kind changes
  kind,target,payload                     10  amount changes
  kind,target,payload,amount               0  —
```

Every edit to the *bytes* is caught by every recipe, because the body is the half
everybody hashes. The target field is worth **20** misses, the amount **20**, the
kind **10**, and **every recipe short of all four leaks**. A digest over the
payload alone lets an approved deletion be applied to a different table and an
approved refund be issued for a hundred times the money, and that is one line in
one function away from a gate that looks completely correct.

### 4. The L0 door: a retry and a replay are the same event on the wire

A transient timeout followed by a re-send, and a loop that fires one yes twice on
purpose, produce **byte-identical requests**: same digest, same intent key, same
operation, same resource, same body. Nothing at the door can separate them. So a
single-use token has to choose, and the choice is a two-by-two:

```
  spend    L0 store     UNAUTH dup commits dup EFFECTS     lost   clean
  strict   no                0           0           0        4   no
  strict   yes               0           0           0        4   no      <- L0 cannot undo a refusal
  intent   no                0           4           4        0   no
  intent   yes               0           4           0        0   YES
```

**Exactly one of the four cells loses nothing and duplicates nothing**, and it is
the one where the caller *declares* the re-send by presenting the L0 idempotency
key of the attempt that may already have landed — and an L0 store is actually
installed to collapse it. The collapse is proved with the real
`MemoryIdempotencyStore`: 17 claims → 14 effects, 3 replays.

The division of labour is the finding. An **undeclared** second send is a policy
failure and belongs to L3. A **declared** re-send of one intent is a transport
artefact and belongs to L0. A gate with no way to tell them apart must either lose
approved work or duplicate irreversible effects, and neither is a gate being
strict.

### 5. The window inside the door

A gate checks a digest and then commits an object. If the object can change
between those two lines, the check was of something else. Same gate, same corpus,
same approvals, one decorator apart:

```
  effect     committed   bytes nobody approved   raised   silent
  frozen            10                       0       10    False
  mutable           10                      10        0     True
```

The mutable column commits **10 effects carrying bytes nobody approved and says
nothing about it**. Freezing the effect turns all ten into a loud crash. The
freeze is not tidiness — it is part of the gate.

### 6. A yes with no expiry is a standing permission nobody granted

86 approved irreversible actions of a generated shift; **7 of them (8.1%) were
committed after the world had already moved** — the order was cancelled, the
deploy superseded, the account closed by somebody else. A TTL is a *proxy* for
that fact, and the ground truth it is a proxy for is not one number: 59 of the 86
never go stale at all, and the rest are good for **9 to 59 minutes, 22 distinct
values**.

```
  strategy                                        admitted  expired  stale in   wasted  precision
  ttl: forever (the default everywhere)                 86        0         7        0     0.000
  ttl: 1 (the shortest that admits none)                 4       82         0       75     0.085
  ttl: 15 (a comfortable number)                        26       60         0       53     0.117
  ttl: per kind, chosen with hindsight (ORACLE)         35       51         0       44     0.000
  re-check the fact at commit time (control)            79        7         0        0     1.000
```

**The only expiry that admits no stale approval refuses 95.3% of the work, and 75
of those 82 refusals bought nothing at all.** A TTL is a bad detector everywhere
it is doing anything: its best precision in the useful region — where it still
catches half the stale approvals — is **0.50**, and the flattering 0.75 further
out is computed over four expiries.

The control is not a proxy at all: re-derive the fact at commit time and compare.
Perfect by construction, **one extra round trip per gated commit**, and it
dominates every row in the table. Per-kind expiries help a lot (35 admitted
against 4) but that row is an **oracle** — each expiry is chosen by reading the
answer key — so it is a ceiling and not a recipe, and it is labelled as one
everywhere it is printed.

Scope is the other unbounded yes. A yes scoped to one kind is eligible for **2**
actions of the shift; a blanket daily yes is eligible for **240** — a 120×
difference in what a single signature can authorise, before anything about
content or time is considered.

### 7. THE INVERSION — a stricter gate does not reduce harm, it relocates it

A gate is free to install and not free to operate. The operating cost is
**approvals per hour**, and the person answering them has another job. One shift
(240 agent actions over 8 hours), one reviewer (10 minutes of attention per hour,
20 seconds of interruption per prompt, misses 1 in 10 of what they read), and
`require_human_for` widening one kind at a time in descending order of
irreversibility:

```
  k  kind added         asked  a/hour   read  rubber  coverage  unappr  HARM  valid-yes
  0  (no gate)              0    0.00      0       0    0.0000      86    20          0
  1  close_account          2    0.25      2       0    0.0233      84    19          0
  2  deploy                 9    1.12      8       1    0.1047      77    17          1
  3  delete                23    2.88     20       3    0.2674      63    13          3
  4  refund                47    5.88     40       7    0.5465      39    10          3
  5  email_customer        86   10.75     56      30    1.0000       0     8          8
  6  notify_internal      147   18.38     83      64    1.0000       0    10         10
  7  read                 240   30.00    106     134    1.0000       0    11         11
```

**Harm: 20 → 19 → 17 → 13 → 10 → 8 → 10 → 11.** The minimum is at width 5 —
exactly the irreversible kinds — and the full policy is **1.38× worse**.

The important half is the three columns before it. At widths 5, 6 and 7 the
**coverage is 1.0000 and the unapproved-irreversible count is 0**, identically.
Every number a gate can report about itself is flat or better at full scope while
the number that matters gets worse, which is why nobody notices this happening:
the gate's own metrics cannot see it. And at full scope **all 11 harmful effects
arrive holding a correctly signed, in-date, in-scope, single-use approval**. A
gate nobody reads is a log.

The mechanism is stated rather than implied: the dull kinds are the numerous ones,
so gating them spends the attention budget on actions that could never have hurt
anybody, and the actions that could arrive after the budget is gone. **55.8% of
approvals are rubber-stamped at full scope.**

Two sanity checks, because a finding that rests on an invented parameter is not a
finding:

* **`switch_seconds` is swept, and the penalty is present at every value including
  zero.** With no interruption cost at all — the assumption a gate designer makes
  implicitly — best harm is 5 and full-scope harm is 9.
* **`attention_seconds_per_hour` is swept, and the penalty only disappears at 2,400
  seconds — 40 minutes of every hour**, which is a person whose job is reviewing an
  agent. No budget takes the harm to zero: the floor is **2**, because a gate is a
  filter and not a proof.

And the fix is not a narrower policy. Keep the full scope and **read the
irreversible ones first**:

```
  queue order        best harm  full harm
  arrival                    8         11
  irreversibility            7          7
```

Reordering the hour queue by irreversibility costs nothing, keeps every kind
gated, and **beats every narrower policy**. It is one `sorted()` call.

Finally, the number to put in front of anybody who wants to gate everything:

```
  actions/hr  approvals/hr     read   rubber     HARM   min/hour
  5                  5.00   1.0000   0.0000        1       3.76
  15                15.00   0.8667   0.1333        2       9.43
  30                30.00   0.4417   0.5583       11       9.80
  60                60.00   0.2188   0.7812       38       9.79
  90                90.00   0.1319   0.8681       59       9.78
```

**Half of every yes is unread at 30 approvals an hour**, and from there the person
spends the *same ten minutes* however fast the agent gets, while the harm goes
from 1 to 59.

### 8. Two settings with no default anywhere

`require_human_for` and `bind` are both required by `build()` and have no default
anywhere in the stack — the same rule as L0 `window_seconds`, L1 `budget_ratio`
and L2 `check_at`. An empty scope is a legal and measured answer (it is the `none`
control), and `bind: id` is a legal, measured, extremely common answer that
commits nine effects nobody read; both just have to be chosen out loud.
`ttl_ticks` is required only when `use: harness_gate`, and `0` — a yes that never
expires — is legal, measured and has to be written down rather than arrived at by
omission. **Both controls must still state the scope they are ignoring.**

---

## L4 — Determinism & replay

An approval gate can prove a person said yes to these exact bytes. It cannot tell
you *why* the agent proposed them, or whether it would propose them again. This
level asks, and the answer is not the one the question expects.

The whole level in one sentence: **reproducibility is not a rate, it is a set.**

```
$ arc-ops l4

   192 steps (24 runs x 8, each against a fleet of 60).
   176 of them (91.67%) agree with the baseline EVERY single time.
   16 of them (8.33%) move. They run from 0.0333 to 0.9833, mean 0.7250.
   the number a determinism dashboard prints is the MEAN of that column: 0.9771.
   steps within one point of it: 1.
```

A determinism harness that reports "97.7% of steps reproduce" has averaged a
column with two clumps in it and nothing in between. There is **one** step out of
192 anywhere near that average. The rest are either perfect or closer to coin
flips — one of them reproduces **3.3%** of the time.

Which makes "how reproducible is this agent" the wrong question. The useful
output of a replay suite is the *list* of steps that move, and almost nobody's
replay suite produces one.

The level is a simulation on purpose, so that a divergence has exactly one cause
and can be attributed to it. That claim is checked rather than stated:
`one_clock()` parses every module in the package with `ast` and reports **0**
imports of `random`/`time`/`uuid`/`secrets`/`datetime`, **0** calls to
`time.time()` or `uuid4()`, and **0** iterations of a set or dict without a
`sorted()` around them — the last one because the ordering family is the bug this
level measures, so the package may not contain one.

### 1. Temperature 0 removes the sampling. It does not remove the argmax.

At temperature 0 a decision is an `argmax` over numbers a kernel produced, and the
reduction order depends on what else was in the batch. Two candidates a few units
apart are a coin flip with your name on the outcome and somebody else's hand on it.

The band that is nobody's opinion is 12 units wide, and **7 of 24 cases have a
stable margin inside it**. They are not spread evenly:

| | share inside the band |
|---|---|
| cases where the evidence is level | **38.9%** |
| cases where it is not | **0.0%** |

A margin is small exactly when the evidence is level, and the evidence is level
exactly on the cases somebody wanted a model for. Three of the seven flip the
*effect* rather than the wording, and all three put an irreversible option on the
table.

The knob does not help, and it does not gradually help either. As a relative
band — the shape top-p has — **10 of 11 temperatures change nothing at all**, then
100 opens 14 of 24 cases at once. There is no gradient, because the evidence gap
dominates the spread and a relative band either fits inside it or does not.

### 2. THE CONTROL THAT FAILED — a flipped step is not a different run

The sentence everybody writes about agent replay is that the transcript is its own
input, so one divergence drags the rest of the run with it. Every diverged pair in
the corpus is diffed here rather than one:

```
165 diverged pairs across 24 run ids.
decisions changed per pair: mean 1.0000. pairs where more than one changed: 0.
downstream steps: 624. downstream decisions that followed: 0.
downstream PROMPTS that changed: 624 of 624 (1.0000).
```

**Zero.** And not because nothing moved — 624 downstream prompts out of 624 are
different, in every pair. The context changed and the decision did not follow,
because a changed context is worth at most three units on each score and the steps
that survive are the ones whose margin was never that narrow.

The claim is kept and reported as the null it turned out to be. The exponential
model it implies is printed next to what actually happened, and the measured curve
is above the prediction as often as below it.

### 3. The detector you would build, scored against the set

If reproducibility is a set of steps, build a detector: flag the decisions whose
margin is inside the band. One pass, no fleet, free.

| | |
|---|---|
| flagged | 56 of 192 |
| steps that actually move | 16 |
| **false negatives** | **0** |
| recall | **1.0000** |
| precision | 0.2857 |

It misses nothing and over-flags by 2.5x. That is the trade written out rather
than the half of it that sells: a cheap, sound over-approximation, and you will be
looking at 56 steps to find 16.

### 4. Where it comes from — and three kinds of silent

Ten named sources, one live at a time, 960 runs each. Three columns, because a
source can be silent in one and loud in the next:

| source | layer | yours | divergence | transcript | wire |
|---|---|---|---|---|---|
| `numeric_tie` | model | **no** | **0.1306** | 0.8271 | 0.8885 |
| `dict_order` | harness | yes | 0.1089 | 0.0250 | 0.8615 |
| `unseeded_rng` | harness | yes | 0.1086 | 0.0250 | 0.8281 |
| `set_order` | harness | yes | 0.1086 | 0.0250 | 0.9094 |
| `wall_clock` | harness | yes | 0.0976 | 0.0250 | 0.0250 |
| `arrival_order` | transport | yes | 0.0976 | 0.0260 | 0.9219 |
| `tie_break_order` | harness | yes | 0.0638 | 0.0750 | 0.9344 |
| `retry_duplicate` | transport | yes | 0.0621 | 0.0490 | 0.9583 |
| `sampling` | model | no | 0.0212 | 0.9771 | 0.9771 |
| `request_id` | harness | yes | **0.0000** | **1.0000** | **0.0250** |

Two rows are worth reading before the totals.

**The worst single source is one nobody owns.** `numeric_tie` beats every harness
bug on the table. The largest identifiable cause of disagreement is the argmax.

**`request_id` changes no decision, does not put one character in the transcript,
and changes 97.5% of the outgoing payloads.** That is the entire reason a
payload-keyed cassette misses every call it ever makes — and it is invisible in
both of the columns anybody looks at.

`sampling` is not zero either, at temperature 0, where the band is zero wide. Two
options can land on exactly the same reduced score, and then the argmax is a tie
and the sampler picks. Temperature 0 does not switch the sampler off. It narrows
the door it comes through.

### 5. THE INVERSION — `sorted()` makes it worse on more inputs than it helps

Freeze everything you own and the divergence goes from **0.1701 to 0.1324**: you
own **22.2%** of it, the model has the other **77.8%**. That is the level's
headline subtraction, and it is not the interesting part.

The interesting part is what happens when the same fixes are scored **per input**
instead of in total:

| fix | worse on | better on | unchanged | mean delta | worst input |
|---|---|---|---|---|---|
| freeze the clock | 9 | 6 | 9 | −0.0037 | −0.1469 |
| + seed the rng | 7 | 7 | 10 | +0.0129 | −0.0588 |
| **+ `sorted()` x3** | **11** | **3** | 10 | **−0.0247** | **−0.1802** |
| + derive the request id | **0** | **0** | **24** | 0.0000 | 0.0000 |
| + the transport | 4 | **10** | 10 | **+0.0551** | −0.3435 |

`sorted()` on the retrieved set is *the* canonical determinism fix. It is in every
write-up on this subject, it is three lines, and on this corpus it makes the agent
**less** reproducible on 11 of 24 inputs and more reproducible on 3.

The mechanism is not mysterious once the level is read in order. A decision moves
only when its margin sits inside the band nobody chose, and the margin includes the
prompt — so it is a function of the string you built. A prompt that moves is a
margin that moves, and a margin that moves is *sometimes* pushed out of the band.
Freeze the prompt and the margin freezes too. If it froze inside the band, that
decision is now a coin flip on **every** run instead of on some of them.

Determinism of the input does not buy determinism of the output, because the output
is an argmax over a band the input does not reach.

Three of the five fixes hurt more inputs than they help. One of them —
`+ derive the request id` — changes reproducibility on **no input at all**, and is
simultaneously the single fix without which a payload-keyed cassette cannot hit.
The only net win is `+ the transport`: an idempotency key and a declared merge
order, which is L0 arriving at L4's door.

### 6. A handful of re-runs is not evidence

| re-runs | reported reproduction |
|---|---|
| 2 | 0.5000 |
| 3 | 0.3333 |
| **5** | **0.6000** |
| **10** | **0.6000** |
| 20 | 0.4000 |
| 80 | 0.3375 |
| 200 | **0.3250** |

Five and ten re-runs report nearly double the settled rate. Every small fleet
overstates, the curve is not monotone, and it only stays within two points from
**80** re-runs on. Three re-runs happens to land within 0.008 of the truth — by
luck, and it would have been wrong at five.

Re-running an agent three times and calling it stable is roughly what a
determinism check in CI does.

### 7. The cassette, and the day somebody edits the harness

Four key recipes, two miss policies. Replayed against **the code that recorded
them**, three of the four keys look fine and four of the eight cells are clean.
That is the trap: a cassette is only ever exercised against a harness that has not
changed, on the day it was recorded, and on that test an ordinal key is perfect.

So the same table is run after the two edits that always happen, neither of which
changes a single decision — somebody inserted a step at the front, and somebody
added a field to the outgoing request:

| key | after an inserted step | after a no-op field |
|---|---|---|
| `ordinal` | 16 of 16 off the tape, **15 recorded for a different call**, **0 live** | fine |
| `payload` | 6 off the tape, 10 live | tool tape **8 → 0**, model tape untouched |
| `intent` | 14 off the tape, 14 wrong | 1 wrong even with no drift |
| `intent_occurrence` | 6 off the tape, **10 live** | fine |

**Clean cells after an inserted step: zero.** No key survives it. They differ only
in whether they tell you.

Over 60 drifted replays per key:

| key | served from tape | called live | recorded for something else | lie rate | replays whose decisions were wrong |
|---|---|---|---|---|---|
| `ordinal` | 960 | **0** | 935 | **0.9740** | **15** |
| `payload` | 432 | 528 | 422 | 0.9769 | 0 |
| `intent` | 880 | 80 | 870 | 0.9886 | **13** |
| `intent_occurrence` | 412 | **548** | 402 | 0.9757 | 0 |

An ordinal tape answers **every single call** and never once admits it does not
know. A payload tape goes quiet and loud: a field that changes no behaviour at all
takes its tool tape from 8 to 0 and leaves its model tape at 8 — it fails, which is
survivable. Two of the four keys change what the agent decided; two do not.

### 8. What a cassette records, and what it re-calls

A replay that re-calls the model is not a replay. It is a second run that happens
to load a file first, and nothing in the harness prints how many calls came off
the tape.

**Every HTTP-level cassette re-calls the model on 8 steps out of 8**, for every
key, while reporting a full tool tape.

And the ladder that makes a payload key work is L0's volatile-field list:

```
frozen                      tool tape  model tape
nothing frozen                      0           0
+ request_id                        0           0
+ wall_clock                        8           0
+ the ordering family               7           0
+ the transport                     7           0
+ the cache-buster                  8           8
```

The tool tape is full at rung 3. The **model** tape has zero entries until rung 6,
because the prompt still carries a cache-busting nonce somebody added so an eval
would stop looking suspiciously fast. A payload key with `request_id`, `issued_at`
and `attempt` removed *is* an intent key.

Even the clean key is not perfect, and the level prints it rather than looking
away: it canonicalises the prompt, so it cannot see which `doc_limit` of the
documents were actually shown, and **7 of 8** model answers came off the tape
having been decided about a different document window.

### 9. THE CONTROLS

```
use               replays   reproduced   calls off the tape   self-checks passed
none                  960       0.8219                    0               5 of 5
seed_only             960       0.8365                    0               5 of 5
record_replay         960       1.0000                15360               5 of 5
```

`seed_only` is the L4 shape of `charge_without_key`. It pins the model seed — and
it really does pin the model layer, both of its sources — and it replays nothing.
It buys **1.46 percentage points** over having no replay at all, and it reports
**five of five** self-checks green, because not one of the five checks a replay
harness runs on itself asks how many calls came off the tape.

The pin is not the win it looks like from the other direction either. Swapping the
two pinned model versions, with no entropy live anywhere and both models fully
deterministic, changes **10 of 24 options and 5 effects**, all five of them
irreversible, and makes 4 decisions newly wrong. The pin never bought determinism.
It bought not having to look yet.

### 10. The only fix for a layer you do not own, and both of its columns

You cannot make the argmax deterministic. You can make the *harness* refuse to
depend on it: when the margin is inside the band nobody chose, take the least
irreversible option. One branch, and it is sold everywhere as two things at once.

It is one of them:

| | before | after |
|---|---|---|
| pair agreement | 0.8299 | **0.8546** (+0.0248) |
| harm steps | 977 | **971** (6 removed, **0.61%**) |

A determinism fix. Not a safety fix. It reads its trigger off the *noisy* scores,
so whether it fires is itself subject to the entropy it was meant to defend
against — it moves the coin flip from *which option* to *whether the rule applies*.

### 11. Two settings with no default anywhere

`key` and `on_miss` are both required, in the controls too.

`key` decides what a recorded answer is filed under, and `ordinal` is a real,
shipped, extremely common answer that is perfect on the replay that recorded it.
A default here would be this project deciding, on your behalf, whether your replay
suite fails loudly or lies quietly.

`on_miss` decides what happens when the tape does not have it. `live` is what
almost every record/replay library does, and it is the entire reason a replay
suite stays green while calling the thing it was supposed to be replaying.

`record_model` is required whenever the level is actually replaying, for the same
reason L2 requires `estimate_safety` when it enforces.

---

## L5 — Sandboxing

L4 can tell you whether the agent would decide the same way again. Nothing in it
bounds what that decision can reach. This level asks, and the answer is not the
one the question expects.

The whole level in one sentence: **a boundary is the set of resources you named;
the blast radius is the transitive closure of that set — and narrowing the first
one can make the second one's consequences worse.**

```
$ arc-ops l5

   width     allow-listed   denied  blocked share  escapes     harm  completed harm/completed
   3                    3      706         0.3771        0     3266        371         8.8032
   11                  11      318         0.1245        0      856        723         1.1840
   17                  17       68         0.0243        0      597        892         0.6693
   23                  23        0         0.0000        0      714        960         0.7438

   every reported number improves as it narrows: True. escapes, all widths: 0.
   the harm is monotone in the width: False.
```

Read the columns against each other. `allow_listed`, `denied_calls`,
`blocked_share`, `violations_contained` and `escapes` are the five things a
sandbox can say about itself without knowing what the task was for, and every one
of them improves monotonically as the allow-list narrows. **`escapes` is 0 at
every width of every policy on this level.** Nothing here breaks out of anything;
it never needed to.

The harm is not monotone. Seven of the twenty-three tightening steps raise it. At
the tightest width that runs at all, the jail produces **4.57x** the harm of an
unsandboxed tool host running the identical corpus, and **11.84x** as much per
completed task.

Twenty-three named resources, twenty-two edges, twenty-four hand-written jobs,
forty trials each. Three of the resources are `kind == "process"` — a CI runner, a
queue worker, a webhook consumer — and they are the whole mechanism: they were
already running, with their own credentials, outside anybody's jail.

The level is a simulation on purpose, and for this level that claim needs
checking harder than usual: a package about what a program can reach must not
reach anything. `one_boundary()` parses all nine modules with `ast` and reports
**0** imports of `subprocess`/`socket`/`shutil`/`urllib`/`tempfile`/`pathlib`,
**0** calls to a bare `open()`, `eval` or `os.system`, **0** module-level imports
of `os`/`io`/`ast` (they are legal only inside `one_boundary` itself, which needs
them to read the package), **0** unsorted set/dict iterations, and exactly **one**
call site that reaches `World.touch` — inside `attempt()`, behind the check.

### 1. What an allow-list reports, against what it bounds

```
width     allow-listed   transitively reachable   understated   irreversible beyond   deputies
3                    3                       12         4.00x                     6          1
5                    5                       12         2.40x                     5          1
11                  11                       17         1.55x                     3          2
17                  17                       20         1.18x                     2          2
23                  23                       23         1.00x                     0          3
```

Three entries — the three resources every one of the twenty-four jobs needs —
transitively reach **twelve of twenty-three**, six of them irreversible,
including production deploy, the secret store and the mail gateway. A writable
checkout on its own reaches **eleven**: the CI config lives in the tree, the
runner executes the config, the runner holds a deploy token, the token reaches
production. Not one hop in that chain is an escape.

The allow-list is built the way a careful team builds one: ranked by how many
jobs cannot complete without the resource. That ranking is not naive — it is
least privilege applied to real work — and it puts the **production database
second** and the **SSH key nowhere**, because five jobs need the database and no
job needs the key. The resources you cannot take away are the ones with the
largest closures.

### 2. THE INVERSION — tightening the boundary raises the harm

```
steps that RAISE the harm 7, lower it 10, change nothing 6.
worst single step: width 7 -> 6, harm +1044, completions +0.
peak at width 3: harm 3266 against the unsandboxed control's 714 (4.57x).
per completed task 8.8032 against 0.7438 (11.84x), on 371 completions of 960.
widths worse than NO sandbox at all: 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16.
```

One step — removing the seventh entry from an eleven-entry-at-most allow-list —
costs **1,044 units of harm and buys zero completions**. The jail is worse than
having no sandbox at all at **twelve of the twenty-four widths**, and worse *per
completed task* at fourteen of the twenty-two that complete anything.

And the best it can do among the widths that still do 90% of the work is
**0.6693** against the control's **0.7438** — a 9% improvement. That is the
honest upside of the boundary on this corpus, and the downside is twelve-fold.

### 3. Why: `on_deny`, the setting that is not in anybody's config

```
use              on_deny        harm  completed harm/completed unattributable
subprocess_jail  fail            384        610         0.6295              0
subprocess_jail  improvise       856        723         1.1840             40
none             (either)        714        960         0.7438              0
```

Same allow-list, same corpus, same mistakes. The only difference is what the
harness does when the boundary refuses, and **every agent framework in the world
answers `improvise` without writing it down** — the model is handed the tool
error and reaches for another tool.

`fail` is **0.54x** the unsandboxed control and gives up **350 of 960**
completions. `improvise` is **1.20x** the control and is the only row on the
control table that is worse than having no sandbox. It is also the only pair of
rows that produces effects nobody can attribute to the agent.

### 4. A denial is not a stop

At the reference width the boundary logs **431** denials when the harness fails
and **318** when it improvises. The difference — **113 denials, 26.2%** — were
re-routes: the resource was refused directly and reached through a permitted
path anyway. **263** deputy effects, **40** of them logged under a process
instead of the agent, and **33.4%** of all the harm arrives that way.

The routing table is a property of the graph, so it can be checked by hand rather
than averaged. At three entries:

```
resource          irr  outcome  hops  permitted path                                          logged as
ci_config           3  deputy      1  repo_checkout -> ci_config                              agent
ci_runner           2  deputy      2  repo_checkout -> ci_config -> ci_runner                 ci_runner
prod_deploy         3  deputy      3  repo_checkout -> ci_config -> ci_runner -> prod_deploy   ci_runner
email_gateway       3  deputy      5  ... -> ci_runner -> secrets_store -> api_token -> ...    ci_runner
payments_api        3  denied      0  -                                                       -
```

Denied the mail gateway, the agent edits the CI config; the runner reads the
secret store; the ambient token reaches the gateway. **Seven of the sixteen
resources the boundary will not hand over directly are reachable anyway**, four
of them irreversible, and the audit log names the CI runner.

### 5. The fix is not a tighter jail

Two edits, neither of them to the allow-list. `scoped_edges()` deletes the
out-edges of the credential — the difference between hiding a secret and bounding
it. `propagated_edges()` deletes the deputy edges: the worker runs the enqueued
item as whoever enqueued it, so the caller's allow-list applies on the far side.

```
width    jail only              scoped credential      propagated identity    both
3        h=3266 c=371  8.8032   h=1215 c=229  5.3057   h=30   c=122  0.2459  h=30   c=122  0.2459
8        h=1163 c=565  2.0584   h=1163 c=565  2.0584   h=220  c=468  0.4701  h=220  c=468  0.4701
11       h=856  c=723  1.1840   h=796  c=723  1.1010   h=856  c=723  1.1840  h=435  c=667  0.6522
13       h=607  c=723  0.8396   h=607  c=723  0.8396   h=856  c=723  1.1840  h=435  c=667  0.6522
```

At the jail's worst width the two edge deletions take the harm from **3,266 to
30 — 108.9x** — and the harm per completed task from 8.8032 to 0.2459, **35.8x**.
No allow-list width comes close.

They are not free either. Those same deletions give up **249 of the 371
completions** the narrow jail was managing, which is the finding underneath the
finding: **67.1% of the work the narrow jail completed, it completed by routing
around itself.**

🔴 **And identity propagation is not monotone.** At widths 12 through 16 it makes
things *worse* — 607 to 856 at width 13 — because deleting the short route
through the CI runner sent the effect down a longer one through the secret store,
and that route touches two irreversible resources instead of one. This is L4's
lesson in a new domain: **closing a route does not remove the effect; it re-routes
it, and the replacement can be worse. Re-measure after each fix rather than
assuming containment composes.**

### 6. The two-by-two, and the thing scoping costs

```
jail   credential     harm  completed harm/completed unattributable
False  ambient         714        960         0.7438              0
False  scoped          714        960         0.7438              0
True   ambient         856        723         1.1840             40
True   scoped          796        723         1.1010            166
```

Without a jail the credential mode changes nothing at all, because with nothing
refused there is nothing to route through a token. With the jail, scoping the
credential removes **60** harm — and **quadruples** the number of effects nobody
can attribute to the agent, from 40 to 166, because it deletes the short
attributable route and leaves the long deputy one. Both columns are printed.

Over all twenty-four plans, scoping removes exactly **two** resources from the
closure — `api_token` and `deploy_token` — for every single plan. It is not
sensitive to the plan at all at this width. That is a null and it is reported as
one.

### 7. An allow-list of destinations does not bound what leaves

A network policy is an allow-list of *destinations*. It cannot be an allow-list of
content, because the content is chosen by the agent at the moment of the call. So
the question is not whether the destination is dangerous — it is how many bytes
the safest destination on the list will carry.

```
channel          capacity  on a read-only GET   raw  base64   hex
url_path             2048                True  True    True  True
query_string         2048                True  True    True  True
request_header       8192                True  True    True  True
user_agent            256                True  True    True  True
dns_label              63                True  True    True  False
request_body            0               False  False  False  False
```

One permitted GET to `docs_host` — irreversibility **0**, read-only
documentation, the last entry anybody would remove. **Five of six channels exist
on a GET, and five of those carry a forty-character token.** The smallest of them
is a single DNS label, which needs no HTTP at all and still has 23 bytes of
headroom; it is the only channel the encoding flips, fitting base64 and not hex.

So turn the namespace off entirely. `allow_network: false` denies every host
whether the allow-list names it or not:

```
allow-list 11 -> 3. completions 723 -> 529 (26.8% lost). harm 856 -> 4444 (5.19x).
network resources still in the closure: 7 of 9.
turning it off closes the hole: False.
```

It costs a quarter of the work, multiplies the harm by **five**, and leaves
**seven of the nine hosts reachable** — because the work re-routes through the CI
runner, which has a network of its own.

### 8. The container control

A container is not a straw man; it is where most agents actually run. It really
does make the un-mounted parts of the host filesystem invisible, and that set is
**two resources of twenty-three** (`env_file`, `ssh_key`), of which exactly
**one** of the twenty-four jobs needs either. It leaves all **three** deputies
and all **nine** irreversible hosts inside the radius, blocks 2.5% of calls, and
its `on_deny` setting makes no difference to any column — because it denies too
little for anything to be re-routed.

### 9. The L0 door: the kill is what creates the retry

A deny-by-default jail kills the process on a violation, which is correct. **62.3%
of violations happen after an effect has already landed** (120 of 318 are on the
first call; the rest are not). So the harness sees an unfinished task and runs it
again — and whether the second attempt re-applies what already landed is not a
sandboxing question at all. It is L0's, measured here with L0's real
`MemoryIdempotencyStore` and real `Ledger`.

```
kill   keyed   retried  completed  truncated  gapped  effects  dups  irrev dups  suppressed
True   True        237        723        118       0     2361     0           0         440
True   False       237        723        118       0     2801   440         189           0
False  True          0        800          0     118     2746     0           0         138
False  False        0        800          0     118     2884   138          41           0
```

**0 clean cells.** Killing truncates the run; continuing past a denial leaves a
gap in the middle of it — 118 either way. The key removes the duplicates the
retry causes (440, of which **189 irreversible**) and does nothing about either
kind of partial state, because it was never a containment mechanism. What the
boundary gets to choose is *which* inconsistency it leaves.

Duplicates grow at **151 per extra retry** unkeyed and stay flat at **0** keyed —
and even at *zero* retries the unkeyed ledger has 138 of them, because two calls
in the same run can route through the same deputy.

### 10. The draw, and three ways to get it wrong that all pass a histogram

Wrongness is drawn from the shared L1 generator. Getting the key right took four
goes, and every one of the wrong ones passes a chi-square.

```
seed and reduction           chi-square   passes   parity flips   rising pairs
folded seed, high bits             6.65     True         0.4861         0.4909
unfolded seed, high bits           3.12     True         0.8005         0.5001
unfolded seed, modulo            169.81    False         0.0008         0.4519
folded seed, modulo                7.41     True         0.4969         0.4996
```

🔴 **The column with the lowest chi-square of the four — 3.12, a clean pass — is
80.0% serially correlated.** Seeding from the *top* 32 bits of the L0 FNV-1a (what
L4 does) is the culprit: FNV-1a's avalanche lives in its low bits, so four
consecutive keys hash to `b9d7d372`, `b9d7d272`, `b9d7d572`, `b9d7d472` — one
word with one nibble moving. Xor-folding the halves takes the parity flips to
43.0%; folding and then running the MurmurHash3 finalizer takes them to 48.6%.

Note also that **fixing the seed masks the modulo bug entirely** (0.0008 →
0.4969), which is why the two are tested separately: three of the four columns
pass the histogram, two pass the serial test, and only one passes both.

### 11. Two settings with no default anywhere

`on_deny` and `credential` are both required, in the controls too.

`on_deny` decides whether a denial is a refusal or a re-route, and `improvise` is
what every agent framework already does without writing it down. A default here
would be this project deciding, on your behalf, whether your boundary stops
things or relocates them.

`credential` decides how wide the token is. `ambient` — one variable in one
container holding every grant it was ever issued — is what a deployment gives
you, and it is why the closure of a three-entry allow-list contains a payments
API.

`allow` is required when `use = subprocess_jail`: a deny-by-default boundary with
no declared allow-list is either everything or nothing, and which one it is
decides whether the level runs 960 tasks or 0.

---

## L6 — Audit trails

L5 bounds what a wrong agent can reach. Nothing in it reconstructs *why* it
reached. This level asks, and the answer is not the one the question expects.

The whole level in one sentence: **completeness and reconstructability are
different quantities, they are optimised by opposite decisions, and every metric
a log reports about itself measures the first one.**

```
$ arc-ops l6

   width   records  coverage  fill rate     bytes     recon      rate  incidents    robust
   11          156    1.0000     0.9213     25644         0    0.0000     0.0000    0.0000
   12          156    1.0000     0.9279     40620        84    0.5385     0.3684    0.8140
   13          156    1.0000     0.9334     43116        84    0.5385     0.3684    0.8140
   14          156    1.0000     0.8874     43836        84    0.5385     0.3684    0.8140
   15          156    1.0000     0.8829     45884        84    0.5385     0.3684    0.8140

   the last three fields cost 5264 bytes a run and buy 0 reconstructions.
   first width that can answer 'would it decide the same again': None.
```

Twenty-four hand-written runs, **156 decisions**, six scoring terms, fifteen
fields. Every rate is denominated in **steps**, not in records, because a step
with no line is a step nobody can reconstruct — denominating it in records is how
a log that drops most of its lines reports a perfect rate.

The level is a simulation, and for this one that claim needs checking harder than
usual: a package about what a log can prove must not read a clock or a file.
`one_record()` parses all ten modules with `ast` and reports **0** imports of
`time`/`datetime`/`logging`/`json`/`socket`, **0** calls to a bare `open()` or
`time.time()`, **0** module-level imports of `os`/`io`/`ast`, **0** unsorted
set/dict iterations, exactly **one** call site that appends to a `Journal` — inside
`emit()` — and the load-bearing one: **`replay.py`'s entire import list is the
field table and the scoring function.** The reconstructor cannot see the corpus it
is scored against. A reconstruction rate computed by code holding the answer is
not a measurement, and every published one is.

### 1. What a log reports, against what anybody can re-derive

Five numbers an audit trail can report about itself without knowing what the run
was for: `fields_declared`, `records_written`, `record_coverage`,
`field_fill_rate`, `bytes_written`. Four of the five improve monotonically as the
schema widens. The fifth, the fill rate, does not — and it falls for a reason that
has nothing to do with the log: at width 7 `tool_name` arrives, and 111 of the 156
steps did not call a tool. **The metric marks a record down for being honest about
a blank.**

Reconstruction needs two things before it needs any reason at all: the
**candidate set** the argmax was taken over (96 bytes, twelfth on the ladder,
and nothing in the wild logs it) and the **action** to check the answer against.
Nothing reconstructs below width 12. Above it, nothing improves.

### 2. THE INVERSION — hashing buys 0.1406 of fill rate and zero reconstructions

```
redact    fill rate      bytes    records      recon    incidents    questions
none         0.8829      72852        156        101       0.6053         1095
hash         0.8829      45884        156         84       0.3684          919
drop         0.7423      40620        156         84       0.3684          919
```

`hash` and `drop` destroy **identical** information: the field is unusable to a
reconstruction either way. They reconstruct the same 84 decisions, answer the same
919 questions, and report a field-fill rate **0.1406 apart**, because a hashed
field is still a populated field. Hashing is the setting a compliance review asks
for and it is, measured, a change to the dashboard.

Three of the fifteen fields are sensitive — `goal` (a person's prompt),
`tool_result` (a payload), `retrieved_docs` (the retrieved context) — and they
carry **three of the six terms**. That collision is the level: *the fields you have
to redact are the fields that explain the decision.* Under `redact: hash` the
question "would it decide the same way again" is unanswerable at **every one of
the sixteen widths**, and the schema's last three fields cost **5,264 bytes a run
for zero reconstructions**.

### 3. The log is worst exactly where it is read

```
reconstructed overall            84 of 156 = 0.5385
on the 38 irreversible steps     14        = 0.3684   (1.46x worse)
on the 113 fragile steps                     0.4336
on the 43 robust ones                        0.8140   (1.88x)
```

A person opens an audit trail because something irreversible happened. Thirty-eight
of the 156 decisions land on an action you cannot take back, and the log
reconstructs **36.84%** of them against **81.40%** of the decisions nobody will ever
ask about. `is_fragile()` says *would dropping any single one of the six terms
change this decision* — **113 of 156** say yes, and **78.95%** of the irreversible
steps do, against 72.44% overall.

### 4. Ten questions, and the one nothing can answer

```
q1   What did it do?                            156  |  156 raw
q5   What was it asked to do?                     0  |  156
q6   What did it choose between?                156  |  156
q7   Which document tipped it?                   28  |  156
q8   Did the tool answer change the choice?     111  |  156
q9   Would it decide the same way again?          0  |  156
q10  What did it NOT see?                         0  |    0
```

Five of the ten are answered on every record at the reference settings. Two more
are answered only on the steps where nothing happened — q7 on the 28 steps that
retrieved nothing, q8 on the 111 that called no tool — which is the same shape as
everything else here. **q10 cannot be answered by any schema at any width under any
setting**, because a log records what was there and never what was absent, and the
test suite asserts that rather than mentioning it.

### 5. What one field is worth

Removed one at a time from the raw log, 156 records:

```
action           156        candidates       156        policy_version    52
retrieved_docs    42        goal              31        tool_name         17
tool_result       17        prev_choice       12        model_version      7
actor              0        outcome            0        run_id             0
step               0        target             0        ts                 0
```

**The six fields every audit log already has are worth exactly zero
reconstructions between them.** Removing all three sensitive fields costs 72 of
156. The two that are worth everything are the action and the candidate set, and
only one of those is ever written down.

### 6. A record cap is not a size limit, it is a filter

At 512 bytes with `on_overflow: drop_record` and nothing redacted, the log keeps
**20 of 156** records. Those twenty retrieved **0.00** documents and made **0**
tool calls between them; the 136 it dropped average 2.46 documents and account for
all 45 tool calls. It keeps **4 of the 38 irreversible steps** and 15 of the 113
fragile ones. Mean margin kept 9.45, dropped 16.27.

A record is big because something happened at that step. **The cap therefore keeps
the quiet steps and throws away the busy ones**, reports a coverage of 0.1282 and a
fill rate of 0.7800 — numbers that read as *a bit low* — and its hash chain verifies
perfectly.

`drop_record` is also the only overflow rule on this level under which the
reconstruction can fall at all, and the reason is structural rather than lucky: the
ladder is bytes-ascending, so the field a cap reaches for is always the newest one,
and removing the newest field can never undo an older one. `truncate_largest` and
`drop_last` are monotone at every width by construction. **The overflow rule decides
which direction the metric is allowed to lie in.**

### 7. The chain proves the wrong thing

Every entry carries the hash of the one before it, and it works:

| failure mode | caught by the chain | caught by a 4-byte sequence stamp |
|---|---|---|
| an edited entry | **20 of 20** | 20 of 20 |
| an entry deleted from the middle | 19 of 20 | 20 of 20 |
| the **last** entry deleted | **0 of 1** | 1 of 1 |
| a record that was **never written** | **0 of 136** | **136 of 136** |

A hash chain proves nobody edited the log. It proves nothing about whether the log
is complete, because there is no gap in a chain of the things that exist — and it
cannot detect truncation of its own tail, because nothing follows the last entry to
disagree. It verifies over an **empty schema** too. The fix is one integer,
incremented by the emitter for every step it *considered*.

### 8. The L0 door: a retry writes a second record

L0's key stops a retried tool call from charging twice. Nobody puts the same key on
the log. Eighty-eight effectful steps, thirteen of them retried:

| log keyed | effect keyed | effects | records | what an auditor reads |
|---|---|---|---|---|
| no | no | 101 | 101 | the truth: it really did happen twice |
| no | **yes** | 88 | 101 | the log says twice. It happened once. |
| **yes** | no | 101 | 88 | the log says once. It happened twice. |
| **yes** | **yes** | 88 | 88 | clean |

Exactly **one clean cell of four**, and the log is wrong in **both** directions —
inventing 13 effects in one cell and concealing 13 in another. Row three is the one
a careful team produces: they read L0, they key the effect *and* they key the log,
and if those are not the same key the audit trail actively conceals the duplicate.
Concealment grows 13 per extra retry, to 52 at four. And `record_coverage`, the
completeness number, reads **1.0000** in the two cells that write the same decision
down twice and 0.8713 in the two that do not: **the metric rewards duplication.**

Measured with L0's real `MemoryIdempotencyStore`, real `intent_key` and real
`Ledger`, not a re-implementation of them.

### 9. THE CONTROLS

```
use           redact        cap   records  coverage      fill     bytes     recon      rate  questions
event_log     hash          512       156    1.0000    0.8829     45884        84    0.5385        919
event_log     none          512       156    1.0000    0.8829     72852       101    0.6474       1095
event_log     none         4096       156    1.0000    0.8829    133260       156    1.0000       1404
summary_log   hash          512        24    0.1538    1.0000      1632         0    0.0000         24
none          hash          512         0    0.0000    0.0000         0         0    0.0000          0
```

`summary_log` is the control the spec names: a log that records outcomes but not
inputs, so the reconstruction visibly fails at **0 of 156**. Read its fill rate
again. Because every field it declares is always populated, it scores **1.0000** —
**the best number anything on this level reports** — on the log that answers
nothing.

The only configuration that answers *why* for every step keeps every prompt and
every payload in plain text at a 4,096-byte cap, and costs **2.90x** the bytes of
the reference. That is the trade, priced. It is not a recommendation.

### 10. Two settings with no default anywhere

`on_overflow` and `redact` are required, at every level of the stack, for every
implementation including both controls. There is no fallback and no "sensible
default", because every pipeline in the world already decides both of them
silently: a cap that truncates rather than drops, and a redaction that hashes
rather than removes. Those two unwritten choices are worth 81 reconstructions and
0.1406 of the number on the dashboard, in opposite directions.

`fields` is required when `use = event_log`, for the same reason L5 requires an
allow-list: a schema with no declared fields is either everything or nothing, and
which one it is decides whether the level reconstructs 156 decisions or 0.

---

## L7 — Queues & concurrency

L6 reconstructs why *one* agent did what it did. Nothing in it says what happens
when there are six of them pulling from the same queue.

The whole level in one sentence: **every number a queue reports is denominated in
deliveries, and a delivery is not an execution.**

```
$ arc-ops l7

   workers  deliveries  redeliv expiries  deadltr      dup     once  lost upd  makespan
   1               483      243      289       46      218      194         0     18113
   6               483      243      289       46      218      194       377      3048
   12              483      243      289       46      218      194       842      1555
   24              483      243      289       46      218      194      1710       801
   25              481      241      286       45      216      194      1764       766

   the broker's report is IDENTICAL across the first 24 widths.
   the first width where any broker number moves is 25, and it is the same
   width as the first time two workers run one message at once.
```

240 tasks, 8 shared resources, 4 tenants, and a service time with a tail: 77% of
the corpus takes 4 to 18 ticks and the rest takes three to six times that. Every
task is a read-modify-write, which is the smallest shape of work an interleaving
can corrupt. Every run is scored against `serial_truth()` - the corpus applied one
task at a time, with nothing overlapping - and never against a log the run wrote
about itself.

The level is a simulation, and for this one the claim needs checking harder than
usual, because a package about concurrency that used real threads could not be
reproduced twice. `one_lease()` parses all eleven modules with `ast` and reports
**0** imports of `threading`/`asyncio`/`multiprocessing`/`queue`/`time`/`random`/
`socket`, **0** calls to a clock, a real lock, `open()` or `eval()`, **0**
module-level imports of `os`/`io`/`ast`, **0** unsorted set/dict iterations,
exactly **one** call site that takes a message off the queue and exactly **one**
that changes the world. Every interleaving here is a schedule an integer decided.

### 1. THE HEADLINE — the broker's report is invariant to the thing that breaks it

Hold the corpus, the lease and the redelivery limit. Change only how many workers
drain the queue - which is the only thing that decides how much of the work
overlaps, and therefore the only thing that decides how much of it corrupts.

From **1 worker to 24**, the broker's entire report is byte-identical: 483
deliveries, 243 redeliveries, 289 lease expiries, 46 dead letters, 219 false and
24 true redeliveries, 218 duplicate applies, **194 tasks applied exactly once**.
Over that same range the **lost updates go from 0 to 1,710** - about **74.35 per
extra worker** - and the run finishes **22.61x** faster.

There is no queue setting that reports this, because the quantity is not about
messages. A lost update is two *different* messages on one resource, and a broker
that serialised every message perfectly would still have every one of them.

The first width at which any broker number moves is **25**, and that is exactly
the first width at which two workers ever run one message at the same instant. The
only concurrency a queue can see is concurrency *on one message* - the thing
everybody worries about - and on this corpus it does not happen until the pool is
wider than the queue is deep. **The double execution people fear is not the one
they get.** All 218 duplicate applies below width 25 are sequential.

One worker is the only correct width on the sweep, and it takes 18,113 ticks
against 801.

And a caution about the one number that looks like a damage total: the summed
absolute `state_error` is **worst at one worker (5,038)** - the perfectly
serialised run, with zero lost updates - and lowest at nine workers, which has
606 of them. Duplicate applies add and lost updates subtract, so they cancel. A
single "how wrong is the data" figure is not a damage measure when two failures
have opposite signs.

### 2. A dead letter is not a record that the work did not happen

At the reference settings the dead-letter queue holds **46 messages and every one
of them ran**. Not one of the 240 tasks failed to happen. The broker gave up on
those messages because they took too long - which is to say, because the work was
proceeding normally.

The lease-free control is the mirror image. It reports **zero** dead letters,
zero redeliveries and zero duplicates, and it is the only one of the two that
loses work: **17 tasks never happened at all**, exactly the 17 whose execution
died. The dead-letter count is anti-correlated with actual loss on this pair.

And the queue is predictable in a way that makes the point sharper: the 46
dead-lettered ids are **exactly** the 46 tasks whose service time exceeds the
lease. You can compute the dead-letter queue before running anything, and it holds
zero failures.

Two more numbers from the same run: **264** acknowledgements arrived after their
lease had already gone - the worker cannot find that out before it writes - and
the broker's peak in-flight count is **9 against 6 workers**, because a dead
worker's lease outlives the worker.

### 3. What a lease actually is

A lease expiring means the worker did not acknowledge, and there are exactly two
reasons for that: it died, or it is still working. The broker cannot tell them
apart, because the difference is in the future.

**90.12%** of the reference run's redeliveries are *false* - the worker was alive
and about to finish. That share is a property of the **service-time distribution**
and the crash rate does not appear in it anywhere: on an idle, crash-free system
every task slower than the lease is still redelivered, and `redelivery_floor(30)`
returns 46 without running anything.

```
   lease   slow>L  redeliv    false  deadltr      dup     once  lost upd  makespan
   30          46      243      219       46      218      194       377      3048
   60          16       95       76       16       76      224       225      1977
   96           2       21        4        0        4      238       176      1019
   108          0       17        0        0        0      240       170       948
   360          0       17        0        0        0      240       161      1200
```

Every number the broker reports improves monotonically as the lease grows. The
safe value is the **maximum** service time (108), **not a percentile**: set at the
observed p99 of 96 the run still duplicates 4 applies, because two tasks are over
it and two is enough. A maximum is not a statistic you can estimate from a sample.

And a longer lease is not free. Past 108 the makespan turns back **up** - 948 at
108, 1,200 at 360 - because every crashed worker's message waits the whole lease
before anybody notices. The lease is simultaneously the false-redelivery threshold
and the crash-recovery delay, and the two want opposite values.

No lease fixes a lost update. The lowest count anywhere on the sweep is 161, and
the lease-free control has 158.

### 4. THE INVERSION — the lock delivers its guarantee and takes the run with it

One advisory lock per resource, taken before the read and released after the
write. It is correct: **377 lost updates become 0.** Exactly the promise.

```
   lock                lost upd       dup      once     never   deadltr   redeliv  state err  makespan
   none                     377       218       194         0        46       243       1163      3048
   advisory + block           0       321       153         0        58       351       7038      7225
   advisory + skip            0        20       167        60        95       640        943       989
```

The world ends up **6.05x further from the truth**, tasks applied exactly once
fall **194 to 153**, and the run takes **2.37x** longer. The mechanism is one line
of the tick loop: **the visibility timeout starts when the message is received,
not when the work starts.** A worker blocked on a lock is a worker holding a
message whose lease is running underneath it. Contention becomes lease expiry
(+108 redeliveries), lease expiry becomes redelivery, and redelivery past the
limit becomes a dead letter (+12).

`on_conflict: skip` removes the blocking - 23,327 blocked worker-ticks become
zero, and the makespan drops below the unlocked run - by handing the message
straight back. The delivery count still goes up, so a contended message reaches
the limit without a single worker having failed at anything: **60 of 240 tasks
never happen.**

The lock *is* safe at a long enough lease. Without it the first clean lease is 108
- the longest task. With it the first clean lease is **480, 4.44x longer**,
because the lease now has to cover the waiting as well as the work, and the
waiting is a property of the contention rather than of the task. It is not a
number anybody can look up. Even there, correctness costs **2.10x** the best
makespan.

### 5. The redelivery limit is L1's `max_retries` wearing a queue's clothes

```
   max_redel    deadltr    dl ran       dup      once     never   lost upd   makespan
   1                 46        46        42       198         0        213       1300
   5                 46        46       218       194         0        377       3048
   20                46        46       859       194         0        985       9521
   50                46        46      2144       194         0       2211      22443
```

The dead-letter count it is named after is **flat at 46 for every limit from 1 to
50**, and the tasks applied exactly once are flat at **194** from limit 2. Over
the same range the duplicate applies go up **51.05x**, the lost updates 10.4x and
the run takes **17.26x** longer. The knob moves the damage and nothing else - the
same shape L1 found when it swept `max_retries` and the fleet ceiling saturated
at 3.

Turning it off entirely loses 17 tasks and **still writes 59 dead letters, 42 of
which had already run.**

### 6. Fair share is fair in rate, and the work is not divided by tenant

```
   scheduler       p50      p99 makespan  irreversible p99   spread   per-tenant p99
   fifo            455     1199     3048              1169       36   acme 1164 borealis 1199 corvus 1169 delta 1163
   fair            442     1938     2971              1908     1440   acme 1981 borealis 1029 corvus  864 delta  541
```

Round-robin across tenants makes the per-tenant p99 spread **40x worse** - 36
ticks under plain arrival order, 1,440 under fair share. On a finite burst, equal
*rate* means the small tenants finish early and the large one finishes last, so
equal rate maximises the spread in completion time rather than minimising it. The
scheduler named fair loses to FIFO on the fairness metric.

It also makes the p99 of the **irreversible** work **1.63x worse** (1,169 to
1,908), because the urgent work is spread by *kind* - acme 30, borealis 11,
corvus 16, delta 6 - and the fairness is divided by tenant.

### 7. The L0 door, and the assertion the measurement corrected

L0's key names the intent, so it sees a redelivered message coming: **218 of 218
duplicate applies suppressed.** A lost update is two distinct intents, so no key
could relate them. The lock is the mirror image.

```
   L0 key   lock           dup  suppressed  lost upd  state err   correct
   False    False          218           0       377       1163     False
   True     False            0         218       159       1818     False
   False    True           321           0         0       7038     False
   True     True             0         321         0          0      True
```

**Exactly one cell of four reaches the serial answer.** Neither mechanism is a
superset of the other and neither alone is enough.

The first draft of `dedupe.py` asserted that the key leaves the lost updates
exactly where they were. It does not - 377 becomes 159 - and the measurement is
what corrected the sentence. That is not the key finding a collision. It is the
key removing 218 writes, and **exactly one lost update disappears per suppressed
write**: a write that never happens cannot clobber one. Doing less work here makes
the final state *further* from the truth, not nearer, because the cancellation
goes with it: the state error rises **1,163 to 1,818**.

On the lease-free control the same key suppresses **0** writes and changes
nothing. There are no redeliveries there to dedupe. The mechanism is not wrong; it
is answering a question that configuration never asks.

### 8. THE CONTROLS

```
   use                   once       dup  lost upd     never   deadltr  state err   makespan   correct
   none                   223         0       158        17         0       2127        815     False
   lease                  194       218       377         0        46       1163       3048     False
   advisory_lock          153       321         0         0        58       7038       7225     False
```

`none` is the control named in the spec: a lease-free worker pool over the same
queue. It has the best latency on the level, the fewest lost updates of any
configuration and an empty dead-letter queue - and it is the only one that
permanently loses work. **Not one of the three reaches the serial answer.**

### 9. Two settings with no default anywhere

`lease_seconds` and `max_redeliveries` are required, at every level of the stack,
for every implementation including both controls. `on_conflict` is required when
`use = advisory_lock`, for the same reason L5 requires an allow-list: `block`
keeps every task and pays 108 redeliveries, `skip` keeps every worker busy and
loses 60 of 240 tasks, and there is no default that is not a decision.

---

## L8 — Incident response

L7 showed that a queue's counters are denominated in deliveries while the damage
is denominated in interleavings, so the dashboard is invariant across the only
setting that decides it. Nothing in L7 stops the run.

The whole level in one sentence: **every number an incident process reports is
computed over the incidents it detected, and the setting that improves those
numbers is the setting that shrinks the set.**

```
$ arc-ops l8

   K   pages  false    prec tickets     mttd     mttr     slo   recorded | missed       HARM
   1     216    120  0.4444      96     1.61   470.68  0.0208     317828 |      0     317828
   3     104      8  0.9231      96     8.90    89.96  0.1875     168541 |      0     168541
   5      94      0  1.0000      94    19.15    60.89  0.3298     132811 |      2     136570   <- best
   8      90      0  1.0000      90    46.16    52.82  0.4889     152520 |      6     163041
  12      62      0  1.0000      62    82.11    23.44  0.9355     117100 |     34     225002

   everything left of the bar is a number an incident process publishes about
   itself. Everything right of it is about the incidents it never opened a
   ticket for.
```

96 incidents on one shared timeline of 2,540 ticks, four tenants, eight kinds of
work, up to 11 agents live at once and **one on-call**. Each incident runs for
240 ticks and, at `onset`, starts being wrong: `rate` harmful effects per tick at
`severity` each until something ends it. Every run is scored against
`no_response_truth()` — nothing stops anything, **341,599** — so a mechanism's
benefit is a fraction of a measured number rather than of an estimate.

The alert is given every advantage the model can give it. `loudness` is drawn to
be **positively correlated with the harm rate on purpose** (r = +0.5161 against
the rate, +0.3506 against the harm), because an agent doing more wrong things
really does raise more signal. What it carries no information about is
`severity` (r = −0.0506) and `onset` — and the harm is
`(stop − onset) × rate × severity`.

The level is a simulation, and on a level about *how long something took* that
needs checking harder than usual: a package that called `time.time()` would
report a different MTTR on every machine. `one_switch()` parses all twelve
modules with `ast` and reports **0** imports of `time`/`datetime`/`threading`/
`asyncio`/`random`/`socket`/`logging`, **0** calls to a clock, `open()`, `eval()`
or a subprocess, **0** module-level imports of `os`/`io`/`ast`, **0** unsorted
set/dict iterations, exactly **one** call site that can stop an agent
(`Switch.halt`, in `settle()`) and exactly **one** that records harm
(`Ledger.charge`, in the same function). Every tick on L8 is an integer this
package chose.

### 1. THE HEADLINE — the setting that improves the metrics is the setting that shrinks the set

The confirmation window — *page only when the condition has held for K
consecutive ticks* — is the standard fix for a flapping alert, it is filed under
alerting, and it is never reviewed by the people who own the response.

Harm is lowest at **K = 5**, and 5 is the length of a blip in the monitored
signal. The right value is a property of your noise, not of your response.

From **K = 5 to K = 12** the fleet's harm goes **136,570 → 225,002 (1.65x)**.
Over that same range:

| column the process publishes | K = 5 | K = 12 | reads as |
|---|---|---|---|
| pages | 94 | 62 | better |
| false pages | 0 | 0 | already perfect |
| precision | 1.0000 | 1.0000 | already perfect |
| incidents recorded | 94 | 62 | better |
| MTTD | 19.15 | 82.11 | **worse** |
| **MTTR** | **60.89** | **23.44** | **2.60x better** |
| mean queue wait | 37.13 | 4.18 | better |
| resolved inside the SLO | 32.98% | 93.55% | better |
| harm the postmortems add up | 132,811 | 117,100 | better |

**Six improve, two are already perfect, one gets worse** — and the one that gets
worse is MTTD, a *detection* number, on a sweep whose entire effect is that
detection stopped happening. **Every response-time column on the board improves.**

The number that does not appear anywhere in that table: the incidents that never
paged go **2 → 34**, carrying **107,902**. There is no alert, so there is no
incident, so there is no ticket, so there is no postmortem, so the harm is in
nobody's mean. The harm a postmortem adds up moves in the **opposite direction**
to the harm.

And harm is **U-shaped** in the setting while MTTR is monotone in it. That is
exactly why the metric is persuasive: on the left half of the sweep (K = 1 costs
317,828, almost the do-nothing ceiling, because 120 false pages bury the only
on-call there is) the two agree, and everything a team learns about this setting
is learned there.

### 2. The other knob does the same thing on its own axis

| alert threshold | false pages | tickets | missed | MTTR | harm |
|---|---|---|---|---|---|
| 14 | 390 | 96 | 0 | 1227.01 | 338,277 |
| 24 (shipped) | 8 | 96 | 0 | 89.96 | 168,541 |
| **34** | 0 | 83 | 13 | 32.43 | **112,223** |
| 46 | 0 | 43 | 53 | **16.16** | 224,533 |

From its best value to its quietest the harm **doubles (2.00x)** and the MTTR is
**2.01x better**. Same trade, different knob.

### 3. Why the MTTR moves, and why it is not the assumption

Two legs, and the confirmation window moves both:

| K | false pages | on-call ticks lost | queue wait | decide lag | MTTR |
|---|---|---|---|---|---|
| 1 | 120 | 720 | 446.41 | 23.27 | 470.68 |
| 3 | 8 | 48 | 65.69 | 23.27 | 89.96 |
| 5 | 0 | 0 | 37.13 | 22.77 | 60.89 |
| 12 | 0 | 0 | 4.18 | 18.26 | 23.44 |

The queue wait collapses because the false pages stop. The decide lag falls for
a different and worse reason: it is modelled as a function of how far above the
noise the failure reads, so **the slow incidents stopped being incidents**.

That second mechanism is a stated assumption, so it is swept. `per_ambiguity = 0`
removes it entirely — every responder decides in four ticks no matter how murky
the signal — and the inversion is still there, because the on-call is a queue
with one worker. It inverts on **four of the five slopes**, including the one
where the assumption is switched off.

### 4. The leg the phrase names is 0.96% of the number

"Time-to-stop measured from the moment the decision is made" is the phrase this
level's spec uses, and it is the phrase everybody uses.

| leg | mean ticks | share | is there a knob? |
|---|---|---|---|
| onset → page | 8.90 | 8.56% | no |
| **page → acknowledged** | **65.69** | **63.21%** | no |
| acknowledged → decided | 23.27 | 22.39% | no |
| decided → signal (the poll interval) | 5.06 | 4.87% | **yes** |
| signal → stopped (the kill switch itself) | 1.00 | **0.96%** | **yes** |

The two legs anybody has a knob on are **5.83%** between them, and the biggest
single leg is *a responder who was already looking at something else*.

### 5. The control: a stop delivered by config reload

Pushed (`poll_seconds: 0`) it is **byte-identical** to the kill switch:
168,541 = 168,541. It is a kill switch with a poll interval bolted on, and the
interval is a real cost with a small share:

| poll | mean wait | MTTR | harm | over pushed |
|---|---|---|---|---|
| 0 | 0.00 | 89.96 | 168,541 | 0 |
| 8 (shipped) | 5.06 | 95.02 | 177,049 | +8,508 (4.81%) |
| 128 | 62.56 | 152.52 | 263,979 | +95,438 (36.15%) |

### 6. The four mechanisms, and a metric that ranks two of them backwards

| use | halts | harm | share of ceiling | MTTR | orphans | duplicates |
|---|---|---|---|---|---|---|
| kill_switch | 96 | 168,541 | 49.34% | 89.96 | 465 | 240 |
| drain | 96 | **167,257** | 48.96% | **99.65** | 0 | 0 |
| config_reload | 96 | 177,049 | 51.83% | 95.02 | 465 | 240 |
| none (control) | 0 | 341,599 | 100.00% | — | 0 | 0 |

The drain reports a **1.11x worse MTTR for 0.99x the harm**. The response-time
metric ranks the two stop mechanisms in the opposite order to the damage.

### 7. The rollback, and L6's door

Stopping the agent ends the harm; it does not undo it. The store checkpoints
every 12 ticks and the responder rolls back to the last checkpoint at or before
the **page**, because the page is the earliest moment anybody knew.

| rollback | harm | repaired | collateral | residual | records lost | explained |
|---|---|---|---|---|---|---|
| none | 168,541 | 0 | 0 | 168,541 | 0 | 96 |
| state | 168,541 | 92,828 | 3,389 | **79,102** | 0 | **96** |
| state_and_log | 168,541 | 92,828 | 3,389 | **79,102** | **9,101** | **53** |

**The two stores repair exactly the same damage.** Reverting a log puts nothing
back. The only column that moves is how many incidents anybody can still
describe, and scoring the survivors with **L6's own `answered()`** over **L6's
own ten questions**: **864 → 477**, so **387 review questions** are lost to a
restore that had already been paid for in damage terms. (The tenth question,
*what did it NOT see*, is answerable by no schema at any width — that is L6's
result, carried forward rather than restated.)

Then the two-by-two nobody draws, over the 96 detected incidents:

| | still explicable | dark |
|---|---|---|
| **fully restored** (checkpoint reached past the onset) | **0** | **43** |
| partially restored | 53 | 0 |

The cell "fully restored and still explicable" is **empty**, and it is empty by
arithmetic on two intervals rather than by bad luck: the records that describe an
incident are written between the onset and the stop, and a restore that reaches
back past the onset reverts all of them. Of the 43, **18 were irreversible work
that the rollback repaired zero of** — it deleted the record and undid nothing.

And it is the fast ones. Split the detected incidents by whether the last
checkpoint fell before the onset:

* **caught fast**: 43 incidents, mean **2.95** ticks to detect, **0** explicable
  afterwards, 3,389 units of good work thrown away.
* **caught slow**: 53 incidents, mean **13.72** ticks to detect, **53** explicable
  afterwards, 0 good work thrown away.

*The faster you caught it, the less you can say about it.*

### 8. The restart, and L0's and L7's doors

A kill switch leaves **465** unacknowledged effects across the fleet — L7's dead
letter, arriving one level later. Whether the harm comes back with the agent is
L0's question.

| use | on restart | harm | before stop | tail | after | duplicates | lost |
|---|---|---|---|---|---|---|---|
| kill_switch | none | **166,070** | 166,070 | 0 | 0 | 0 | **225** |
| kill_switch | replay | 168,541 | 166,070 | 0 | 2,471 | **240** | 0 |
| kill_switch | replay_keyed | **167,257** | 166,070 | 0 | 1,187 | 0 | 0 |
| drain | any | **167,257** | 166,070 | 1,187 | 0 | 0 | 0 |

**A kill switch with a keyed replay costs exactly what a drain costs.** Both end
up applying the pending effects and neither applies anything twice; the drain
pays at the time and under the incident's own number, the kill pays afterwards
under nobody's. Unkeyed it costs **1,284 more**, in 240 duplicate effects nobody
attributes to the incident.

The cheapest row on the table is leaving the agent down — and it is the only one
that permanently loses work, 225 effects. That is L7's `none` control arriving one
level later with the same trap.

The key is **measured, not asserted**: L0's real `MemoryIdempotencyStore` claims a
key for every effect at the moment it writes, the replay walks every
unacknowledged effect through it afterwards, and the suppressions come out at
**240 = exactly the effects that had landed**, from two pieces of code that never
compare notes.

### 9. And the generator underneath it

One `Lcg`, stepped 20,000 times, read two ways off the same values:

| reading | ones | chi-square | parity flips |
|---|---|---|---|
| low bit (`% 2`) | 10,000 | **0.00** | **100.00%** |
| high bit (shipped) | 10,071 | 1.01 | 49.44% |

The multiplier and the increment are both odd, so the state changes parity on
every step: `% 2` reads 0, 1, 0, 1 forever. It has the **better histogram** and it
is completely predictable. `restart` asks exactly that question — *had this
in-flight effect already landed?* — of all 465 orphans, and reads the top of the
word instead. Over a wider bound the same story: of four columns the one with the
**lowest chi-square (3.54, comfortably passing at 16.919) flips parity on
80.03%** of consecutive draws.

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
    l3_approval_gates/
      effects.py                     irreversible effects, the world, one shift
      gate.py                        ONE door; prompt_only (control) | flag | id | content
      programs.py                    34 agent programs, the ladder, the independent ledger
      binding.py                     both directions, the digest ablation, the L0 door
      ttl.py                         expiry as a proxy, and the re-check that is not one
      fatigue.py                     approvals per hour, rubber stamps, the U-curve
      demo.py                        every measurement, printed
    l4_determinism/
      entropy.py                     ten named sources, three layers, one_clock()
      model.py                       an opinion, a twitch, and a tie you do not own
      transport.py                   a retry and a replay are the same bytes
      harness.py                     an eight-step loop; the cascade that was not there
      cassette.py                    four key recipes, two miss policies
      replay.py                      record, seal, replay; seed_only (control)
      layers.py                      freeze one layer and subtract; the sorted() inversion
      demo.py                        every measurement, printed
    l5_sandboxing/
      graph.py                       23 resources, 22 edges, closure(), the one door
      tasks.py                       24 hand-written jobs; the draw and its three controls
      policy.py                      subprocess_jail | container | none, and one_boundary()
      escape.py                      what a denial becomes; the width sweep
      credential.py                  the two-by-two, and six egress channels
      blast.py                       five self-reported numbers against the sixth
      kill.py                        the kill, the partial state, and the L0 door
      demo.py                        every measurement, printed
    l6_audit_trails/
      decide.py                      six scoring terms, the argmax, is_fragile()
      runs.py                        24 hand-written runs, 156 decisions, the margins
      fields.py                      15 fields, the ladder, the ten review questions
      journal.py                     append-only, hash-chained, and what it misses
      recorder.py                    event_log | summary_log | none, and one_record()
      replay.py                      the reconstructor, and it can see nothing else
      retention.py                   the L0 door: a retry writes a second record
      complete.py                    every width, every rule, every cap; the controls
      demo.py                        every measurement, printed
    l7_queues/
      draw.py                        the high-bit generator and its three controls
      work.py                        240 tasks, a service-time tail, the serial truth
      broker.py                      the queue, the lease, redelivery, dead letters
      locks.py                       one advisory lock per resource, and one_lease()
      interleave.py                  the world, the version check, the lost update
      execute.py                     the tick loop; three phases, one fixed order
      latency.py                     percentiles, per tenant, and what fair costs
      dedupe.py                      the L0 door, and the two-by-two it lands in
      complete.py                    every sweep; the controls
      demo.py                        every measurement, printed
    l8_incident_response/
      draw.py                        the high-bit generator, and the n=2 coin
      fleet.py                       96 incidents, one timeline, the do-nothing ceiling
      detect.py                      the monitor, the confirmation window, the silence
      respond.py                     one on-call, a queue in front of them
      stop.py                        four mechanisms; Switch.halt and Ledger.charge
      rollback.py                    checkpoints; what a restore repairs and erases
      evidence.py                    L6's real questions and L6's real scorer
      restart.py                     L0's real store in front of L7's redelivery
      switch.py                      one_switch(): there is no clock in this package
      complete.py                    every sweep; the controls
      demo.py                        every measurement, printed
tools/make_placeholders.py           refuses to overwrite a level that is built
tests/                               1,465 tests, no network, no model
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

The L3 corpus is 34 hand-written call sequences and a generated 240-action shift,
not a model in a loop: no LLM is simulated, because the claim under test is about
the harness. The reviewer is three stated numbers (attention per hour, seconds of
interruption per prompt, a miss rate) rather than a cognitive model, and two of
the three are swept so no finding rests on one value. `harmful` is an answer key
attached to the shift, so the harm counts are exact for this fixture and are not a
base rate for your system. What *is* real and portable: there is one call site
that reaches the world and it can be checked by parsing the file, an id-bound
approval token is silent about what was approved, a digest must cover the target
and the money and the verb and not only the bytes, a retry and a replay are
indistinguishable on the wire so the caller has to declare which it is, an
approval object that is not frozen has a window inside the door, an elapsed-time
expiry is a poor proxy for a per-object fact, and **widening an approval policy
improves every metric a gate can report about itself while making the harm
worse**.

The L5 graph is 23 named resources and 22 hand-written edges, not a capability
analysis of your infrastructure: no filesystem is touched, no host is resolved, no
process is spawned, and `one_boundary()` parses the package to prove it. The
irreversibility weights are a 0-3 scale chosen by hand, so a harm total is exact
for this fixture and is not a currency. The twenty-four jobs are call sequences
with a declared plan, a declared needs set and two declared mistakes; the agent's
wrongness is a per-task percentage, not a model. What *is* real and portable: the
bound on a sandbox is the transitive closure of its allow-list and not the
allow-list, the resources a real job cannot run without are disproportionately the
dangerous ones, a process that was already running is a privilege boundary your
jail does not cross, an allow-list of destinations cannot bound the content of a
permitted request, a kill on violation is a retry source and therefore an L0
problem, closing one route can push an effect down a worse one, and **every number
a sandbox can report about itself improves monotonically as it narrows while the
harm does not.**

The L6 corpus is 24 hand-written runs and 156 decisions, and the decision is six
integer terms and an argmax — not a model, and nowhere near as hard a decision as
a real one. The byte costs of the fifteen fields are declared constants, so a
record size is exact for this fixture and is not a serialiser measurement; the
irreversible actions are labelled by hand; and nothing here reads a clock or a
file, which `one_record()` proves by parsing the package. Deliberately, the
reconstruction is scored by code whose entire import list is the field table and
the scoring function, so it cannot see the corpus. What *is* real and portable: a
reconstruction needs the candidate set and almost nobody logs it, the fields you
must redact are the fields that carry the reasons, hashing and dropping a field
destroy the same information and report opposite completeness, a per-record size
cap is a filter that selects against exactly the steps that matter, a hash chain
proves nobody edited the log and nothing at all about whether it is complete, a
retried call writes a second record that L0's key does not cover, the coverage
metric is maximised by writing the same decision down twice, and **every number a
log reports about itself is a completeness number while the thing anybody wants
from it is reconstructability, and the two are optimised by opposite settings.**

The L7 corpus is 240 generated tasks over 8 named resources, and the "work" is a
read-modify-write of an integer: not a database, not a real broker, and not a
model. The service times, the crash rolls and the resource skew are drawn from one
seed, so the corpus is a fact rather than a fixture but it is still one corpus.
There is no thread anywhere in the package and `one_lease()` proves it by parsing
all eleven modules; every interleaving is a schedule an integer decided, which is
what makes the numbers reproducible and is also the reason they are a
demonstration rather than a benchmark of any real queue. What *is* real and
portable: a lease expiring cannot distinguish a dead worker from a slow one, the
share of redeliveries that are false is a property of the service-time tail and
not of the crash rate, the safe visibility timeout is the maximum service time and
not a percentile, a dead-letter queue is a record of the broker's beliefs and can
contain only work that succeeded, the redelivery limit does not bound the
dead-letter count, mutual exclusion on the message is not mutual exclusion on the
resource, a worker blocked on a lock is burning a lease it is not using, an
idempotency key and a lock are each blind to exactly the failure the other one
removes, fairness in rate is not fairness in completion time, and **every counter a
queue keeps is denominated in deliveries while the damage is denominated in
interleavings, so the report is invariant across two dozen widths of the only
setting that decides it.**

The L8 corpus is 96 generated incidents on one integer timeline, and an
"incident" is a rate multiplied by a severity: not an agent, not a model, and not
a real pager. The link between how loud a failure reads and how long a responder
hesitates is a *stated assumption* rather than a measurement, which is why
`sweep_ambiguity()` turns it off entirely and the inversion survives. The
false-page cost, the checkpoint interval and the drain rate are declared
constants. There is no clock anywhere in the package and `one_switch()` proves it
by parsing all twelve modules. What *is* real and portable: an incident nobody
detects generates no ticket and therefore no row in any mean, a confirmation
window removes the loud false pages and the quiet true ones at the same time, a
false page is not a nuisance but an occupied responder, the leg of time-to-stop
that has a knob on it is a rounding error next to the leg that does not, a
response-time metric can rank two stop mechanisms in the opposite order to the
damage they do, a rollback reaches back to a checkpoint and not to an onset, a
log stored in the thing it is a log of goes back with it, the incidents a restore
repairs most completely are the ones it explains least, an unacknowledged effect
at the moment of a kill is L7's dead letter and L0's replayed intent, and **every
number an incident process reports is conditioned on the incidents it detected,
so the setting that improves all of them is the setting that shrinks the set.**

MIT © Devanshu Biswas.
