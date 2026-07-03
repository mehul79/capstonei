# RLM Pruning Roadmap

> Synthesized from `rlm/docs/pruning-discussion.md` (the analysis) and
> `rlm/docs/pruning-experiment-plan.md` (the execution plan), both on branch
> `claude/rlm-v3-pruning-discussion-ls74hv` of the `mehulgupta-bot/rlm` fork
> (imported locally at `capstonei/rlm`). This doc answers: what pruning are we
> actually doing, in what order, and what experiments prove each one works.

---

## 1. The core idea in one paragraph

RLM (Recursive Language Model) already prunes a lot by construction: the long
context never enters the root model's chat history (it lives in a REPL variable),
REPL stdout is truncated per block, and child-RLM sub-trajectories are discarded
down to their final answer string. What's *not* pruned yet is: (a) the root
model's own turn-by-turn history, which grows forever and eventually needs lossy
summarization; (b) repeated/duplicate sub-calls the model re-issues after errors
or forgetfulness; (c) provider-side prompt caching, which is simply unused today.
The roadmap below closes those three gaps, in order of safety and expected payoff,
each gated by a measurable experiment before the next phase starts.

**Guiding principle:** median RLM cost is already good — the *mean* is ruined by a
tail of loopy, retry-heavy trajectories (paper finding #5). Every phase is judged
on **P90 cost and accuracy, not averages.**

---

## 2. What's already pruned (don't rebuild this)

| # | Mechanism | Where | Effect |
|---|---|---|---|
| 1 | Context lives in REPL, not chat history | `local_repl.py:add_context` | Root model only sees type + char count, never raw text |
| 2 | Per-block stdout truncation | `parsing.py:format_iteration`, 20K char cap | Bounds any single turn's footprint |
| 3 | Subtree discard | `rlm.py:_subcall` — returns only `completion.response` | Child RLM's entire trajectory vanishes except the final string |
| 4 | Opt-in compaction | `rlm.py:_compact_history`, fires at 85% of context window | Full-history LLM summary (lossy, last-resort) |

The roadmap only targets the **residuals**: stale root-history observations,
redundant sub-calls, and unused prompt caching.

---

## 3. Pruning techniques, ranked by the discussion doc

| Rank | Layer | Technique | Expected win | Risk |
|---|---|---|---|---|
| 1 | Sub-calls | Exact-match memoization of `llm_query`/batched calls | Large cost/latency cut on retry-heavy runs; makes error recovery ~free | Very low |
| 2 | Root history | **Watermark observation pruning** — stub out old REPL *outputs* only, keep code/prose/stderr verbatim | Directly fights context rot; delays/avoids compaction | Low–medium (cache tension) |
| 3 | Sub-calls | Provider prompt caching (`cache_control` breakpoints + chunk-first prompt ordering) | 50–90% input-token discount on repeated-chunk queries | Low |
| 4 | Compaction | Staged pruning before summarization (prune first, summarize only if still over budget) | Strictly better than current one-shot summary compaction | Low |
| 5 | Context | Harness-level `llm_filter` pre-filter primitive | Task-dependent; helps sparse tasks | Medium (recall loss) |
| 6 | Recursion tree | Early-kill low-value children / per-child budget shaping | Tail-cost control | High (hard to judge mid-flight) |

**Explicit non-goals** (things we are *not* building, and why):
- Semantic/embedding-similarity sub-call caching — near-duplicate prompts can have
  different correct answers; silent wrong-answer reuse is undebuggable.
- Pruning the model's own code/prose from history — it's the plan-of-record the
  model needs to see to recover from bad decompositions.
- Pruning stderr — repeating failed approaches is a real failure mode; errors are
  cheap insurance against it.
- Per-turn sliding-window pruning — cache-hostile (invalidates the prefix cache
  every single turn); watermark batching instead.
- Default-on context pre-filtering — reintroduces retrieval lossiness, exactly what
  RLMs are designed to avoid on dense tasks.

---

## 4. The tension that shapes everything: pruning vs. prompt caching

Provider prompt caches (OpenAI implicit, Anthropic explicit) invalidate at the
first changed byte in the prefix. If you prune/rewrite old history *every turn*,
you get **zero cache reuse from that point on, every turn** — trading a
50–90%-cheaper cached-input discount for a smaller token count, which can make
cost *worse*, not better.

Resolution: **batch pruning at watermarks**, not per-turn. Prune a large block
only when history crosses a threshold (e.g. every +25% of the context window),
so you pay one cache miss per pruning *event* instead of one per turn — same
amortization logic as compaction, but cheaper and less lossy. This is why Phase 3
(provider caching) has to land *before* Phase 4 (watermark pruning) — otherwise
Phase 4's cost numbers are meaningless.

---

## 5. Phase map

| Phase | Name | Type | Depends on | Est. effort |
|---|---|---|---|---|
| 0 | Instrumentation + benchmark harness | infra prerequisite | — | 3–5 days |
| 1 | Failed-block state salvage | bug fix | 0 | 1 day |
| 2 | Exact-match sub-call memoization | feature + A/B | 0, 1 | 2–3 days |
| 3 | Provider prompt caching | feature + measurement | 0 | 2 days |
| 4 | Watermark observation pruning | **the research experiment** | 0–3 | 1–2 weeks |
| 5 | Telemetry-gated follow-ups | conditional extras | 4 | as justified |

**Order matters and is not arbitrary:** Phase 4 without Phase 0's telemetry
produces unfalsifiable results (no way to know if a number moved because of
pruning or noise). Phase 4 without Phases 2–3 confounds pruning's effect with
retry waste and cache misses that have nothing to do with pruning.

---

## 6. Phase-by-phase detail

### Phase 0 — Instrumentation + benchmark harness

**Goal:** for any run, be able to answer: how many sub-calls were duplicates, how
fast root history grew, what fraction of input tokens were cache reads, what the
cost distribution (median/P90/mean) looks like.

**0.1 Telemetry to add:**
- Duplicate-sub-call counter in `LMHandler` (per-completion scoped, since a
  handler is created fresh per `completion()` call) — measures the *ceiling* of
  what Phase 2 memoization can save, before building it.
- Cache-read accounting: extend `ModelUsageSummary` with `cached_input_tokens`,
  populated from OpenAI's `prompt_tokens_details.cached_tokens` and Anthropic's
  `cache_read_input_tokens`/`cache_creation_input_tokens`.
- Root-history growth curve: log `count_tokens(message_history)` per iteration.
- Re-query rate signature (for Phase 4 later): hash of the context slice in each
  sub-call prompt, so post-hoc analysis can detect "the model re-asked about a
  chunk it already queried" — the symptom of lost situational awareness.

**0.2 New benchmark suite** (`experiments/` directory), synthetic + seedable:

| Task | Shape | What it measures | Sizes |
|---|---|---|---|
| `needle` | constant | regression guard — pruning must not hurt easy retrieval | 200K / 1M chars |
| `aggregate` | linear (OOLONG-style: per-item label → aggregate count) | main quality battleground for history pruning | 200K / 1M / 3M chars |
| `pairs` | quadratic (find matching pairs across whole input) | worst-case context-rot pressure | 200K / 500K chars |
| `retry-stress` | linear + injected flakiness | Phase 1/2 value: sub-LM wrapper randomly errors on x% of calls mid-batch | 500K chars |

Ground truth computed programmatically; verifier is exact/normalized match (no
LLM judge needed).

**0.3 Runner + analysis:** `experiments/run.py` (arm × task × N seeds → JSONL of
accuracy/tokens/cost/turns/sub-calls/duplicates/wall-clock) and
`experiments/analyze.py` (median/P90/mean tables + bootstrap CIs on accuracy
deltas). Defaults: N=20 seeds, one frontier root model + one cheap sub-model,
`max_iterations=30`, budget caps set before launching anything.

**0.4 Baseline runs:** current `main`, both `compaction=False` and
`compaction=True`, across the full suite. These numbers are frozen forever as
the control arm every later phase compares against.

**Exit criteria:** baseline table exists; duplicate-sub-call ceiling and
cache-read share are known per task — these two numbers size Phases 2 and 3
before writing either.

---

### Phase 1 — Failed-block state salvage (bug fix)

**The bug:** `rlm/environments/local_repl.py:execute_code` merges globals+locals
into `combined`, execs the model's code against it, and only copies `combined`
back into `self.locals` **on success**. If the code raises partway through (e.g.
a 1,000-iteration sub-call loop dies at item 950), every variable assigned before
the exception — including paid-for `llm_query` results — is silently discarded.
The model has no choice but to re-run the whole loop and re-pay for ~949 calls it
already made.

**The fix:** in the `except` branch, run the *same* locals-salvage loop over
`combined` (it's mutated in place by `exec`, so pre-exception state is still
sitting there), call `_restore_scaffold()`, and append a note to stderr:
`"(variables assigned before the error were preserved)"` so the model knows it
can resume instead of restart.

**Scope:** `LocalREPL` first; audit `ipython_repl`/`docker_repl` for the same
pattern separately (verify with a test, don't assume they share the bug).

**Test:** unit test — a block assigns `a=1`, calls a mock `llm_query`, then
raises → assert `a` and the mock result survive, stderr still reports the
exception, and the REPL scaffold (`context`, `llm_query`, `answer`, etc.) is
intact for the next call.

**Measurement:** `retry-stress` task, arms {main, +salvage}. Expect fewer total
sub-calls and lower P90 cost at equal accuracy.

**Gate:** ship if no regression on `needle`/`aggregate` and P90 improves on
`retry-stress`. Called "uncontroversial" in the plan — it's just recovering work
already paid for.

---

### Phase 2 — Exact-match sub-call memoization

**Hypothesis:** a per-completion, byte-exact cache over sub-call prompts cuts
tail (P90) cost substantially with zero accuracy change, because tail
trajectories are the retry-heavy ones.

**Design:**
- **Location:** `LMHandler`, shared across `llm_query`, `llm_query_batched`, and
  depth-1 fallbacks. Thread-safe (lock only around dict get/put, not the LLM
  call itself).
- **Key:** `(resolved_model_name, sha256(prompt))`. No semantic similarity — only
  byte-identical prompts hit.
- **Scope:** per-completion (`LMHandler` is already created fresh per
  `completion()` call) — no cross-run persistence in this phase.
- **API:** `RLM(subcall_cache: bool = False)` — off by default until the
  experiment proves it. `llm_query(prompt, model=None, fresh=False)` —
  `fresh=True` bypasses read *and* overwrites, for cases like temperature>0
  "independent second opinion" re-dispatch, where a fresh sample is wanted.
- Cache hits still get logged into `_pending_llm_calls` telemetry (marked
  `cached=True`, cost 0) so cost accounting stays honest.
- Batched calls get intra-batch dedup too: identical prompts within one
  `llm_query_batched` call dispatch once, result fanned out.

**Tests:** mock-LM call-count assertions for hit/miss/`fresh`/intra-batch
dedup/no cross-`completion()` leakage; concurrency test for duplicated prompts
under thread pressure.

**Experiment:** arms {salvage-only, +memoization} on `retry-stress`,
`aggregate` (1M), `pairs`. Report sub-call count, hit rate, accuracy,
median/P90 cost.

**Gates:**
- Ship **default-off** if accuracy is unchanged and P90 improves on
  `retry-stress`.
- Flip **default-on** only if `aggregate`/`pairs` (normal, non-retry
  trajectories) also show hit rates > ~5% in the Phase 0 duplicate census —
  otherwise it stays opt-in.

---

### Phase 3 — Provider prompt caching

**Hypothesis:** the append-only root loop, plus children re-paying the same
system prompt every time, leaves a 50–90% input-token discount on the table.
Independent of pruning; also a prerequisite for honestly costing Phase 4.

- **3a. Anthropic explicit caching:** `cache_control: {"type": "ephemeral"}`
  breakpoint on the system block, and a second breakpoint on the penultimate
  user message each turn (since history only grows).
- **3b. Sub-call prompt layout fix:** flip worked examples in `prompts.py` from
  question-first (`"Answer {query}. Docs: {chunk}"` — cache-hostile, backwards)
  to **chunk-first, question-last**. Also add guidance: when re-querying the
  same chunk, keep the chunk bytes identical and vary only the trailing
  question.
- **3c. Child-RLM prefix sharing:** `rlm_query` children all render the same
  system prompt; with 3a in place they should hit the cache automatically —
  verify via cache-read telemetry on a `rlm_query_batched` fan-out.

**Experiment:** arms {Phase-2 best, +3a, +3a+3b} on `aggregate` (1M) plus a
probe→extract→verify scripted scenario that re-queries the same chunks.
Primary metric: net cost; secondary: cache-read share.

**Gate:** ship if net cost drops and accuracy is flat (3a is essentially free
even at small wins; 3b needs an accuracy regression check since prompt-order
changes have moved benchmark numbers before).

---

### Phase 4 — Watermark observation pruning (the actual research experiment)

**Hypothesis:** stubbing out *old REPL outputs* from root history — while
keeping the model's own code/prose and all stderr verbatim — improves quality
on long trajectories (less context rot) and reduces/delays lossy compaction, at
acceptable cache cost. This works because in an RLM the pruned material is
still recoverable from REPL variables — history is just a *view* over durable
state, not the state itself.

**Mechanism:**
- Config: `pruning: Literal["off", "watermark"] = "off"`,
  `prune_watermark_pct: float = 0.5`, `prune_keep_last_k: int = 3`.
- When history hits `prune_watermark_pct * context_limit`, replace REPL-output
  messages older than the last `prune_keep_last_k` turns with a stub:
  `"REPL output: [pruned — N chars. Data remains in REPL variables; re-print or
  llm_query them if needed.]"` — keeping all assistant (code+prose) messages and
  all stderr verbatim.
- Prune in **one batch per watermark crossing**, never per-turn (matches the
  cache-tension resolution in §4 above).
- Before pruning, append the full un-pruned segment into the REPL's `history`
  variable so nothing is truly unrecoverable.
- Escalation ladder: if history is *still* over the compaction threshold after
  pruning (the model's own prose got huge), fall through to the existing
  `_compact_history` summary — expected to become rare.
- Needs a small prerequisite refactor: `format_iteration` currently merges
  stdout+stderr into one opaque message; needs per-message tagging so the
  pruner can tell observation payload apart from stderr.
- System prompt gets one added paragraph: tells the model the harness prunes
  old outputs, that data still lives in variables, and to keep durable notes
  in a dict rather than relying on old stdout.

**Experiment arms** (all on top of whatever won Phases 1–3):

| Arm | History policy |
|---|---|
| A (control) | append-only, no compaction |
| B (current mitigation) | append-only, compaction on |
| C | watermark pruning, compaction as fallback |
| D | C + Anthropic cache breakpoints re-anchored at each prune event |

**Tasks:** `aggregate` at 1M and 3M chars (need long trajectories — verify in
Phase 0 that these actually run >10 turns), `pairs` at 500K, `needle` at 1M
(regression guard).

**Metrics, in priority order:** (1) accuracy with bootstrap CI vs. A and B,
(2) P90 and median cost net of cache discounts, (3) turns-to-answer and
max-iteration hit rate, (4) re-query rate (did pruning make the model lose its
place and re-ask about processed chunks?), (5) compaction events per run
(C/D should push this toward 0).

**Gates:**
- **Win:** C or D matches or beats A/B on accuracy *and* wins on P90 cost or
  max-iteration rate → watermark pruning becomes the default long-run policy;
  summary compaction demoted to fallback-only.
- **Partial win:** accuracy flat, cost flat, but compaction events → 0 → ship
  as the new (strictly less lossy) `compaction=True` implementation.
- **Kill:** accuracy drops beyond CI on `aggregate`, or re-query rate jumps
  >~2× → document as a negative result and stop; the architecture's existing
  pruning was already sufficient.

Ablations if promising: `prune_keep_last_k ∈ {1, 3, 6}`; watermark threshold
∈ {0.35, 0.5, 0.65}; stub-with-first-200-chars vs. pure stub.

---

### Phase 5 — Telemetry-gated follow-ups (only after Phase 4 concludes)

1. **Buffer-pruning guidance** (prompt-only): add a worked-example line that
   filters out "no relevant information" per-chunk answers before the final
   aggregation `llm_query` — free accuracy + free cost, no harness change.
2. **`findings` dict convention:** inject an empty `findings = {}` at REPL init
   and mention it in the system prompt (paper's §5.3 memoized-dict pattern).
   Measured against re-query rate.
3. **Per-child budget shaping** in `rlm_query_batched`
   (`remaining_budget / len(prompts)` with a floor) — only if Phase 0–4
   telemetry actually shows sibling starvation happening.
4. **`llm_filter` opt-in primitive** (cheap-model pre-filter) — only if a real
   user-facing need shows up; stays default-off forever per the discussion
   doc's non-goals (retrieval-lossiness risk).

---

## 7. Working agreements (from the plan doc)

- One phase = one PR series; lands with its own tests and results table.
- Never change two arms' worth of behavior in one experiment — each phase
  compares exactly one new mechanism against the previous best.
- All experiment configs/seeds live in `experiments/configs/`; results JSONL
  is committed so tables are reproducible.
- Report **distributions** (median/P90/mean), never just means.
- Feature flags default **off** until their gate passes.

## 8. Immediate next actions (per the plan doc, unstarted)

1. Land Phase 0.1 telemetry (duplicate counter, cache-read accounting, per-turn
   history token counts) — small, uncontroversial diffs.
2. Build the `aggregate` and `retry-stress` generators + runner skeleton.
3. Run the baseline census on current `main` — duplicate-sub-call ceiling and
   cache-read share, which size Phases 2–3 before writing either.
4. Land the Phase 1 salvage fix with unit tests (~1 day, improves every
   subsequent measurement).

**Status as of this session:** none of the above have been implemented yet —
this document is the map, not a progress log. A prior attempt at the Phase 1
code fix was made and then explicitly reverted at your request.
