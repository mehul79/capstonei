# RLM Pruning Experiments — Detailed Execution Plan

> Companion to `docs/pruning-discussion.md`. That document argues *where* pruning can
> help; this one specifies *how we find out*, in what order, with which code changes,
> which benchmarks, which metrics, and which go/no-go gates.
>
> Guiding principle (from the paper's cost finding #5): median RLM cost is already
> good; the mean is ruined by a tail of loopy, retry-heavy trajectories. **Every
> experiment below is judged primarily on P90 cost and accuracy, not on averages.**

---

## Phase map

| Phase | Name | Type | Depends on | Est. effort |
|---|---|---|---|---|
| 0 | Instrumentation + benchmark harness | infra (prerequisite) | — | 3–5 days |
| 1 | Failed-block state salvage | bug-fix-shaped change | 0 | 1 day |
| 2 | Exact-match sub-call memoization | harness feature + A/B | 0, 1 | 2–3 days |
| 3 | Provider prompt caching (breakpoints + prompt reordering) | harness feature + measurement | 0 | 2 days |
| 4 | Watermark observation pruning of root history | research experiment | 0–3 | 1–2 weeks |
| 5 | Conditional follow-ups (buffer pruning, budget shaping, `llm_filter`) | telemetry-gated | 4 | as justified |

Phases 1–3 are safe, independently shippable, and make Phase 4 measurable. Phase 4
is the actual research question ("does pruning root history improve quality/cost?").
Do not reorder: running Phase 4 without Phase 0's telemetry produces unfalsifiable
results, and without Phases 2–3 the cost numbers confound pruning with retry waste
and cache misses.

---

## Phase 0 — Instrumentation + benchmark harness

**Goal:** be able to answer, for any run: how many sub-calls were duplicates, how
fast the root history grew, what fraction of input tokens were cache reads, and
what the cost distribution (median / P90 / mean) looks like per task.

### 0.1 Telemetry additions (code)

1. **Duplicate-sub-call counter.** In `rlm/core/lm_handler.py`, keep a
   `dict[hash(model, prompt), int]` of seen prompts per handler lifetime (one
   handler == one `completion()` call, so scoping is automatic). Record
   `duplicate_subcalls_total` and the duplicated-token volume into `UsageSummary`.
   This is *measurement only* — no caching yet. It tells us the ceiling of what
   Phase 2 can save, per task and per model.
2. **Cache-read accounting.** Extend `ModelUsageSummary` (`rlm/core/types.py`) with
   `cached_input_tokens`. Populate from OpenAI `prompt_tokens_details.cached_tokens`
   and Anthropic `cache_read_input_tokens` / `cache_creation_input_tokens` in
   `rlm/clients/openai.py` and `rlm/clients/anthropic.py`. Today we cannot see
   whether the implicit OpenAI prefix cache is even working for us.
3. **Root-history growth curve.** In `rlm/core/rlm.py:completion`, log
   `count_tokens(message_history)` per iteration (the helper already exists in
   `rlm/utils/token_utils.py` and is already called on the compaction path).
   Emit into the `RLMIteration` record so the logger captures it.
4. **Re-query rate (for Phase 4).** Log, per sub-call, a stable content signature of
   the context slice embedded in the prompt (e.g. hash of the longest line). Post-hoc
   analysis can then count "sub-calls about a chunk that was already queried" —
   the behavioral symptom that history pruning made the model lose its place.

### 0.2 Benchmark suite (new `experiments/` directory)

Synthetic generators (length-controllable, seedable), one per task shape from the
paper's complexity taxonomy, plus one stress task:

| Task | Shape | What it measures | Sizes |
|---|---|---|---|
| `needle` | constant | regression guard — pruning must not hurt easy retrieval | 200K / 1M chars |
| `aggregate` | linear (OOLONG-like: per-item semantic label, then aggregate counts) | the main quality battleground for history pruning | 200K / 1M / 3M chars |
| `pairs` | quadratic (find matching pairs across the whole input) | worst-case context-rot pressure | 200K / 500K chars |
| `retry-stress` | linear + injected flakiness | Phase 1/2 value: sub-LM client wrapper randomly raises on x% of calls mid-batch | 500K chars |

Generator requirements: ground-truth answer computed programmatically; distractor
text generated deterministically from the seed; verifier script (exact / normalized
match) so scoring needs no LLM judge.

### 0.3 Runner + analysis

- `experiments/run.py`: arm config (dict of RLM kwargs) × task × N seeds → JSONL of
  per-run records (accuracy, total/cached tokens, cost, turns, sub-call count,
  duplicate count, wall-clock).
- `experiments/analyze.py`: per arm×task table of accuracy, median / P90 / mean
  cost, median turns; bootstrap CIs on the accuracy delta between arms.
- **Defaults:** N = 20 seeds per arm×task; root model = one frontier-class model,
  sub-model = one cheap model (via `other_backends`) so sub-call costs are visible
  but affordable; `max_iterations=30`, `max_errors=5`, wall-clock timeout on.
- **Budget note:** with ~6 core arm×task cells per phase at N=20, expect a few
  hundred RLM trajectories per phase. Set `max_budget` per run and a per-phase
  spend cap before launching anything.

### 0.4 Baseline runs (the control arm forever after)

Run current `main` (append-only history, `compaction=False` and `compaction=True`
as two sub-arms) across the full suite. Freeze these numbers; every later phase
compares against them.

**Exit criteria for Phase 0:** baseline table exists; duplicate-sub-call ceiling and
cache-read share are known numbers per task. These two numbers directly size the
Phase 2 and Phase 3 opportunities before we build them.

---

## Phase 1 — Failed-block state salvage

**Problem (verified in code):** `rlm/environments/local_repl.py:execute_code` only
copies new variables from the exec namespace into `self.locals` on success. A block
that raises at item 950 of a 1,000-sub-call loop discards every result already paid
for; the model must re-run the loop.

### Change

In the `except` branch, run the same locals-update loop over `combined` (the exec
namespace is mutated in place, so pre-exception assignments are present), then
`_restore_scaffold()`. Append a one-line note to the surfaced stderr:
`"(variables assigned before the error were preserved)"` so the model knows it can
resume rather than restart.

Scope: `LocalREPL` first. Audit `ipython_repl` (cell semantics may already preserve
state — verify with a test rather than assume) and `docker_repl` for the same
pattern; port where applicable in a follow-up.

### Tests

- Unit (`tests/repl/test_local_repl.py`): block assigns `a=1`, calls a mock
  `llm_query`, then raises → `a` and the mock result survive; stderr still reports
  the exception; `answer` scaffold intact.
- Property check: scaffold names (`context`, `llm_query`, …) restored even when the
  failing block shadowed them.

### Measurement

`retry-stress` task, arms: {main, +salvage}. Expect: fewer total sub-calls and
lower P90 cost at equal accuracy. This is also the validation that the
`retry-stress` generator actually exercises the failure path (baseline should show
visible duplicate-call waste; if it doesn't, fix the generator before Phase 2).

**Gate:** ship if no regression on `needle`/`aggregate` and P90 improves on
`retry-stress`. This should be uncontroversial — it's recovering paid-for work.

---

## Phase 2 — Exact-match sub-call memoization

**Hypothesis:** a per-completion, byte-exact cache over sub-call prompts cuts tail
(P90) cost substantially with zero accuracy change, because tail trajectories are
retry-heavy.

### Design

- **Location:** `LMHandler` — shared across `llm_query`, `llm_query_batched`, and
  depth-1 fallbacks; thread-safe (`ThreadingTCPServer` handles requests
  concurrently, so guard with a lock; hold it only around dict get/put, not around
  the LLM call — duplicate concurrent misses are acceptable, or use per-key
  `Future`s if we want single-flight).
- **Key:** `(resolved_model_name, sha256(prompt))`. Value: the completed
  `RLMChatCompletion`.
- **Scope:** per-completion by construction (handler is created per `completion()`
  in `RLM._spawn_completion_context`). Cross-run persistence is explicitly out of
  scope for this phase.
- **API:**
  - `RLM(subcall_cache: bool = False)` — off by default until the experiment says
    otherwise.
  - `llm_query(prompt, model=None, fresh=False)` — `fresh=True` bypasses read *and*
    overwrites the entry. Plumb a `fresh` field through `LMRequest`
    (`rlm/core/comms_utils.py`) and the env-side wrappers in every environment
    (local, ipython, docker proxy, remote REPLs).
  - Batched path: per-prompt cache check **plus intra-batch dedup** (identical
    prompts within one `llm_query_batched` call dispatch once, fan the result out).
- **Semantics caveats (document in the docstring):**
  - With `temperature > 0` in `sub_sampling_args`, caching changes behavior — the
    paper's "independent second-opinion re-dispatch" verification pattern *wants* a
    fresh sample. Mitigation: `fresh=True`, plus a system-prompt sentence telling
    the model that repeated identical prompts return cached answers and
    verification prompts should be reworded or use `fresh=True`.
  - Cache hits must still be appended to `_pending_llm_calls` telemetry, marked
    `cached=True` with zero cost, so cost accounting stays honest.

### Tests

- Mock-LM unit tests (`tests/mock_lm.py`): call count assertions for hit / miss /
  `fresh` / intra-batch dedup / cross-turn reuse within one completion / no leakage
  across two `completion()` calls.
- Concurrency test: batched request with duplicated prompts under thread pressure.

### Experiment

Arms: {salvage-only (Phase 1 result), +memoization}. Tasks: `retry-stress`,
`aggregate` (1M), `pairs`. Report: sub-call count, duplicate hit rate, accuracy,
median/P90 cost.

**Gates:**
- Ship default-off if accuracy is unchanged (CI overlapping zero delta) and P90
  improves on `retry-stress`.
- Flip default-on only if `aggregate`/`pairs` (normal trajectories) also show hit
  rates > ~5% in the Phase 0 duplicate census — otherwise it stays an opt-in
  reliability feature.

---

## Phase 3 — Provider prompt caching

**Hypothesis:** the append-only root loop and the fan-out of children re-paying the
same system prompt leave a 50–90% input-token discount on the table. Independent of
any pruning; also a prerequisite for honestly costing Phase 4 (which trades cache
hits for smaller histories).

### 3a. Anthropic explicit caching

In `rlm/clients/anthropic.py`: `cache_control: {"type": "ephemeral"}` breakpoint on
the system block, and a second breakpoint on the last message of the stable history
prefix (the messages array grows append-only, so the natural policy is: mark the
penultimate user message each turn). Record cache-creation/read tokens into usage
(done in Phase 0.2).

### 3b. Sub-call prompt layout

Two changes in `rlm/utils/prompts.py`:
- Flip every worked example to **chunk-first, question-last** (today:
  `f"Try to answer {query}. Here are the documents: {chunk}"` — backwards for
  prefix caching).
- Add one guidance sentence: when re-querying the same chunk, keep the chunk bytes
  identical and vary only the trailing question.

This is prompt-level, so it needs an accuracy regression check (`aggregate`,
`needle`) — ordering flips have occasionally moved benchmark numbers.

### 3c. Child-RLM system-prompt sharing

`rlm_query` children all render the same system prompt; with 3a in place they hit
the cache automatically. Verify via the cache-read telemetry on a
`rlm_query_batched` fan-out microbench.

### Experiment

Arms: {Phase-2 best, +3a, +3a+3b}. Tasks: `aggregate` (1M), plus a
probe→extract→verify scripted scenario that re-queries chunks. Primary metric:
net cost (not tokens); secondary: cache-read share.

**Gate:** ship if net cost drops and accuracy is flat. (3a is essentially free to
ship even at small wins; 3b requires the regression check to pass.)

---

## Phase 4 — Watermark observation pruning (the research experiment)

**Hypothesis:** stubbing out *old REPL outputs* from root history — while keeping
the model's own code/prose and all stderr — improves quality on long trajectories
(less context rot) and reduces or delays lossy compaction, at acceptable cache
cost, because in an RLM the pruned material remains recoverable from REPL state.

### Mechanism

Config on `RLM`: `pruning: Literal["off", "watermark"] = "off"`,
`prune_watermark_pct: float = 0.5`, `prune_keep_last_k: int = 3`.

Loop change in `rlm/core/rlm.py:completion`, checked where compaction is checked
today:

1. When `count_tokens(message_history) >= prune_watermark_pct * context_limit`,
   walk history and replace the *REPL-output user messages* older than the last
   `prune_keep_last_k` turns with a stub:
   `REPL output: [pruned — {N} chars. Data remains in REPL variables; re-print or
   llm_query them if needed.]`
   **Keep verbatim:** all assistant messages (code + prose), and the stderr portion
   of pruned outputs (error history prevents repeated failed approaches).
2. Prune in one batch per watermark crossing (never per-turn) — one prefix-cache
   miss per event, amortized, matching the Phase 3 breakpoint policy.
3. Before pruning, append the full un-pruned segment to the REPL `history` variable
   (reuse `append_compaction_entry` machinery) so nothing is unrecoverable.
4. Escalation ladder: if history is *still* ≥ `compaction_threshold_pct` after
   pruning (model prose itself is huge), fall through to existing `_compact_history`
   summary. Expected to become rare.

**Implementation prerequisite:** `format_iteration` currently merges stdout+stderr
into one opaque user message. Tag messages at creation (e.g. a parallel
per-message metadata list, or structured markers) so the pruner can distinguish
observation payload from stderr without re-parsing heuristically. Do this as a
small refactor PR before the pruner itself.

### System-prompt addition (one paragraph)

Tell the model the harness prunes old REPL outputs, that the data still lives in
variables, and to keep durable notes in a dict rather than relying on old stdout —
this aligns the harness with what the orchestrator addendum already teaches.

### Experiment design (the centerpiece)

Arms (all on top of Phase 1–3 winners):

| Arm | History policy |
|---|---|
| A (control) | append-only, `compaction=False` |
| B (current mitigation) | append-only, `compaction=True` |
| C | watermark pruning, compaction fallback |
| D | C + Anthropic breakpoints re-anchored at each prune event |

Tasks: `aggregate` at 1M and 3M chars (long trajectories are the point — verify in
Phase 0 baselines that these need >10 turns; if not, scale up), `pairs` at 500K,
`needle` at 1M (regression guard).

Metrics, in priority order:
1. **Accuracy** (with bootstrap CI on deltas vs. A and B).
2. **P90 and median cost** (net of cache discounts — this is why Phase 3 ships
   first).
3. **Turns to answer** and fraction of runs hitting `max_iterations`.
4. **Re-query rate** (Phase 0.4 signature telemetry): does pruning make the model
   re-ask about chunks it already processed? This is the leading indicator of the
   "lost situational awareness" failure mode.
5. **Compaction events per run** (C/D should drive B's summarization to ~0).

**Gates:**
- **Win:** C or D ≥ A and B on accuracy (or within CI) *and* better on P90 cost or
  max-iteration rate → make watermark pruning the default long-run policy, demote
  summary compaction to fallback.
- **Partial:** accuracy flat, cost flat, but compaction events → 0 → ship as the
  new `compaction=True` implementation (strictly less lossy).
- **Kill:** accuracy drops beyond CI on `aggregate` or re-query rate jumps > ~2× →
  document negative result in `docs/pruning-discussion.md` and stop; the
  architecture's existing pruning was already sufficient.

Ablations if the primary comparison is promising: `prune_keep_last_k ∈ {1, 3, 6}`;
watermark ∈ {0.35, 0.5, 0.65}; stub-with-first-200-chars vs. pure stub.

---

## Phase 5 — Telemetry-gated follow-ups (do not start until Phase 4 concludes)

1. **Buffer-pruning guidance** (prompt-only): add one worked-example line filtering
   "no relevant information" chunk answers before the aggregation `llm_query`.
   Cheap A/B on `aggregate`.
2. **`findings` dict convention:** inject an empty `findings = {}` at REPL init and
   mention it in the system prompt (paper §5.3 memoized-dict pattern). Measures
   against re-query rate.
3. **Per-child budget shaping** in `rlm_query_batched`
   (`remaining_budget / len(prompts)` with a floor): only if Phase 0–4 telemetry
   shows runaway-child sibling starvation actually occurring.
4. **`llm_filter` opt-in primitive** (cheap-model pre-filter): only if a
   user-facing demand shows up; default-off forever per the discussion doc
   (retrieval-lossiness risk).

Explicit non-goals (from `pruning-discussion.md` §7): semantic-similarity sub-call
caching, pruning code/prose or stderr, per-turn sliding-window pruning,
default-on context pre-filtering.

---

## Working agreements

- **One phase = one PR series** on a `pruning/phase-N-*` branch; each lands with
  its tests and its experiment results table pasted into the PR description.
- **Never change two arms' worth of behavior in one experiment.** Each phase's
  experiment compares exactly one new mechanism against the previous best.
- **All experiment configs and seeds live in `experiments/configs/`** and results
  JSONL is committed (small) so tables are reproducible.
- **Report distributions, not means**, in every results table: median / P90 / mean,
  per the paper's own methodology.
- Feature flags default **off** until their gate passes; flipping a default is its
  own decision with the full-suite regression run attached.

## Immediate next actions (this week)

1. Land Phase 0.1 telemetry (duplicate counter, cache-read accounting, per-turn
   history tokens) — small, uncontroversial diffs.
2. Build the `aggregate` and `retry-stress` generators + runner skeleton.
3. Run the baseline census: duplicate-sub-call ceiling and cache-read share on
   current `main`. These two numbers tell us how big Phases 2 and 3 really are
   before we write either.
4. Land the Phase 1 salvage fix with unit tests (it's a day of work and improves
   every subsequent number).
