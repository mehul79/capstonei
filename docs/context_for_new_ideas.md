# Context for new ideas

Background needed to reason about this repo's pruning work: what RLM is, what the
`trec_coarse` benchmark split actually looks like, and what pruning approaches have
been tried on it so far (and why they failed or came up empty).

---

## What is RLM?

**RLM (Recursive Language Model)** is an inference-time *scaffold* wrapped around a
base LLM — not a new model architecture. Paper: "Recursive Language Models," Alex L.
Zhang, Tim Kraska, Omar Khattab (MIT CSAIL), arXiv:2512.24601. Full engineering spec
in [docs/RLM_CONTEXT.md](docs/RLM_CONTEXT.md).

**The core idea:** instead of stuffing a long prompt into the LLM's context window,
load it as a variable inside a persistent Python REPL, and let the LLM write code
that slices/queries/transforms that variable — including calling sub-LLMs
recursively from within that code — accumulating results in REPL variables until
it's ready to answer. The root model's own chat history **never contains the raw
prompt**, only metadata about it (length, previews) plus the code it wrote and
truncated stdout.

Three properties that make something an RLM (not just "an agent with a code tool"):
1. **Symbolic handle, not inlined text** — the prompt lives in the REPL, never in
   the LLM's own context.
2. **Unbounded output via REPL variables** — the final answer can be built up over
   many turns and returned via `FINAL(...)`/`FINAL_VAR(...)`, not typed out directly
   in one generation.
3. **True programmatic recursion** — sub-LLM/sub-RLM calls are callable *functions
   the model's own code can loop over* (e.g. `for chunk in chunks: llm_query(...)`),
   not a fixed one-action-per-turn dispatch.

In this repo, RLM wraps two models: a **root model** (writes the REPL code, sees
only metadata) and a **sub-model** (cheaper, answers sub-queries the root code
dispatches — either single calls via `llm_query` or **batched** calls via
`llm_query_batched`/`rlm_query_batched`). Batched sub-calls are the thing this
repo's pruning work targets: when the root model's code issues a *batch* of
sub-call prompts in one shot, can some of that batch be pruned before dispatch
without losing information?

---

## What is the trec_coarse split?

This repo is trimmed to **only** the `trec_coarse` slice of **Oolong-synth**
(Oolong is the parent benchmark — "Evaluating Long-Context Reasoning and
Aggregation," arXiv:2511.02817). All other Oolong-synth source datasets
(agnews, imdb, multinli, etc.) and all of Oolong-real have been removed.

**Mechanics:** `trec_coarse` starts from TREC — a set of ~1500+ short
general-knowledge questions, each labeled with one of 6 coarse answer-type
categories: `abbreviation`, `entity`, `human being`, `numeric value`, `location`,
`description and abstract concept`. Oolong-synth concatenates many of these
labeled QA pairs into one long **context window** (context lengths are powers of
2 — 16K/32K/65K/131K tokens are the common buckets used in this repo's
notebooks), then asks a question that requires **aggregating across the whole
window**, not just looking up one fact. Three question-complexity tiers exist:

- **Counting** (`most_common_label`-style) — e.g. "what is the least/most common
  answer-type label across all questions in this window?" This requires
  classifying *every* question in the window and tallying counts.
- **User Info** — cross-referencing across instances (e.g. tied to synthetic
  "users" attached to items).
- **Timeline** — ordering/temporal reasoning across instances.

The pipeline: `generate_dataset.py` + `task_constructors.py` build the long
context windows and questions from `validated_data/trec_coarse_validated.jsonl`
(the source atoms) → `subsample.py` balances/subsamples to 50 questions per
context window into the actual benchmark dataset (published as
`oolongbench/oolong-synth` on HF, split `trec_coarse`) → notebooks evaluate
against it, scored by `oolong_eval_code/src/eval/eval_helpers.py`
(`synth_process_response`): exact match for labels/user IDs/dates, partial credit
`0.75^|y - ŷ|` for numeric counts.

**Why this matters for pruning:** Counting-tier tasks are the ones that make the
root model's REPL code split the context into N chunks and batch-dispatch
"classify/count the labels in chunk i" to the sub-model — that's exactly the
batched-sub-call pattern semantic pruning is trying to optimize.

---

## Pruning attempts, and what happened

### 1. Exact-duplicate telemetry (the shared `rlm/` fork, nb3)

Before any active pruning, the `rlm/` fork (used by `nb2`/`nb3`, a different
contributor's work — see [docs/RLM_PRUNING_ROADMAP.md](docs/RLM_PRUNING_ROADMAP.md),
[docs/PHASE1_EXECUTION_PLAN.md](docs/PHASE1_EXECUTION_PLAN.md)) added
**measurement-only** telemetry: `duplicate_subcalls` / `duplicate_subcall_input_tokens`
on `UsageSummary`, counting how many sub-call prompts within one `completion()`
were **byte-identical** repeats of an earlier one. No caching/pruning happens —
it just measures the ceiling of what exact-dup memoization could save. This is
the baseline "how much duplication exists" number.

### 2. Semantic sub-call pruning (`rlm2`, this work) — first version: FAILED (false merges)

Built as a fully separate package `rlm2` (never touches `rlm/`), per
[docs/RLM2_SEMANTIC_PRUNING_PLAN.md](docs/RLM2_SEMANTIC_PRUNING_PLAN.md). When the
root model emits a **batch** of sub-call prompts, cluster near-identical prompts
by OpenAI-embedding (`text-embedding-3-small`) cosine similarity
(`sim_threshold=0.92`) and dispatch only one representative per cluster, fanning
its answer back to the rest.

**Result on a real 5-task smoke test (`nb4_rlm_semantic_pruning.ipynb`):**
`semantic_clusters_formed=3`, `semantic_pruned_subcalls=12` — looked like a win.

**On inspection of the actual sub-call prompts (pulled from the RLM trajectory
logs), every single merge was a false merge.** Counting-tier batches look like:

```
You are given a list of general-knowledge questions. For each question, assign
exactly one of the 6 TREC coarse categories: ...
Chunk 1/8. Number of questions in this chunk: 200.
Questions:
1. What stadium do the Miami Dolphins play their home games in?
2. ...
```

All 8 chunk-prompts in a batch share the same ~500–1200 character instruction
template and only differ in the chunk marker + the actual 200 questions. That
shared template dominates the embedding, so cosine similarity between two
*completely different* chunks of 200 questions still lands at 0.92–0.94 — above
the threshold. Confirmed cases: 5 of 8 chunks merged in one batch (800 different
questions never independently counted), all 8 of 8 chunks merged in another (7
of 8 chunks' work discarded). This would have silently corrupted counting
answers while making the run look cheaper and no worse on the (tiny) accuracy
sample — "getting lucky on accuracy" exactly as suspected before verification.

### 3. Fix attempt: strip shared template + require lexical overlap — WORKED, but reveals problem #4

Two independent signals, both computed on the batch's *distinguishing content*
after stripping the longest common prefix/suffix shared across the whole batch:
- embedding cosine ≥ `sim_threshold` (0.92, unchanged), **and**
- token-level Jaccard overlap of the stripped cores ≥ `min_lexical_overlap`
  (default 0.6).

Measured on the actual false-merge pairs vs. a synthetic true duplicate: false
merges sit at Jaccard **0.23–0.30**, a true typo/whitespace-level duplicate sits
at **~0.95–1.00** — a ~3x separation, not a fragile threshold bump. Verified
live: all 13 false merges from the smoke test disappeared (0 remaining), while a
synthetic true duplicate ("What is the capital of France?" vs "...France ?")
still merged correctly. Implemented in
[rlm2/rlm2/core/semantic_pruning.py](rlm2/rlm2/core/semantic_pruning.py).

**Known cost of this fix:** it's deliberately conservative. A genuine paraphrase
with very different wording (e.g. "population of Tokyo?" vs "how many people
live in Tokyo?") shares few tokens after stripping and will now be **declined**
— both run. Correct tradeoff (false merge corrupts an answer; missed merge only
costs one extra sub-call), but it narrows semantic dedup to mostly catching
near-lexical duplicates (typos, whitespace, reordering, minor edits) rather than
true paraphrases.

### 4. Open problem, unresolved: no evidence pruning has anything to catch on this workload

With the false-merge fix applied, re-checking the same 5-task sample: **zero
legitimate clusters formed.** Every batch in that sample was a clean,
non-overlapping chunk partition (chunk 1/8, 2/8, ... — the root model itself
avoided asking redundant questions), so there was nothing for either exact-dup
(`duplicate_subcalls`, item 1 above) or semantic dedup to catch. This is not a
bug — it may be a real negative result specific to Counting-tier trec_coarse
tasks, where the root model's own code-gen habit is "partition cleanly," leaving
no accidental duplication for a dedup layer to remove.

**Not yet done:** checking whether `duplicate_subcalls` telemetry from prior
nb3 runs (or the other Oolong-synth task tiers — User Info cross-referencing,
Timeline — which are structurally more likely to re-ask overlapping questions
than a clean chunk-count partition is) shows any real duplicate-sub-call
population anywhere in this benchmark. Until that's checked, it's unclear
whether semantic pruning has *any* target in this repo's current workload, or
whether the negative result is specific to the 5-task Counting-tier sample so
far tested.

### 5. Confidence-based pruning — implemented, never actually tried live

`rlm2` also implements a second, independent pruning mode: score each surviving
cluster representative's expected usefulness with one cheap judge-LM call, drop
prompts below a threshold (default 0.20). **Off by default**, and not yet
exercised on a real batch — it's guesswork made without the underlying data (the
judge never sees the actual document), so it's flagged in the plan as something
to only turn on to measure its effect separately, not to trust by default.
