# Pruning in RLMs: Where It Can Actually Help (Discussion)

> Status: discussion document, not a design commitment.
> Scope: evaluates whether adding "pruning" at any layer of this RLM implementation —
> root history, prompt caching, sub-calls, mid-instance summarization, the recursion
> tree — can produce a real, measurable improvement over the current v3 architecture.
> Grounded in the arXiv:2512.24601v3 paper and the code in `rlm/`.

---

## 0. TL;DR verdict

Yes — but not everywhere, and mostly not where people first look. The RLM
architecture *already is* a pruning machine: the raw context never enters the root
model's history, stdout is truncated at ~20K chars per block
(`rlm/utils/parsing.py:format_iteration`), and child-RLM trajectories are discarded
entirely (only the final string returns to the parent). Naive "prune the context"
proposals are therefore redundant with the core design.

The real openings, ranked by expected return on effort:

| Rank | Layer | Idea | Expected win | Risk |
|---|---|---|---|---|
| 1 | Sub-calls | Exact-match memoization of `llm_query` / batched calls | Large cost/latency cut on retry-heavy trajectories; makes error recovery ~free | Very low |
| 2 | Root history | Observation aging: stub out *old* REPL outputs, keep code + errors | Directly attacks context rot; delays/avoids compaction | Low–medium (cache tension, see §3) |
| 3 | Sub-calls | Cache-aware sub-call structure (shared-prefix prompts + explicit `cache_control`) | 50–90% input-token discount on repeated-chunk queries | Low |
| 4 | Compaction | Replace wholesale summary with staged pruning (prune first, summarize last) | Strictly dominates current compaction | Low |
| 5 | Context side | Harness-level staged filtering primitive (`llm_filter`) | Task-dependent; big on sparse tasks | Medium (recall loss) |
| 6 | Recursion tree | Early termination of low-value children | Tail-cost control | High (hard to judge value mid-flight) |

The single most important empirical anchor from the paper: **median RLM cost is
already cheaper than a plain long-context call; the *mean* is dominated by a tail of
struggling, loopy trajectories** (§5.5 of the paper). Pruning proposals should be
judged almost entirely by what they do to that tail, not to the median.

---

## 1. What the system already prunes (so we don't reinvent it)

Before proposing additions, be precise about the pruning that is *structural* in
Algorithm 1 and in this codebase:

1. **Context pruning by construction.** `context` lives in the REPL
   (`local_repl.py:add_context`); the root model sees only metadata
   (`prompts.py:build_rlm_system_prompt` — type + total char count). This is the
   paper's property #1 and it is the biggest pruning act in the whole system.
2. **Observation truncation.** Every REPL output block is tail-trimmed at
   `max_character_length=20000` before entering history
   (`parsing.py:format_iteration`). This is per-block, at write time.
3. **Subtree pruning.** `RLM._subcall` returns only `completion.response` to the
   parent's REPL; the child's entire multi-turn trajectory is garbage-collected
   (kept only in the logger). The recursion tree is maximally pruned already.
4. **Opt-in compaction.** `compaction=True` triggers a full-history summarization at
   85% of the model window (`rlm.py:_compact_history`), stashing the raw trajectory
   in the REPL `history` variable — a nice touch, because the pruned material stays
   *recoverable* rather than destroyed.

So the question is never "should RLMs prune?" — they do. It's "which *residual*
accumulation is still unpruned, and is pruning it worth the interaction costs?"

The residuals are: (a) the root history's ever-growing pile of stale REPL outputs,
(b) redundant sub-call work, and (c) the buffers the model builds before
aggregation. Those are the targets below.

---

## 2. Layer 1 — Sub-call pruning: memoization (the clearest win)

### The evidence in the code

`local_repl.py:execute_code` does this:

```python
try:
    combined = {**self.globals, **self.locals}
    exec(code, combined, combined)
    for key, value in combined.items():          # <-- only runs on success
        if key not in self.globals and not key.startswith("_"):
            self.locals[key] = value
    ...
except Exception as e:
    stderr = stderr_buf.getvalue() + f"\n{type(e).__name__}: {e}"
```

If a block raises at item 950 of a 1,000-sub-call loop, the locals update is
skipped: **every sub-call result already paid for in that block is discarded.** The
model's only recourse is to re-run the loop — re-paying for up to 949 identical
LLM calls. The paper independently flags exactly this dynamic: syntax/runtime errors
are "especially costly at higher recursion depths because they propagate into whole
subtrees of sub-calls" (paper §finding 4), and weaker models produce more of them.

### The proposal

An exact-match cache keyed on `(model, prompt)` (hash of the fully rendered prompt
string), living in the `LMHandler` so it is shared across `llm_query`,
`llm_query_batched`, and depth-1 fallback calls within one `completion()`:

- **Scope: per-completion by default.** Cross-session caching changes semantics
  (staleness, nondeterminism across runs) and should be a separate opt-in.
- **Hit condition: byte-identical prompt.** No semantic/embedding similarity — a
  "similar" chunk is not the same chunk, and silent semantic cache hits are a
  correctness hazard (two near-identical log lines can have opposite answers).
- **Interaction with `_pending_llm_calls` telemetry:** cache hits should still be
  logged (marked `cached=True`, cost 0) so the cost-distribution telemetry the paper
  relies on stays honest.

### Why this is pruning

It prunes the *sub-call multiset*: the set of LLM invocations actually dispatched is
the deduplicated set of prompts, not the raw sequence the model's code generates.
Retry loops, "let me re-run that cell with a fix on line 3" turns, and
partially-failed `llm_query_batched` batches (retrying the whole list is the natural
model behavior) all collapse to near-zero marginal cost.

### Expected effect

- Median trajectories: little change (few repeats).
- Tail trajectories (the mean-cost drivers): potentially 30–70% sub-call cost
  reduction, because tails are precisely the loopy, retry-heavy runs.
- Zero quality risk: identical prompt → identical intent. (Set temperature-sensitive
  users can disable it; with `sub_sampling_args` temperature > 0 a re-sample is
  sometimes *wanted* — e.g. the paper's "independent second-opinion re-dispatch"
  verification pattern. So the cache must be bypassable: an opt-out flag or a
  `llm_query(..., fresh=True)` kwarg, and verification prompts should differ
  textually anyway.)

**Complementary fix (arguably a bug fix, not a feature):** salvage partial state
from failed blocks. Since `exec(code, combined, combined)` mutates `combined` in
place, the variables assigned *before* the exception are sitting right there —
copying them into `self.locals` in the `except` branch preserves paid-for work and
lets the model resume instead of restart. Memoization makes retries cheap; salvage
makes many retries unnecessary.

---

## 3. Layer 2 — Root-history pruning vs. prompt caching (a genuine tension)

### Current state

- History is strictly append-only (`rlm.py:completion` — `message_history.extend`).
- No client sets `cache_control` (checked all of `rlm/clients/*.py`); Anthropic
  prompt caching is therefore **unused**, and OpenAI's automatic prefix caching is
  the only thing making the append-only re-read affordable today.
- Cost of the root loop is quadratic-ish in turns: turn *t* re-reads all prior
  turns. With 30 iterations × up to 20K chars of output each, the root history can
  approach ~600K chars — past most windows, which is why compaction exists.

### The pruning idea

"Observation aging": REPL outputs older than *k* turns get collapsed to a stub —

```
REPL output: [pruned — 14,203 chars; full text recoverable via history/REPL state]
```

— while the model's own **code and prose are kept verbatim, and stderr is kept
verbatim** (removing error messages makes the model repeat failed approaches; this
is well-established agent-design lore and consistent with the paper's finding that
recovery-from-bad-decomposition is a thing RLMs actually do across turns).

The RLM setting is *uniquely* friendly to this, in a way generic ReAct agents are
not: **the pruned material is not lost.** The data an old `print()` showed still
lives in REPL variables; the model can re-derive any pruned observation with one
line of code, or ask `llm_query` about the variable. Pruning root history in an RLM
is closer to *lossless* than in any other agent architecture, because the REPL is
the source of truth and history is just a view. That is the strongest argument that
pruning here is not merely "compaction with extra steps."

### The tension with prompt caching

Prefix caches (OpenAI automatic, Anthropic explicit) are invalidated at the first
changed byte. Rewriting turn *t−k* on every turn means **zero cache reuse from that
point forward, every turn** — you'd trade a 50–90% cached-input discount on the
tail of the history for a token-count reduction. For providers where cached input is
~10× cheaper than fresh input, aggressive per-turn pruning can easily *raise* cost
while lowering token count. So:

- **Per-turn sliding-window pruning: probably a net loss on cost.** Its only
  defensible motivation is *quality* (context rot) and *fitting the window*.
- **Batched, watermark-style pruning: the right shape.** Prune only when crossing a
  threshold (e.g. every time history grows another 25% of the window), prune a large
  block at once, and keep everything before the watermark byte-stable. You pay one
  cache miss per pruning event instead of one per turn — same amortization logic as
  compaction, but cheaper and lossless-er.
- **Do both:** staged escalation — (1) append-only until watermark, (2) prune old
  observation payloads (keep code/prose/stderr), (3) only if *still* over threshold,
  fall back to the existing summary compaction. Stage 3 becomes rare. This strictly
  dominates the current `_compact_history`, which jumps straight to the lossiest
  option (an LLM-written summary that must "preserve concrete intermediate results
  exactly" — an instruction that fails exactly when it matters, on long number-heavy
  buffers).

### The quality question (the part that actually needs an experiment)

Does stubbing old observations *help* the root model, beyond cost? The paper's
context-rot argument says yes in expectation: the root model's window filling up
with stale 20K-char dumps is the same disease the RLM was built to cure, one level
up. The counter-risk is that the model loses situational awareness ("did chunk 7
say X?") and re-queries. But note the mitigation is already in the architecture: the
orchestrator addendum in `prompts.py` explicitly teaches the model to treat long
stdout as pollution and keep recaps in variables. Pruning aligns the harness with
what the prompt already asks for.

**Experiment design:** OOLONG-style linear-aggregation task at 2–5× the root window,
3 arms — (a) append-only + compaction (current), (b) watermark pruning, (c)
watermark pruning + explicit Anthropic `cache_control` breakpoints at the watermark.
Measure accuracy, median and *P90* cost, turns-to-answer. The paper's finding #5
predicts arm (b/c) wins mostly at P90.

### Sub-call-side prompt caching (independent of pruning, cheap to add)

Two concrete, low-risk wins in the current code:

1. **`rlm_query` children share a large identical prefix** — the full RLM system
   prompt + orchestrator addendum. Every child pays it fresh today. One
   `cache_control` breakpoint after the system prompt makes all children in a
   `rlm_query_batched` fan-out share it.
2. **Chunk-stable, question-varying sub-calls.** The idiomatic RLM pattern asks
   multiple questions of the same chunk across turns (probe → extract → verify). If
   the harness (or the prompt guidance) standardizes sub-call layout as
   *context-first, question-last*, repeated queries against the same chunk hit the
   prefix cache. Today the example prompts in `prompts.py` interpolate the question
   *before* the chunk (`f"Try to answer {query}. Here are the documents: {chunk}"`)
   — exactly backwards for caching. Flipping the canonical order in the system
   prompt's worked examples is a one-line change with a real discount attached.

---

## 4. Layer 3 — Mid-instance summarization to reduce repeated sub-calls

The user-facing framing here is "summarize mid-RLM so the model stops re-issuing
sub-calls it already made." Split it in two:

- **The memory problem** ("what have I already learned?") is best solved *not* by
  summarizing history but by the REPL itself: the paper's memoized-dict pattern
  (§5.3 env_tips — "if it is not in the dict, it does not exist"). The harness can
  reinforce this by injecting a conventional `notes` / `findings` dict at init and
  mentioning it in the system prompt, so decompositions default to writing results
  somewhere durable. That's a prompt/convention change, near-zero cost.
- **The dispatch problem** ("don't re-pay for a repeated call even if the model
  forgets") is Layer-1 memoization (§2). Crucially, memoization works *even when the
  model's memory fails* — it converts "the model repeated itself" from a cost bug
  into a no-op. Summarization tries to prevent the mistake; memoization makes the
  mistake free. Prefer the mechanism that doesn't depend on model discipline.

Mid-instance *summarization* proper (the existing compaction path) should be treated
as the last stage of the escalation ladder in §3, not the first response.

---

## 5. Layer 4 — Pruning the context / buffers themselves

Two distinct sub-ideas:

1. **Pre-filtering context before sub-calls** (cheap-model or regex pass narrows
   candidates, expensive pass extracts). This is already the *advised strategy* in
   the orchestrator addendum ("filter aggressively in Python first... a cheap coarse
   pass narrows candidates"). Promoting it to a harness primitive
   (`llm_filter(chunks, predicate_prompt, model=cheap)`) has modest upside: it
   standardizes a good behavior and routes it to a cheaper model by default. The
   risk is recall loss on information-dense tasks — the paper is explicit that
   sub-calling everything is what wins on dense linear/quadratic tasks, and
   pre-filtering is exactly the retrieval-shaped lossiness RLMs were built to avoid.
   Verdict: fine as an *opt-in tool*, wrong as a default behavior.
2. **Buffer pruning before aggregation.** The canonical map-reduce pattern produces
   N per-chunk answers, most of which are "no relevant information found," and then
   stuffs all N into the final aggregation call. Dropping the null results before
   aggregating is free accuracy (less distractor text in the aggregator's context)
   and free cost. This is best done as *prompt guidance + a worked example* (filter
   `answers` for substantive content before the final `llm_query`), not harness
   machinery — the model writes the filter in one line of Python.

---

## 6. Layer 5 — Pruning the recursion tree

Ideas like "kill child RLMs that look unpromising" or "cap subtree budgets
dynamically" are the weakest of the family:

- The tree is already leaf-pruned structurally (only final strings return).
- Budget/timeout inheritance already exists and is enforced per-child
  (`rlm.py:_subcall` computes `remaining_budget` / `remaining_timeout`).
- Judging a child's value mid-flight requires either another LLM call (spend to
  save) or brittle heuristics (turn count is a bad proxy — the paper notes RLMs
  recover from bad first decompositions).

The one defensible piece: **per-child budget shaping** — a child spawned for a small
chunk inheriting the parent's *entire* remaining budget (as today) means one runaway
child can starve its siblings. Dividing remaining budget across the expected batch
(`remaining / len(prompts)` with a floor, in `rlm_query_batched`) is cheap tail
control. But that's rationing, not pruning, and it should wait for telemetry showing
sibling starvation actually happens.

---

## 7. What NOT to build

- **Semantic/embedding-similarity sub-call caching.** Near-duplicate prompts with
  different answers are common (per-chunk queries differ only in the chunk). Silent
  wrong-answer reuse is a correctness bug you cannot debug from the outside.
- **Pruning the model's own code/prose from history.** Code is tiny relative to
  outputs and is the model's plan-of-record; the paper's recovery behavior depends
  on seeing what was tried.
- **Pruning stderr.** Repeating failed approaches is the documented failure mode;
  errors are the cheapest insurance against it.
- **Per-turn sliding-window observation pruning.** Cache-hostile (§3); use
  watermark batching instead.
- **Default-on context pre-filtering.** Reintroduces retrieval lossiness; the
  paper's core result is that *not* doing this is why RLMs win on dense tasks.

---

## 8. Proposed order of attack (if we proceed to implementation)

1. **Failed-block state salvage** in `LocalREPL.execute_code` (bug-fix-shaped,
   independent value, makes everything else more measurable).
2. **Exact-match sub-call memoization** in `LMHandler`, per-completion scope,
   telemetry-visible, `fresh=True` escape hatch.
3. **Explicit prompt caching**: `cache_control` breakpoint after the system prompt
   in `clients/anthropic.py`; flip worked examples in `prompts.py` to
   chunk-first/question-last ordering.
4. **Watermark observation pruning** with the staged escalation ladder
   (append-only → prune old observation payloads → summary compaction), replacing
   compaction as the default long-run behavior; A/B against current compaction on a
   linear-aggregation benchmark, reporting median *and* P90 cost per the paper's
   cost-distribution methodology.
5. Revisit context-side and tree-side pruning only with telemetry evidence.

The through-line: the RLM's differentiator is that its history is a *view* over
durable REPL state, which makes history pruning unusually safe — and its cost tail
is driven by *repeated* work, which makes memoization unusually valuable. Pruning
proposals that exploit those two structural facts are worth building; pruning
proposals that ignore them re-create either lossy compaction or lossy retrieval,
both of which are the baselines this architecture was designed to beat.
