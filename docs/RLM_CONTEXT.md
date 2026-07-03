# Recursive Language Models (RLM) — Engineering Context Document

> Source paper: **"Recursive Language Models"** — Alex L. Zhang, Tim Kraska, Omar Khattab (MIT CSAIL), arXiv:2512.24601v3 [cs.AI], 11 May 2026.
> Reference implementation mentioned in paper: https://github.com/alexzhang13/rlm
>
> This document is a self-contained engineering brief. It is written so that a coding agent with no prior exposure to the paper can implement a working RLM system end-to-end: the core algorithm, the exact prompts used, the REPL/tool contract, recursion semantics, failure modes to guard against, and evaluation considerations. Where the paper is ambiguous or leaves implementation choices open, this is flagged explicitly as a **[DESIGN CHOICE]**.

---

## 1. What an RLM Is (Core Concept)

A **Recursive Language Model (RLM)** is an **inference-time scaffold** wrapped around a base LLM `M` (with a finite context window `K`). It is NOT a new model architecture — it's an agent loop + programming environment design. The goal: let `M` answer queries over prompts `P` that are arbitrarily longer than `K` (the paper demonstrates >10M tokens), without ever putting the entire prompt into `M`'s context window.

**The key idea in one sentence:** instead of feeding a long prompt directly into the LLM's context, load it as a variable inside a persistent Python REPL environment, and let the LLM write code that inspects, slices, transforms, and recursively re-queries itself (or sub-copies of itself) over pieces of that variable — accumulating results in REPL variables until it's ready to produce a final answer.

An RLM exposes the **same external interface as a normal LLM call**: input = string prompt, output = string response. It is a drop-in replacement conceptually, but internally is a loop, not a single forward pass.

### 1.1 Why this matters (motivation)
- Frontier LLMs suffer **context rot**: quality degrades as prompt length grows, and degrades *faster* for more complex tasks (tasks needing quadratic/pairwise reasoning degrade fastest; tasks needing only local/constant lookups degrade slowest).
- Standard mitigations are lossy: **context compaction/summarization** (discard/summarize old context) and **retrieval** (fetch snippets into context) both bound how much of the prompt can be *densely* used at once.
- Sub-agent / tool-calling frameworks typically only let the LLM verbalize a few explicit sub-calls autoregressively — they can't *programmatically* loop over the input (e.g., "for each of these 10,000 chunks, call an LLM") because the input itself lives inside the LLM's own context.
- RLMs solve this by moving the prompt **out of the neural network's context and into an external persistent environment (a REPL)**, which the model manipulates symbolically (via code) rather than by reading it token by token.

### 1.2 What makes an RLM different from "just an agent with a code tool"
The paper explicitly contrasts a correct RLM design (Algorithm 1) against a superficially similar but flawed design (Algorithm 2) to highlight three necessary properties. **Any implementation must satisfy all three:**

1. **Symbolic handle, not inlined text.** The raw prompt `P` must be stored as a variable in the environment, never inserted into the LLM's own chat history/context window. The LLM only ever sees *metadata* about it (length, prefix, chunk boundaries) — never the raw content — until it deliberately reads slices via code.
2. **Output is unbounded via REPL variables, not via a "Finish" action holding a literal string in the LLM's own generation.** The final answer can be built up over many turns inside REPL variables (arbitrarily long) and only referenced by name at the end (`FINAL_VAR`), rather than requiring the LLM to type out the whole answer as one generation (which would be bounded by `M`'s max output length).
3. **True programmatic / symbolic recursion.** The environment must expose sub-LLM calls (and sub-RLM calls) as **callable functions inside the code the LLM writes** — not as a fixed "action type" the agent loop dispatches once per turn. This lets the model write a `for` loop or list comprehension that issues potentially `Ω(|P|)` or `Ω(|P|²)` sub-calls programmatically in a single turn, rather than being limited to a handful of manually verbalized sub-calls.

If your implementation puts the prompt into the chat history, or only allows a single sub-call per action step, or forces the final answer to be typed directly, **it is not an RLM** — it's the "Algorithm 2" anti-pattern the paper warns against.

---

## 2. The Core Algorithm

### 2.1 Pseudocode (Algorithm 1 from the paper)

```
Input:  prompt P
Output: response Y

state ← InitREPL(prompt = P)                 # load P as a variable in a fresh REPL
state ← AddFunction(state, sub_RLM_M)         # expose a sub-RLM / sub-LLM calling function
hist  ← [Metadata(state)]                     # LLM's own context starts with ONLY metadata

while True:
    code             ← LLM_M(hist)                       # ask the root LLM to write REPL code
    (state, stdout)  ← REPL(state, code)                 # execute it in the persistent environment
    hist             ← hist ∥ code ∥ Metadata(stdout)     # append code + (truncated) output metadata
    if state[Final] is set:
        return state[Final]
```

Key properties embedded in this loop:
- **`hist` (the root LLM's own context) never contains the raw prompt `P`.** It only ever contains: the initial metadata, and then, turn by turn, the code the LLM itself wrote plus metadata/truncated previews of what that code printed.
- **`state` is the REPL's persistent variable namespace** — it survives across iterations of the loop (a real REPL session, not a fresh interpreter each turn).
- The loop terminates when the LLM sets a `Final` value in the REPL state (see §3.4 for the exact `FINAL(...)` / `FINAL_VAR(...)` convention used operationally).
- `stdout` from each code execution is truncated/summarized before being appended to `hist`, specifically to prevent the root LLM's own context from silently ballooning back up with prompt content indirectly (e.g., by printing large chunks). **This truncation of stdout metadata is essential — do not skip it.**

### 2.2 The "wrong but tempting" design to avoid (Algorithm 2)

```
Input:  prompt P
Output: response Y

actions ← {Finish, Exec, Search, sub_LLM_M}
hist    ← [Metadata(actions), P]              # FLAW #1: raw P inlined into LLM context
while True:
    (action, val) ← LLM_M(hist)
    if action is Finish:
        return val                             # FLAW #2: output bounded by one generation's length
    out ← RUN(action, val)                      # FLAW #3: sub_LLM is one discrete action, not
    hist ← hist ∥ (action, val, out)             #          a function callable inside arbitrary code
    if Tok(hist) > K:
        hist ← Compact(hist)                     # falls back to lossy compaction once over budget
```

This is a normal ReAct-style tool-using agent with compaction. It is a reasonable baseline (and the paper does benchmark against it / against compaction, retrieval agents, and CodeAct-with-subcalls) but it inherits `M`'s context window limit on the input and lacks true programmatic recursion. **Build your RLM as Algorithm 1, and optionally also implement Algorithm 2 as a baseline for comparison/testing.**

---

## 3. The REPL Environment — Exact Contract

This is the part that actually needs to be built as software. The REPL is a **persistent Python execution environment** (think: a long-lived IPython/Jupyter-kernel-like session) that the root LLM interacts with turn by turn.

### 3.1 Initialization

On session start, initialize a REPL/kernel with:

1. **`context`** — a variable holding the user's prompt/content.
   - It can be a plain string, OR pre-chunked (e.g., a list of strings / list of documents), depending on task shape. The paper's prompt template refers to `context_type`, `context_total_length`, and `context_lengths` (a list of per-chunk lengths) — implying the environment often represents `context` as a **list of chunks** with known lengths, not just one giant string. **[DESIGN CHOICE]**: support both — a flat string mode and a pre-chunked list-of-documents mode — and pick based on the nature of the input (e.g., multi-document corpora → list; single long document/codebase → string, possibly pre-split by the harness into logical chunks like files).
2. **`llm_query(prompt: str) -> str`** — a function that calls a sub-LLM (same or possibly cheaper/smaller model) on an arbitrary string prompt constructed by code, and returns its text response. This is a **flat, single-shot** sub-call — not itself a full RLM loop. Used for straightforward sub-tasks: summarize a chunk, extract fields, classify, answer a question about a chunk.
   - Context budget for `llm_query`: the paper uses "~500K chars" for a large sub-model (GPT-5 class) and "~100K chars (~32K tokens)" when the root/sub model is itself a small model (e.g., Qwen3-8B). **[DESIGN CHOICE]**: make this configurable based on the sub-model's actual context window; instruct (in the system prompt) the LLM to batch aggressively rather than issuing many tiny calls (cost/latency control — see §3.3 and §6).
3. **`rlm_query(context, query) -> str`** *(only exposed when recursion depth > 1 is allowed)* — spawns a **full nested RLM loop** (its own REPL, its own sub-calls, its own iterative code execution) to answer a complex query over a given sub-context, then returns the final string answer to the parent's REPL as a normal return value. Use this when a sub-task itself needs chunking/aggregation/multi-step reasoning (i.e., recursion beyond one level). If the maximum configured recursion depth has been reached, `rlm_query` **must silently fall back to behaving like `llm_query`** rather than recursing further (to guarantee termination and cost bounds).
4. **`print()`** support — the standard way the model observes intermediate results. Critically, **stdout is truncated** before being surfaced back to the root LLM's own context (only a short prefix + length, i.e. treated the same way as the `Metadata(stdout)` step in Algorithm 1). This forces the LLM to route serious analysis through `llm_query`/`rlm_query` rather than trying to eyeball huge printed dumps itself.
5. A way to set the **final answer**, terminating the loop (see §3.4).

### 3.2 Execution loop mechanics (per turn)

1. Send the root LLM its running history `hist` (system prompt + prior turns of "code I wrote" + "truncated output metadata"). **The raw `context` content is never placed into `hist`.**
2. The LLM responds with a code block (the paper's harness wraps this in triple backticks with a `repl` language tag, e.g. ` ```repl ... ``` `). **[DESIGN CHOICE]**: parsing convention — use a distinct fenced-code-block tag (e.g. `repl`) rather than generic `python`, so the harness can unambiguously detect "this block should be executed" vs. incidental example code the model might write in prose.
3. Execute that code against the **persistent kernel state** (variables from prior turns remain available — this is not a stateless "run this snippet" call; it behaves like a Jupyter cell in a long-running kernel).
4. Capture stdout/stderr from execution.
5. Truncate stdout/stderr to a short prefix + total length before appending to `hist` (never dump full output back into the root LLM's context).
6. Check whether the model has signaled a final answer (`FINAL(...)` / `FINAL_VAR(...)` — see below). If so, stop and return. Otherwise, continue the loop.
7. **Safety valve**: enforce a maximum number of iterations/turns per RLM invocation (and per recursion depth) to guarantee termination even if the model never emits a final answer. On exceeding this cap, either force a best-effort answer from whatever is in scope, or return an explicit failure/timeout signal — **[DESIGN CHOICE]**, but must not hang forever.

### 3.3 Recursion depth control

- The system supports a configurable **max recursion depth** (paper experiments primarily use `depth=0` [no sub-calls, REPL only], `depth=1` [one level of `llm_query`/sub-calls], and briefly explores deeper recursion via `rlm_query`).
- At `depth=0`: no `llm_query`/`rlm_query` exposed at all — the model must solve everything with plain REPL code (string processing, regex, etc.) plus its own reasoning. Useful as an ablation and as a cheap fallback mode.
- At `depth=1`: `llm_query` is exposed (flat sub-calls only, no further nested RLM loops).
- At `depth>1`: `rlm_query` is additionally exposed, which spawns a nested full RLM loop; `rlm_query` must check current depth against the configured max and gracefully degrade to a flat `llm_query` at the depth ceiling.
- **Important cost/perf finding to replicate in design**: naive implementations run all LLM sub-calls **blocking/sequentially**, which is slow — the paper explicitly flags this as a known limitation and suggests **asynchronous sub-calls and sandboxed REPLs** as future work to reduce latency/cost. **[DESIGN CHOICE, recommended]**: implement `llm_query`/`rlm_query` so they *can* be batched/parallelized (e.g., accept a list of prompts, or let the model issue many calls that the harness executes concurrently) — this is explicitly called out as valuable in the LongCoT-mini experiment (`llm_batch`, see §5.3) and as a stated limitation of the base implementation.

### 3.4 Final-answer contract

The model must signal completion using one of exactly two mechanisms (do not allow free-form termination):

- **`FINAL(<literal answer>)`** — provide the final answer directly as a literal value/string.
- **`FINAL_VAR(<variable_name>)`** — return the value currently bound to a named variable in the REPL as the final output (this is how arbitrarily long answers, built up over many turns/buffers, get returned without ever having to be retyped by the LLM in one generation).

Hard rules to enforce in the harness (from the paper's system prompt language, worth encoding as validation, not just instruction):
- These tags must **only** appear when the model is truly done — not as a stated *intention* ("I will now output FINAL...").
- When emitting `FINAL`/`FINAL_VAR`, the model must write **nothing else** in that message except the final-answer tag itself (no chit-chat mixed in) — this is stated as a strict requirement in the prompt.
- **Known brittleness (a real failure mode reported by the authors — build defenses for it):**
  - Models sometimes **mix up `FINAL(answer)` with `FINAL(variable_name)`** — i.e., pass a variable name as if it were a literal, or vice versa. In the authors' training-data pipeline this occurred in **16% of turns** (incorrect use of `FINAL` when they meant `FINAL_VAR`) and **13% of turns** (incorrectly treating a variable reference as a literal final answer via `FINAL_VAR` misuse). **[IMPLEMENTATION REQUIREMENT]**: add a programmatic post-processing/repair step that detects these confusions (e.g., if `FINAL("some_identifier_looking_string")` refers to an existing variable name, consider resolving it; if `FINAL_VAR(x)` where `x` isn't a defined variable but looks like literal text, consider treating it as literal) rather than relying purely on prompting.
  - Because distinguishing "next turn" vs. "final answer" is described as generally brittle for RLMs regardless of model, add guardrails: e.g., validate that `FINAL`/`FINAL_VAR` calls are the *only* content in the message; if a variable name passed to `FINAL_VAR` doesn't exist in REPL state, surface a REPL error back to the model instead of crashing/silently failing, so it can self-correct on the next turn.
- **Alternative harness variant (used for a different benchmark, LongCoT-mini, via a third-party harness "rlm-harness")**: instead of `FINAL`/`FINAL_VAR` tags, the environment can instead require the model to write its final answer to a designated file (e.g. `/task/answer.txt`) in an exact requested format, and that file — not any chat message content — is what gets scored/returned. **[DESIGN CHOICE]**: support a pluggable "final answer sink" abstraction (in-REPL variable vs. filesystem artifact) so the harness can adapt to different downstream scoring/consumption needs.

---

## 4. Root-Model Prompting — Reference System Prompts

The paper explicitly fixes **one task-agnostic system prompt per method**, reused across all evaluation tasks (no task-specific prompt engineering). Reproduce this structure faithfully; these are near-verbatim reconstructions from the paper's appendix (OCR'd from a PDF, so treat exact whitespace/formatting as approximate, but structure and content are accurate).

### 4.1 Base system prompt — RLM(depth=1), large frontier model (e.g. GPT-5-class)

```
You are tasked with answering a query with associated context. You can access, transform, and
analyze this context interactively in a REPL environment that can recursively query sub-LLMs,
which you are strongly encouraged to use as much as possible. You will be queried iteratively
until you provide a final answer.

Your context is a {context_type} with {context_total_length} total characters, and is broken up
into chunks of char lengths: {context_lengths}.

The REPL environment is initialized with:
1. A `context` variable that contains extremely important information about your query. You
   should check the content of the `context` variable to understand what you are working with.
   Make sure you look through it sufficiently as you answer your query.
2. A `llm_query` function that allows you to query an LLM (that can handle around 500K chars)
   inside your REPL environment.
3. The ability to use `print()` statements to view the output of your REPL code and continue
   your reasoning.

You will only be able to see truncated outputs from the REPL environment, so you should use the
query LLM function on variables you want to analyze. You will find this function especially
useful when you have to analyze the semantics of the context. Use these variables as buffers to
build up your final answer.

Make sure to explicitly look through the entire context in REPL before answering your query. An
example strategy is to first look at the context and figure out a chunking strategy, then break
up the context into smart chunks, and query an LLM per chunk with a particular question and save
the answers to a buffer, then query an LLM with all the buffers to produce your final answer.

You can use the REPL environment to help you understand your context, especially if it is huge.
Remember that your sub LLMs are powerful -- they can fit around 500K characters in their context
window, so don't be afraid to put a lot of context into them. For example, a viable strategy is
to feed 10 documents per sub-LLM query.

[... worked examples of chunk-then-aggregate code, regex-based section search with buffers,
   markdown-header-based chunking with per-section summarize-then-aggregate ...]

In the next step, we can return FINAL_VAR(final_answer).

IMPORTANT: When you are done with the iterative process, you MUST provide a final answer inside
a FINAL function when you have completed your task, NOT in code. Do not use these tags unless
you have completed your task. You have two options:
1. Use FINAL(your final answer here) to provide the answer directly
2. Use FINAL_VAR(variable_name) to return a variable you have created in the REPL environment as
   your final output

Note: If you are ready to provide a final answer, you cannot write anything other than the final
answer in the FINAL or FINAL_VAR tags.

Think step by step carefully, plan, and execute this plan immediately in your response -- do not
just say "I will do this" or "I will do that". Output to the REPL environment as much as
possible. Remember to explicitly answer the original query in your final answer.
```

### 4.2 Variant additions

- **For weaker / more sub-call-happy models (e.g. Qwen3-Coder-480B-A35B):** append a cost-control warning, otherwise the model tends to over-call (observed: thousands of sub-LM calls on basic tasks without this warning):
  ```
  IMPORTANT: Be very careful about using `llm_query` as it incurs high runtime costs. Always
  batch as much information as reasonably possible into each call (aim for around ~200K
  characters per call). For example, if you have 1000 lines of information to process, it's much
  better to split into chunks of 5 and call `llm_query` on each chunk (200 calls total) rather
  than making 1000 individual calls. Minimize the number of `llm_query` calls by batching related
  information together.
  ```

- **For depth > 1 (nested RLM recursion):** replace the single `llm_query` description with both functions, clarifying when to use which:
  ```
  2. A `llm_query(prompt)` function that allows you to query an LLM (that can handle around 500K
     chars) inside your REPL environment. Use this for straightforward sub-tasks like
     summarization, extraction, or answering a question about a chunk.
  3. An `rlm_query(context, query)` function for **complex sub-tasks** that benefit from
     iterative, multi-step reasoning. This spawns a full RLM_REPL loop (with its own REPL
     environment, sub-LLM calls, and iterative code execution) to analyze the given context and
     answer the query. Use this when a sub-task is too difficult for a single `llm_query` call —
     for example, when the sub-task itself requires chunking, aggregation, or multi-step
     analysis. Note: if the maximum recursion depth is reached, `rlm_query` automatically falls
     back to `llm_query`.
  ```

- **For small models with small context windows (e.g. Qwen3-8B, ~32K tokens):** shrink all size guidance proportionally and add explicit context-budget warnings:
  ```
  IMPORTANT: You have a total context window of approximately ~32k tokens. Be very careful about
  context length limits. The sub-LLMs you can query also have this same ~32k token limit, so you
  must be conservative with how much context you send in each call.
  ...
  2. A `llm_query` function that allows you to query an LLM (that can handle around ~100k chars,
     roughly 32k tokens) inside your REPL environment.
  ...
  Remember that your sub LLMs have a ~32k token limit (approximately ~24k characters) -- be
  careful not to exceed this. For example, a viable strategy is to feed 2-3 documents per sub-LLM
  query.

  IMPORTANT: Be very careful about using `llm_query` as it incurs high runtime costs. Always
  batch as much information as reasonably possible while staying within the ~32k token limit
  (aim for around ~10k-15k characters per call to be safe).
  ```
  Also reduce example preview slice sizes in prompt examples (e.g., `context[:1000]` instead of `context[:10000]`), and add `FINAL_VAR(final_answer)` as an explicit example line near the end for smaller/weaker models to anchor the correct termination pattern.

- **RLM without sub-calls (`depth=0`) system prompt:** identical framing, but drop all `llm_query`/`rlm_query` content and rely purely on REPL code (string ops, regex, buffers) to build the final answer:
  ```
  You are tasked with answering a query with associated context. You can access, transform, and
  analyze this context interactively in a REPL environment, which you are strongly encouraged to
  use as much as possible. You will be queried iteratively until you provide a final answer.
  ...
  The REPL environment is initialized with:
  1. A `context` variable ...
  2. The ability to use `print()` statements ...
  You will only be able to see truncated outputs from the REPL environment to not overflow the
  context window. Use these variables as buffers to build up your final answer.
  ...
  When you want to execute Python code in the REPL environment, wrap it in triple backticks with
  'repl' language identifier.
  ```
  This mode is a genuinely useful baseline/mode to implement — it still gets the core context-offloading benefit (handles arbitrarily long input) even without recursive sub-calls, and the paper finds it's sometimes *better* than sub-calling variants for information-sparse tasks (e.g., needle-in-haystack-like retrieval where regex/keyword search suffices) — see §5.

### 4.3 Prompt-engineering takeaways to encode as defaults
- Always tell the model the **shape of the context** up front (type, total length, per-chunk lengths) as constant-size metadata — never the content itself.
- Always give **1-3 worked code examples inline in the system prompt** showing: (a) peeking at a slice, (b) regex/keyword search with buffers, (c) chunk → per-chunk `llm_query` → aggregate `llm_query` pattern. This "one-shot-by-example-in-prompt" approach measurably helps even when the example is unrelated to the actual task at hand.
- Explicitly instruct the model to **execute immediately rather than narrate intentions** ("do not just say 'I will do this'").
- Explicitly instruct it to **exhaustively look through context before answering** — a documented failure mode is settling for an early guess without full coverage.

---

## 5. What the System Needs to Get Right (Behavioral / Empirical Findings)

These aren't just "nice to have" — they are findings that should shape default configuration and validation/eval design.

1. **The REPL/offloading mechanism alone (depth=0) is what buys unbounded context.** Even without any sub-calls, treating the prompt as an external variable already lets the system scale past the base model's context window and beat plain LLM calls and even some coding agents on long-context tasks.
2. **Recursive sub-calling (depth≥1) is what buys quality on *information-dense*, non-retrieval-style tasks** — i.e., tasks that require genuine per-item semantic transformation across the whole input (not just keyword lookup). On tasks solvable by keyword/regex heuristics, sub-calling adds cost without much benefit; on tasks requiring line-by-line/item-by-item semantic judgment aggregated across the whole input, sub-calling is necessary and depth>0 variants substantially outperform depth=0 and outperform other long-context/agent baselines (including production coding agents), sometimes by large margins.
3. **Task complexity, not just length, drives degradation.** Characterize test/benchmark tasks along how their required "work" scales with input length: roughly constant (classic needle-in-haystack — a fixed number of needles regardless of length), linear (aggregate a property across all items), or quadratic (compare/relate *pairs* of items across the whole input, e.g., "list all matching pairs" rather than "count matches" — the latter can often be solved with only linear-scan tricks like inclusion-exclusion, which is why a dedicated pairwise-reasoning benchmark had to be specifically constructed to force true quadratic engagement). Plain LLMs degrade fastest on quadratic-shaped tasks; RLMs degrade far more gracefully across all three shapes.
4. **First decomposition attempt matters a lot**, even though RLMs often can recover from an initially wrong decomposition strategy over subsequent turns. Weaker/less capable models produce more syntax errors in their generated REPL code, and these errors are especially costly at higher recursion depths because they propagate into (and can invalidate) whole subtrees of sub-calls. **[IMPLEMENTATION REQUIREMENT]**: make code-execution errors visible to the model as normal REPL stderr output (not fatal harness crashes) so it can retry/fix syntax on the next turn — never let a single bad code block kill the whole session.
5. **Cost behavior**: median-case RLM runs tend to be *cheaper* than a plain base-model call on the same task (because most of the "work" is offloaded/cheap sub-calls or simple code, not one giant expensive context-stuffed call), but *mean* cost is higher due to a tail of outlier trajectories where the RLM struggles/loops before finding an answer. Design for this: log/track cost distributions (not just averages), and enforce hard caps (max turns, max sub-calls, max total tokens/cost) per invocation to bound the tail.
6. **Runtime is dominated by sequential/blocking sub-calls in naive implementations.** If latency matters for your use case, implement asynchronous/concurrent sub-call execution (e.g., a `llm_batch(prompts: list[str]) -> list[str]` function that fires many sub-calls concurrently) rather than only a single-call-at-a-time `llm_query`. This is explicitly the recommended future-work direction in the paper and is also used in one of the paper's own harder-benchmark experiments (`llm_batch`, see §5.3 below) — treat it as a first-class primitive, not an afterthought.
7. **RLMs are also useful beyond raw long-context tasks — for long, compositional *reasoning*.** Given explicit "decomposition hints" appended to the system prompt (see §5.3), an RLM(depth=1) can use the REPL not just to chunk long text but to explicitly build and traverse a dependency graph of sub-problems (e.g., competition math, logic puzzles), solving nodes via sub-calls and assembling a verified final answer — substantially outperforming both the plain base model and the plain base model given the same hints without a REPL (the REPL/isolation mechanism, not just the hint text, is what makes decomposition actually executable).

### 5.1 The "well-placed sub-calls" example pattern (concrete strategies to seed into prompt/examples or into your own scaffolding docs)
- **Chunk → per-chunk `llm_query` → aggregate `llm_query`**: split `context` into N chunks, call `llm_query` once per chunk with the *same* extraction question, collect answers into a list buffer, then make one final `llm_query` that aggregates the buffer into the answer.
- **Keyword/regex pre-filter → targeted sub-call on hits only**: scan cheaply (in-REPL string ops/regex) for candidate relevant sections, then only spend `llm_query` calls on the sections that actually matched — cheaper than blindly sub-calling every chunk.
- **Structural chunking (e.g., markdown headers, file boundaries in a codebase, natural delimiters)**: split by structure rather than fixed-size windows when the input has known structure, summarize per-section, aggregate.
- **Memoized dict + layer-by-layer dependency resolution** (used for the hardest reasoning benchmark, LongCoT-mini): extract a DAG of self-contained sub-problems in one sub-call, then solve "ready" nodes (dependencies satisfied) layer by layer, verifying each answer (e.g., via independent re-querying or plausibility checks) before letting dependent nodes consume it, memoizing verified answers in a persistent dict across turns, and assembling the final answer purely by dict lookup at the end (no re-derivation). Root-level Python code should be limited to orchestration (dict lookups, formatting, verification checks) — if the root model catches itself writing solver/brute-force code directly, that's a sign it should be delegating to a sub-call instead.

### 5.2 Concrete example of the truncated-stdout mechanism in practice
A worked trace pattern from the paper: the root model runs a regex-based keyword scan across chunks (cheap, in-REPL, no sub-call), finds a promising chunk, then issues **one targeted `llm_query`** on just that chunk with a specific structured extraction question, stores the result in a named variable, and the harness echoes that variable's content back (since it was explicitly printed) — but a truly huge dump would still be truncated per the stdout-truncation rule. This illustrates the intended pattern: cheap symbolic filtering in Python, expensive semantic work delegated to sub-calls, and results captured to named variables rather than re-scanned by eye.

### 5.3 `llm_batch` primitive (from the harder reasoning benchmark's harness)
In the LongCoT-mini experiment the environment exposes **`llm_batch`** — a function to dispatch **multiple** sub-prompts in a single call (implying concurrent/parallel execution under the hood), explicitly encouraged over many small `llm_query` calls issued in a loop:
> "Prefer many small per-layer `llm_batch` calls over one monolithic prompt."
> "Every turn, dispatch ALL ready nodes (deps satisfied) in ONE `llm_batch` in parallel."

**[IMPLEMENTATION REQUIREMENT]**: expose both `llm_query` (single prompt → single string) and `llm_batch` (list of prompts → list of strings, executed concurrently) as REPL-available functions. This directly supports the async/parallel-sub-call architecture flagged as important in §3.3/§6.

Example "environment tips" block used to steer decomposition behavior on hard reasoning tasks (append-able to the system prompt as an optional module, useful as a reference for building a "hint injection" feature):
```
<env_tips>
Orchestrate; don't solve. These problems drift on a single chain of thought (lost partials,
compounding sign errors) - "just think harder in the REPL" scores ~0%.
Your sub-agent (`llm_batch`) is a genius-level reasoner that can crack any individual
sub-problem given a clear, self-contained prompt. Trust it; don't write solver code for it.
Your job: (1) decompose into self-contained "nodes", (2) delegate all reasoning to `llm_batch`,
(3) memoize answers in a dict across turns, (4) verify each answer before any child consumes it,
(5) inline verified parent values verbatim into child prompts, (6) assemble the final answer by
dict lookup only.
Workflow:
- Turn 1: dispatch ONE `llm_batch` asking a sub-LM to extract the problem's structure as a DAG of
  self-contained nodes (id, verbatim question, deps, final-assembly recipe, cycle list). Do not
  solve anything yet.
- Then solve layer by layer: every turn, dispatch ALL ready nodes (deps satisfied) in ONE
  `llm_batch` in parallel. Each sub-prompt is self-contained - copy the node question verbatim,
  inline every parent's verified value verbatim, ask for only the final value.
- Memoize verified answers in a dict that persists across turns. If it is not in the dict, it
  does not exist - do not trust variables from earlier turns, numbers in your own thinking, or
  pasted values.
- Verify each answer before any child consumes it: independent second-opinion re-dispatch (accept
  only if both agree) or plausibility check (sign/range/units/shape expected downstream). On
  failure, re-dispatch just that node with the failure reason. Never propagate an unverified value.
- Cycles: seed the cycle node with a candidate, run downstream, check the cycle constraint; use
  `llm_batch` (not hand computation) to propose the next candidate given the previous miss.
- Assemble the final answer by dict lookup only - no recomputation unless verifying a node answer.
You do NO math yourself. If you catch yourself writing Python that enumerates, solves, simulates,
brute-forces, or picks among candidates (vs. verifying one), STOP and hand it to `llm_batch`.
Root compute = dict lookup, string formatting, correctness checks.
</env_tips>
```
Note: this alternate harness variant also uses a **file-based final-answer contract** (write the answer to `/task/answer.txt`, ignore assistant-message content for scoring) rather than `FINAL`/`FINAL_VAR` — see §3.4's note on pluggable final-answer sinks.

---

## 6. Architecture / Component Checklist for Implementation

Build the system as these discrete, testable components:

1. **Root Loop Controller** — implements Algorithm 1: manages `hist`, calls `LLM_M`, dispatches code to the REPL, appends truncated metadata, checks for `Final`, enforces max-turn/max-cost/max-time caps, returns the result.
2. **REPL/Kernel Backend** — a persistent, stateful Python execution environment (sandboxed — treat this as arbitrary/untrusted code execution and isolate it, e.g. subprocess/container/sandbox per session). Must support:
   - Persistent variable namespace across turns within one RLM invocation.
   - Injected variables/functions at init: `context`, `llm_query`, `llm_batch`, `rlm_query` (depth-gated), print capture.
   - Structured capture of stdout/stderr and exceptions (exceptions surfaced as REPL output, not fatal crashes).
3. **Metadata Summarizer** — turns full stdout/state into the constant-size (or bounded-size) metadata actually appended to `hist` (short prefix + length, at minimum). This is the mechanism that prevents context creep.
4. **Sub-call Layer** —
   - `llm_query(prompt) -> str`: single flat LLM call, no REPL, config-bounded max input chars per the active model's context budget.
   - `llm_batch(prompts: list[str]) -> list[str]`: concurrent/parallel dispatch of multiple flat sub-calls (recommended even though not in every variant of the paper's harness — directly addresses the paper's stated performance limitation).
   - `rlm_query(context, query) -> str`: spawns a nested Root Loop Controller instance (recursion), depth-gated with automatic fallback to `llm_query` at max depth.
5. **Final-Answer Resolver** — parses `FINAL(...)` / `FINAL_VAR(...)` (or an alternate configured sink, e.g. file-based), validates the tag is the sole content of the terminal message, resolves `FINAL_VAR` references against REPL state, and includes defensive repair logic for the known `FINAL`/`FINAL_VAR` confusion failure mode (§3.4).
6. **Prompt Template Engine** — renders the correct system prompt variant based on: (a) recursion depth allowed, (b) base model's context budget / sub-model context budget, (c) whether sub-calls are enabled at all (depth=0 mode), (d) optional injected `<env_tips>`-style decomposition hints for hard reasoning tasks. Keep prompts task-agnostic by default (per the paper's methodology) — task-specific hints should be an explicit opt-in feature, not baked in.
7. **Depth & Cost/Turn Governor** — global config for: max recursion depth, max turns per level, max total sub-calls, max total cost/tokens, per-call timeout, overall wall-clock timeout. Must guarantee termination even under model misbehavior (e.g., a model that never emits `FINAL`).
8. **Telemetry/Tracing** — since RLM trajectories can be long and deeply nested, structured logging of: each turn's code, execution time, stdout, each sub-call (with cost/tokens/model used), and final aggregate cost/latency per invocation is valuable both for debugging and because the paper's own evaluation methodology relies on exactly this kind of per-call cost/latency accounting (see the worked trace examples with explicit per-call cost annotations like "$0.001682, 1,605 tokens, gpt-5-mini").
9. **(Optional) Baselines for comparison/testing**: implement Algorithm 2 (ReAct + compaction) and a plain direct-LLM-call baseline alongside the RLM, since the paper's own evaluation methodology is fundamentally comparative (RLM vs. direct call vs. compaction vs. retrieval-tool-agent vs. code-agent-with-subcalls vs. code-agent-without-subcalls). Even if not building a full benchmark suite, having these as togglable modes is useful for regression-testing "is the RLM actually helping on this task."

---

## 7. Known Limitations / Things Explicitly NOT Solved by the Paper (don't over-promise these in your implementation)

- **No robust async implementation was actually benchmarked** — the paper's own reported numbers use blocking/sequential sub-calls; async is future work. If you implement async (recommended), treat correctness/ordering of interleaved REPL state updates carefully, since concurrent sub-calls don't mutate REPL state directly (they're pure functions returning strings) but you still need to make sure results are consistently attributed.
- **No standard guardrail mechanism for RLMs is established** — the paper explicitly flags that "the best mechanisms for implementing guardrails for RLMs remain highly underexplored," and separately warns that recursive scaffolds like this can lead to "exploding sub-call costs" if unbounded. Build your own cost/depth/turn governors (§6.7) rather than assuming the paper prescribes a specific guardrail design — there isn't one yet.
- **Distinguishing "final answer" vs. "next turn" is described as brittle in general**, not just for the specific models tested — don't assume any fixed prompt wording fully solves this; build the defensive parsing/repair logic regardless of which base model you use.
- **The recursion/training angle (RLM-Qwen3-8B) is a separate, optional extension**, not required for a working RLM system: the paper shows that a small model *fine-tuned* on distilled RLM trajectories from a larger model improves substantially (median +28.3% across evaluated tasks from just ~1,000 training samples from unrelated domains), which suggests RLM behavior is a learnable "skill" and not just an artifact of prompting a huge frontier model — but this is a research extension (post-training / distillation pipeline), not part of the core inference-time system, and should be treated as an optional Phase 2 rather than a requirement for an MVP RLM implementation. If pursued: the recipe was (1) sample many RLM trajectories from a strong model on a reasoning/long-context benchmark, (2) filter out zero-scoring/degenerate (single-turn) trajectories, (3) split each root-model turn into an individual SFT (input=history-so-far, output=that turn's generation) sample, (4) drop turns exceeding the target small model's context budget, (5) apply a programmatic correction pass fixing the known `FINAL`/`FINAL_VAR` confusion errors in the collected data before training, (6) standard SFT fine-tuning (batch size 64, 300 steps in the paper's setup).

---

## 8. Minimal MVP Scope Recommendation

For a first working implementation, prioritize in this order:

1. Root Loop Controller + REPL backend + `context` variable injection + truncated-stdout metadata mechanism (this alone, at depth=0, already delivers "process input far larger than the model's context window").
2. `FINAL` / `FINAL_VAR` parsing with defensive repair logic and hard turn/time caps.
3. `llm_query` as depth=1 sub-call primitive, with the depth-appropriate system prompt (§4.1/§4.2).
4. `llm_batch` for concurrent sub-calls (directly addresses the paper's flagged performance bottleneck; relatively cheap to add once `llm_query` exists).
5. `rlm_query` for depth>1 nested recursion with depth-ceiling fallback.
6. Telemetry (per-turn + per-sub-call cost/latency logging) — needed for any real evaluation or tuning work later.
7. (Optional/Phase 2) Baseline modes (plain LLM call, Algorithm-2-style compaction agent) for comparative testing; decomposition-hint injection feature (§5.3) for hard reasoning tasks; distillation/fine-tuning pipeline for a natively recursive small model.

---

## 9. Quick Glossary

| Term | Meaning |
|---|---|
| `M` | The base neural LLM being wrapped (root model, and also used for sub-calls unless a different sub-model is configured). |
| `P` | The (arbitrarily long) input prompt/context string being processed. |
| `K` | `M`'s maximum context window size. |
| `E` | The persistent external environment (REPL) that holds `P` and intermediate state. |
| `hist` | The root LLM's own running context — code + truncated output metadata only, never raw `P`. |
| `context rot` | Degradation of LLM output quality as input length increases, worse for more complex tasks. |
| `depth` | How many levels of recursive RLM nesting are permitted (`0` = REPL only, no sub-calls; `1` = flat sub-calls via `llm_query`; `>1` = nested RLM sub-calls via `rlm_query`). |
| `FINAL(x)` | Terminates the loop, returning literal value `x` as the answer. |
| `FINAL_VAR(name)` | Terminates the loop, returning the REPL variable `name`'s current value as the answer. |
| `llm_query` | Sub-call primitive: one prompt in, one string out, no REPL of its own. |
| `llm_batch` | Concurrent variant: list of prompts in, list of strings out. |
| `rlm_query` | Recursive sub-call primitive: spawns a full nested RLM loop over a given sub-context/query. |
| S-NIAH / OOLONG / OOLONG-Pairs | Benchmarks used in the paper representing roughly constant / linear / quadratic task complexity scaling with input length, respectively — useful reference shapes for your own test-task design. |

---

## 10. Suggested Prompts to Give a Coding Agent Using This Document

- "Using RLM_CONTEXT.md, implement the Root Loop Controller and REPL backend (§2, §3, §6.1–6.3) in Python, with `depth=0` support only, and a mock LLM for testing the loop/termination logic."
- "Add `llm_query` and `llm_batch` sub-call primitives per §3.1/§6.4/§5.3, wired to \[OpenAI/Anthropic/etc.\] API, with the depth-appropriate system prompt from §4."
- "Add `rlm_query` recursive sub-call support per §3.3/§6.4, with depth-ceiling fallback to `llm_query`."
- "Implement the FINAL/FINAL_VAR parser and repair logic per §3.4, including tests for the documented confusion failure modes."
- "Add telemetry per §6.8 capturing per-turn code, execution time, and per-sub-call cost/token/model metadata."
