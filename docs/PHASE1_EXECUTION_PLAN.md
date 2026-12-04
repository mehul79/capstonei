# Phase 1 Execution Plan — Failed-Block State Salvage

> Companion to `RLM_PRUNING_ROADMAP.md`. This is the concrete execution spec for
> Phase 1, grounded in the **actual fork code** at `capstonei/rlm/` (v0.1.3,
> branch `claude/rlm-v3-pruning-discussion-ls74hv`, editable-installed into
> `venv`). Phase 0.1 telemetry (duplicate-sub-call counter + cached-token
> accounting) is already implemented and verified — Phase 1 builds on it.

---

## 1. What the bug is (verified in code)

**File:** `rlm/environments/local_repl.py`, method `execute_code` (lines ~547–585).

The model's code runs against a merged namespace:

```python
with self._capture_output() as (stdout_buf, stderr_buf), self._temp_cwd():
    try:
        combined = {**self.globals, **self.locals}
        exec(code, combined, combined)
        # copy new vars back into self.locals  <-- SUCCESS PATH ONLY
        for key, value in combined.items():
            if key not in self.globals and not key.startswith("_"):
                self.locals[key] = value
        self._restore_scaffold()
        stdout = stdout_buf.getvalue()
        stderr = stderr_buf.getvalue()
    except Exception as e:
        stdout = stdout_buf.getvalue()
        stderr = stderr_buf.getvalue() + f"\n{type(e).__name__}: {e}"
        # <-- NOTHING copied back; all pre-exception assignments lost
```

`exec(code, combined, combined)` mutates `combined` **in place**, so every
variable the model assigned *before* the line that raised is still sitting in
`combined`. But the locals-sync loop only runs on the success path. So if the
model writes a loop like:

```python
results = []
for i, chunk in enumerate(chunks):        # 1000 chunks
    results.append(llm_query(f"label: {chunk}"))   # each costs an API call
# ... item 950 raises (bad chunk, transient error, whatever)
```

then `results` (holding 950 paid-for `llm_query` answers) is **discarded**. The
model sees only the traceback, has no `results` variable, and its only recourse
is to re-run the whole loop — re-paying for ~950 identical sub-calls.

This is the paper's cost-tail dynamic (finding #4): errors are "especially costly
at higher recursion depths because they propagate into whole subtrees of
sub-calls." Weaker sub-models raise more, so the waste concentrates exactly where
cost already hurts.

## 2. The fix

In the `except` branch, do the **same** locals-salvage the success path does,
then restore the scaffold, and tell the model its partial work survived:

```python
    except Exception as e:
        # `combined` is mutated in place by exec, so variables assigned before
        # the exception are present — salvage them instead of discarding
        # paid-for work (e.g. sub-call results from a loop that raised late).
        for key, value in combined.items():
            if key not in self.globals and not key.startswith("_"):
                self.locals[key] = value
        self._restore_scaffold()
        stdout = stdout_buf.getvalue()
        stderr = (
            stderr_buf.getvalue()
            + f"\n{type(e).__name__}: {e}"
            + "\n(variables assigned before the error were preserved)"
        )
```

**Why `_restore_scaffold()` too:** the success path calls it so that model
overwrites of reserved names (`context = ...`, `llm_query = ...`) don't persist
and the `answer` sentinel dict is re-wrapped. A failed block can have shadowed
those names just as easily, so the except path needs the same restoration or the
next block runs against a corrupted scaffold.

**Scope:** `LocalREPL` only, for now. The roadmap flags `ipython_repl.py` and
`docker_repl.py` as possibly having the same pattern — but IPython cell semantics
may already persist state, so those are a **separate follow-up**, verified with
their own test rather than assumed. Do not touch them in this phase.

## 3. Tests

Add to `rlm/tests/repl/test_local_repl.py` (existing file, currently one test).
No fixtures/mocks framework — `LocalREPL()` instantiates standalone, and the
existing test calls `execute_code` directly.

**Test 3a — partial state survives an exception:**
```python
def test_failed_block_preserves_prior_assignments():
    repl = LocalREPL()
    result = repl.execute_code("a = 1\nb = 2\nraise ValueError('boom at item 3')\nc = 3")
    # assignments before the raise survive
    assert repl.locals["a"] == 1
    assert repl.locals["b"] == 2
    # the line after the raise never ran
    assert "c" not in repl.locals
    # error still surfaced to the model, plus the salvage note
    assert "ValueError" in result.stderr
    assert "boom at item 3" in result.stderr
    assert "preserved" in result.stderr
    # REPL still usable afterwards (scaffold intact)
    follow = repl.execute_code("d = a + b")
    assert follow.stderr == ""
    assert repl.locals["d"] == 3
    repl.cleanup()
```

**Test 3b — scaffold restored even if the failing block shadowed it:**
```python
def test_failed_block_restores_shadowed_scaffold():
    repl = LocalREPL()
    # shadow a reserved name, then raise
    repl.execute_code("context = 'clobbered'\nraise RuntimeError('x')")
    # scaffold name restored despite the failure
    assert repl.locals.get("context") != "clobbered"
    # llm_query still callable (a plain follow-up block runs cleanly)
    follow = repl.execute_code("z = 5")
    assert follow.stderr == ""
    repl.cleanup()
```

Run: `cd rlm && ../venv/Scripts/python.exe -m pytest tests/repl/test_local_repl.py -v`
(the existing `test_persistent_execution` must still pass). Then run the touched
suite for regressions: `pytest tests/repl -q`.

## 4. Measurement (adapted — we're reusing Oolong, not building synthetic tasks)

The generic roadmap measured this with a synthetic `retry-stress` generator. We
decided to **skip Phase 0's synthetic benchmark suite** and reuse the existing
Oolong-synth benchmark (your RLM notebook). That changes how we observe the win:

**Primary signal — the new Phase 0.1 telemetry on real runs.** Run the RLM
benchmark (GPT-5 root + GPT-5-mini sub-calls, 64k context) twice: once on the
pre-fix baseline, once with the salvage fix. Compare per-task:
- `usage_summary.duplicate_subcalls` — salvage should reduce the loop re-runs
  that generate byte-identical repeat sub-calls, so this should drop on any task
  that hit a mid-loop failure.
- total sub-call count / `total_calls` and `total_cost_usd` — lower at equal
  accuracy on affected tasks.
- accuracy (`is_correct`) — must not regress on any task.

**Honest caveat to write down:** Oolong at 64k may simply not trigger many
mid-loop exceptions, in which case the fix shows little effect *on this
benchmark* — that's a real (null-ish) result, not a failure of the fix. The bug
is real and the fix is correct regardless; the benchmark just may not stress it.
If we want to *prove* the mechanism, the cheapest way is a targeted integration
test that injects a failing sub-call mid-loop (a fake `llm_query` that raises on
the Nth call) and asserts the second run reuses salvaged state — this is
deterministic and doesn't need the full benchmark or API spend.

## 5. Gate (ship / no-ship)

Ship the fix if:
- Both unit tests pass and the existing `test_persistent_execution` still passes.
- No accuracy regression on the Oolong RLM run vs. baseline (within noise).
- `duplicate_subcalls` and/or total sub-call count is **≤ baseline** on every
  task (the fix can only remove re-run waste; it must never add calls).

This is the roadmap's "uncontroversial" phase — it recovers work already paid
for and introduces no new default behavior. The only risk is the scaffold-restore
edge case, which test 3b covers.

## 6. Step-by-step checklist

1. [x] Apply the `except`-branch edit in `rlm/environments/local_repl.py`.
2. [x] Add tests 3a and 3b to `rlm/tests/repl/test_local_repl.py`.
       (3b needed `repl.load_context(...)` first — `_restore_scaffold` only
       restores `context` when a `context_0` backup exists, so a bare REPL has
       nothing to restore. Same behavior as the success path.)
3. [x] `pytest tests/repl -v` → all green (59 passed: 3 new + 56 existing).
4. [x] Added `test_salvaged_results_reused_after_midloop_failure` — injected
       failure on the 8th sub-call; second block resumes from item 7 and total
       call count is 11 (10 successful + 1 failed), not 17+.
5. [ ] Re-run the Oolong RLM benchmark with fix vs. baseline; diff the Phase 0.1
       telemetry (`duplicate_subcalls`, sub-call count, cost) and accuracy.
6. [ ] Record the before/after numbers in this doc's results section (below).
7. [ ] Decide ship/no-ship against the §5 gate.

## 7. Results (to fill in after runs)

| Metric | Baseline (no fix) | +Salvage | Δ |
|---|---|---|---|
| Accuracy (mean is_correct) | | | |
| Total sub-calls (sum) | | | |
| `duplicate_subcalls` (sum) | | | |
| Total cost (USD) | | | |
| P90 cost per task | | | |

**Step 5 is still blocked**: no baseline (unpatched) Oolong run exists —
`oolong_benchmark/results/synth/` only has `nb3-rlm-pruned-fork` (fork,
patched, 7/50 rows) and `gpt-5-direct-openrouter-65536` (direct LLM, not
RLM, no comparable fields). Producing the baseline requires running
`nb2_rlm_base_pypi.ipynb` against the PyPI `rlms` package, which costs new
API spend — not done here per standing no-autonomous-spend policy.

**Qualitative evidence in lieu of the full re-run** (log-mined from the
existing `nb3-rlm-pruned-fork` run via
`oolong_benchmark/oolong_eval_code/src/eval/analyze_repl_salvage.py`,
read-only, no new API calls):

Of 7 completed tasks, the salvage message fired in 3 logs. One
(`rlm_2026-07-04_19-01-11_a7ec45e1.jsonl`) crashed twice on a cheap,
sub-call-free task — mechanically confirms the fix but no cost to save.
The other two are directly comparable:

| Log | task_key | Crash | Next turn | sub_call_count | cost | score |
|---|---|---|---|---|---|---|
| `..._ecf9cf1e.jsonl` | `17000208\|8\|5f31bc6a` | `AttributeError` mid-`llm_query_batched` loop | **reused** salvaged `results`/`classifications` (pure inspection, no new sub-calls) | 26 | $0.293 | 0 (hit max_iterations without a clean `FINAL`) |
| `..._b0385a38.jsonl` | `17000209\|8\|40300288` | `IndexError` from an empty-list parsing bug | **recomputed anyway** — rebuilt `chunks` with a different chunk size and re-called `llm_query_batched` from scratch | 36 | $0.510 | 1 |

Takeaways:
- The salvage mechanism itself works as designed (`ecf9cf1e` case: state
  survived the crash and the model used it instead of re-querying).
- The fix is necessary-but-not-sufficient: it only pays off when the
  model's next turn actually exploits the salvaged variables. In
  `b0385a38` the crash's root cause was a logic bug (not a transient
  failure), so the model chose to rebuild rather than resume — resuming
  wouldn't have fixed the underlying bug either, so this isn't a fix
  failure, just a case where salvage had nothing useful to offer.
- `duplicate_subcalls` was 0 in **both** rows above, for two different
  reasons: in `ecf9cf1e` no new sub-calls were made at all (nothing to
  duplicate — this is actually the *good* outcome the fix aims for); in
  `b0385a38` the resent prompts used different chunk boundaries than the
  original, so they're not byte-identical strings and don't hit the
  `(model, prompt)` dedup key in `record_subcall`
  (`rlm/rlm/core/lm_handler.py:72,113,189-199`). Confirmed `record_subcall`
  is correctly wired into both the single and batched request paths and is
  scoped per-`RLM.completion()` call (not per-iteration), so it's not a
  bug — it's just the wrong signal for "recomputed with a variant prompt."
  `sub_call_count`/`total_cost_usd` are the metrics that actually show the
  `b0385a38` recompute cost (36 calls, $0.51, vs. no crash cases running
  ~20 calls / ~$0.25-0.48 in this batch).

---

## Notes / open setup items (not blocking the code fix)

- **RLM benchmark notebook must be reconstructed.** The RLM harness notebook
  (`benchmark_with_gpt_mini_OOLONG_report_aligned.ipynb`) is deleted from the
  working tree — it only exists in git history at commit `dcd1231` (99MB, full
  outputs). Before step 5 we need a clean copy: strip the cell outputs and the
  hardcoded API key, and extend its `TaskResult` / `extract_metrics_from_result`
  to capture the new `cached_input_tokens` and `duplicate_subcalls` fields.
- **Baseline is v0.1.2, fork is v0.1.3.** Your existing RLM numbers were produced
  on the site-packages v0.1.2. The fork (now the installed `rlm`) is v0.1.3 and
  the files differ. The frozen baseline for all pruning comparisons should be
  re-run on the fork so the control matches — telemetry additions are
  non-behavioral, so v0.1.3 == v0.1.3+telemetry for the model's behavior.
- **Exposed API key.** `sk-or-v1-REDACTED…` is live in git history (commit
  `dcd1231`); rotate it if `mehul79/capstonei` is or will be pushed anywhere.
