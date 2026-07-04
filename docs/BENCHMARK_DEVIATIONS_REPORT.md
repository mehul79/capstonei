# Benchmark Deviations Report — from `oolong_trec_coarse_gpt5_with_logging.ipynb` to the three-notebook harness

Companion to `docs/THREE_NOTEBOOK_BENCHMARK_PLAN.md`. That doc is the execution plan; this
doc is the retrospective — what was wrong with the previous baseline notebook, how each issue
was found, and how the fix landed in the new notebooks:

- `oolong_benchmark/notebooks/nb1_direct_gpt5_hf_validation.ipynb`
- `oolong_benchmark/notebooks/nb2_rlm_base_pypi.ipynb`
- `oolong_benchmark/notebooks/nb3_rlm_pruned_fork.ipynb`

All three notebooks were **written but not executed** — no API calls have been made against
these files. Running them (installing the PyPI venv, registering kernels, executing cells) is
a separate step the user controls explicitly.

## Deviations found in the old notebook, and how each was fixed

| # | Deviation in `oolong_trec_coarse_gpt5_with_logging.ipynb` | How it was found | Fix in the new notebooks |
|---|---|---|---|
| 1 | Missing system preamble: sent only the context window as the system message, dropping the `"You are a helpful assistant."` block the repo's own `eval_script_batched.py` sends. | Diffed the notebook's `build_messages` against `eval_script_batched.py:142-161`. | `build_messages` in nb1 now sends two system content blocks — the preamble, then the context — exactly matching the repo script. |
| 2 | Reasoning effort left at OpenRouter's undocumented default for GPT-5. | Inspected the notebook's `call_model`; no `reasoning`/`extra_body` param present. | All three notebooks pin `REASONING_EFFORT = 'medium'` via `extra_body={'reasoning': {'effort': ...}}` (root model) and the RLM notebooks apply the same through `sampling_args`/`sub_sampling_args` for both root and sub-model. **This is a deliberate deviation from the paper**, not a fidelity fix — see item 8. |
| 3 | Transient errors (e.g. a JSON-decode blip from OpenRouter) were caught once and permanently written as `score: 0`; resuming skipped that task forever. Observed directly in the captured run: task `16000302` failed with `Expecting value: line 531 column 1` and was frozen at 0 until a lucky second manual run. | Read the notebook's captured output cell-by-cell; found the exception log line and the `except`-writes-error-row structure with no retry. | `call_model_with_retries` / `run_rlm_with_retries` wrap the call in a 3-attempt exponential backoff (5s/15s/45s). Only after all 3 attempts fail is an error row written. Resume additionally re-attempts any previously-failed row (see item 4), so a row is never permanently stuck at 0 from a transient blip. |
| 4 | Resume logic skipped any `id` already present in `full_output.jsonl`, including rows that had failed — so a resumed run after a transient error would never retry that task. | Same code read as #3; resume filter used `row['id']` with no check on `row['error']`. | Resume in all three notebooks only adds a row's key to `completed_keys` when `row.get('error') is None`. Failed rows are excluded from the skip-set and get retried on the next run. |
| 5 | Resume/dedup keyed on the raw `id` field, which is **not unique**: the actual local data run showed 7 of 50 tasks sharing an `id` with a different sibling question (`16000225`, `16000265`, `16000276`, `16000302`, `16000317`, `16000341`, `16000347` each appeared twice). A resumed run would silently drop one twin once the other completed. | Loaded the local subsampled dataset directly and ran `Counter(ds['id'])` — confirmed 43 unique ids across 50 rows. | Introduced `task_key = f"{id}|{context_window_id}|{sha1(question)[:8]}"`, computed identically in all three notebooks and stored on every output row. Resume, dedup, and the loop all key on `task_key`, never on `id`. |
| 6 | Data source: the old notebook loaded a **locally regenerated** subsample (`subsampled_oolong_synth/validation`, 50 rows total across labels-with/without variants) rather than the dataset the paper actually released. Regenerating the pipeline produces different context windows and questions even with identical code, so results were not comparable to anyone else's numbers, including future re-runs of this repo's own pipeline. | Compared the notebook's `DATASET_PATH` (a local pipeline output directory) against what `eval_script_batched.py` actually loads (`load_dataset('oolongbench/oolong-synth')`). | All three notebooks now load `load_dataset('oolongbench/oolong-synth')` directly from the Hugging Face Hub — the paper's actual released data, not a local regeneration. |
| 7 | **Wrong HF split assumed.** Initial drafting of this plan assumed the "test" split and estimated "~130 tasks" — both unverified guesses. | Read the Oolong paper (arXiv:2511.02817) directly: §2.1/Table 1 show the 10 ICL datasets split into **2 validation datasets** (Spam, 2-label; **TREC-QC-coarse, 6-label**) and **8 test datasets**. §2.2: each dataset gets exactly **50 questions per context length** (2 context windows × 25 questions). Cross-checked arithmetically against the live HF split sizes: `validation`=1300 rows = 2×13 context-lengths×50; `test`=5200 rows = 8×13×50 — both exact matches. | All three notebooks load `load_dataset('oolongbench/oolong-synth')['validation']` (not `['test']`, which would return **zero** trec_coarse rows). Scope is `context_len in {65536, 131072}` — 50 tasks each, 100 total per notebook — not the invented ~130. Each notebook's data cell asserts/prints `context_len=X: 50 tasks [OK]` as a live check. |
| 8 | (Not a bug — a scope caveat the old notebook never stated.) Because trec_coarse is one of the paper's two **validation-only** datasets, it is never part of the 8 test datasets that produce the paper's published GPT-5 leaderboard number (70.75 avg on OOLONG-synth, Table 4). Any run on trec_coarse — old or new — was never going to reproduce that number. | Same paper read as #7. | Documented explicitly in each notebook's header markdown and in `docs/THREE_NOTEBOOK_BENCHMARK_PLAN.md`: these three notebooks compare **direct GPT-5 vs. RLM-base vs. RLM-pruned against each other**, not against the paper's headline number. |
| 9 | (Related scope note.) The paper's own GPT-5 headline runs used **default/unspecified reasoning routing** — §4.2 states "we do not explicitly specify a reasoning level for the remainder of the runs" after finding no consistent benefit from pinning effort past 64K context. Item #2's fix (pinning to `medium`) is therefore itself a deviation from the paper's methodology. | Same paper read as #7/#8. | Kept pinned to `medium` anyway, by explicit user decision — the reasoning here is cross-notebook comparability (RLM-base vs. RLM-pruned must not be confounded by different reasoning routing between runs), not paper fidelity. Documented as a deliberate trade-off in each notebook's header, not presented as a fidelity fix. |
| 10 | No output-format guard against the runaway 99MB notebook problem seen in a prior deleted RLM notebook (`benchmark_with_gpt_mini_OOLONG_report_aligned.ipynb`, recovered only from git history at `dcd1231`) — that notebook stored full RLM trajectory metadata per task. | Found while researching how to reconstruct an RLM notebook; the old file's size and content were inspected via `git show`. | nb2/nb3's `interpret_rlm_output` stores only scalar metrics (`total_cost_usd`, token counts, `sub_call_count`, `duplicate_subcalls`) — never the full `result.metadata` trajectory — keeping `full_output.jsonl` small regardless of run size. |
| 11 | No mechanism to distinguish which `rlm` package variant (PyPI vs. local fork) is actually active — a notebook run on the wrong kernel would silently produce fork-tainted "base" numbers or vice versa. | Identified while designing the PyPI-vs-fork control setup (`rlms` and the fork both install as the `rlm` import package and cannot coexist in one venv). | nb2/nb3 open with a **variant guard cell**: checks for the fork-only `UsageSummary.duplicate_subcalls` field via `dataclasses.fields`, asserts the expected variant (`pypi` vs. `fork`) and the expected file path (`site-packages` vs. the repo path), and fails loudly before any task runs if the wrong kernel is selected. |

## What was intentionally *not* changed

- Scoring stays exactly `synth_process_response` from
  `oolong_benchmark/oolong_eval_code/src/eval/eval_helpers.py`, imported unmodified via
  `sys.path` — this was never a deviation; the old notebook already used the repo's real
  scorer, and that's preserved.
- `USE_LABELS = False` (plain `context_window_text`, no gold labels in-context) — matches the
  paper's and the old notebook's default.

## Known limitation of this report

`docs/rlm_research_paper.pdf` has **not** been cross-checked against this implementation.
Poppler was installed to make PDF rendering possible, but per the user's direction this pass
went straight to building the notebooks rather than re-reading that paper. Everything above
is derived from the Oolong paper (arXiv:2511.02817) and the repo's own code only. If the RLM
paper specifies its own benchmarking protocol (task counts, sub-model choice, prompt
structure, etc.) that this harness should match, that check is still outstanding.

## Status

- Notebooks written, JSON-validated, **not executed** (no API calls made).
- Full runs (installing `venv_rlm_pypi`, registering Jupyter kernels, running the smoke tests
  and then the full 100-task runs per notebook) are deferred until the user explicitly asks
  for them — see `docs/THREE_NOTEBOOK_BENCHMARK_PLAN.md` §"Execution order" steps 1–7.
