# Three-Notebook Benchmark Restart (Direct GPT-5 / RLM-PyPI base / RLM-fork pruned)

## Context

All prior baselines are being discarded. The existing notebook
`oolong_benchmark/notebooks/oolong_trec_coarse_gpt5_with_logging.ipynb` is the structural
template (it already imports the repo's real scorer), but it has known deviations:
missing "You are a helpful assistant." system preamble, unpinned reasoning effort,
transient errors permanently scored 0, resume keyed on non-unique `id`, and local
validation data instead of the HF benchmark release.

Goal: three fresh notebooks, all sharing one corrected harness pattern and one task set —
**HF `oolongbench/oolong-synth` `validation` split, `dataset == 'trec_coarse'`, `context_len == 65536`**
(exactly 50 tasks — see "Corrected scope" below), reasoning effort pinned to **medium** everywhere:

1. **Direct GPT-5** — closest-possible replication of the paper's direct eval methodology (not its headline numbers — see caveat below).
2. **RLM base** — GPT-5 root + GPT-5-mini sub-calls using **PyPI `rlms==0.1.3`** (untouched upstream). This is the frozen control for all pruning comparisons.
3. **RLM pruned** — identical notebook, but running against the **local fork** (`pip install -e ./rlm`, v0.1.3 + telemetry + failed-block salvage).

Decided with user: trec_coarse@64k scope; reasoning=medium (deliberate deviation, see below); same HF slice for all three.

### Corrected scope (superseding the original "~130 tasks" estimate)

Verified against the Oolong paper (arXiv:2511.02817) text and arithmetic on the actual HF split sizes:

- **§2.1 + Table 1**: the paper splits its 10 ICL datasets into **two validation datasets**
  (Spam, 2-label; **TREC-QC-coarse, 6-label**) and **eight test datasets** (AGNews, App
  Reviews, Formality, IMDB, Negation, Yahoo, MultiNLI, Metaphors). trec_coarse is a
  **validation-only** task — it is never one of the 8 datasets that produce the paper's
  Table 4 leaderboard numbers.
- **§2.2**: "we sample two context windows per dataset, for a total of 50 questions per
  dataset... per context length." So trec_coarse@65536 has exactly **50 tasks** (2 context
  windows × 25 questions), not ~130.
- Confirmed arithmetically: HF `oolong-synth` split sizes are `validation`=1300 rows =
  2 datasets × 13 context lengths (1K→4M) × 50 questions, and `test`=5200 rows =
  8 datasets × 13 × 50 — both exact matches, so the split assignment above is not a guess.
- **Practical fix**: load `load_dataset('oolongbench/oolong-synth')['validation']`, not
  `['test']` — filtering `dataset=='trec_coarse'` against `['test']` returns zero rows.
- **Caveat to carry into all three notebooks**: because trec_coarse is validation-only,
  none of these results are comparable to the paper's published GPT-5 average (70.75 on
  OOLONG-synth) — that number aggregates only the 8 test datasets. These notebooks answer
  "direct vs. RLM-base vs. RLM-pruned on one task type," not "did we reproduce the paper."
- (Not independently verified: `docs/rlm_research_paper.pdf` could not be rendered in this
  environment — missing `pdftoppm`/poppler, not installable here. The 50-task correction
  above stands on the Oolong paper alone and doesn't depend on the RLM paper.)

### Reasoning effort — documented deliberate deviation

The paper (§4.2) ablated reasoning effort only for GPT-5-nano, found no consistent benefit
past 64K context, and states explicitly: *"we do not explicitly specify a reasoning level
for the remainder of the runs"* — i.e. the paper's own GPT-5 numbers used default/unspecified
routing, not a pinned level. Pinning to **medium** here is therefore a **deliberate deviation
from the paper**, decided with the user for a different reason: it guarantees identical
reasoning settings across all three notebooks so the RLM-base-vs-RLM-pruned comparison isn't
confounded by routing variance between runs. Document this rationale in each notebook's header
markdown cell — it is not a fidelity bug, it is a controllability trade-off made on purpose.

## Environment strategy (the venv question)

PyPI `rlms` and the local fork both distribute the same `rlm` import package → cannot
coexist in one venv. PyPI latest (0.1.3) == fork base version, so the control is clean.

- **Existing `venv`** — keeps the editable fork install (`pip show rlms` → Editable location `...\capstonei\rlm`). Used by notebooks 1 and 3. Register kernel: `venv\Scripts\python -m ipykernel install --user --name rlm-fork --display-name "Python (rlm fork)"`.
- **New `venv_rlm_pypi`** (repo root, gitignored) — `python -m venv venv_rlm_pypi`, then install `rlms==0.1.3 ipykernel datasets jsonlines python-dotenv tqdm` (openai comes with rlms). Register kernel `rlm-pypi` ("Python (rlm pypi 0.1.3)"). Used by notebook 2 only.
- Both RLM notebooks start with a **variant guard cell**: import `rlm`, print `rlm.__file__` + `importlib.metadata.version('rlms')`, and assert the expected variant — fork detected via `'duplicate_subcalls' in {f.name for f in dataclasses.fields(rlm.core.types.UsageSummary)}` (fork-only field); notebook 2 asserts it's absent + `site-packages` in path, notebook 3 asserts present + `Desktop\capstonei\rlm` in path. This makes running a notebook on the wrong kernel fail loudly.
- (Sanity step during implementation: `pip download rlms==0.1.3 --no-deps` to scratchpad and diff its `rlm/` against the fork to enumerate the actual behavioral deltas; record the summary in a markdown cell of notebook 3.)

## Shared harness pattern (all three notebooks)

Base: the template notebook's structure (root-resolve, config cell, data cell, adapters,
resume, run loop, summary). Scoring stays `synth_process_response` from
`oolong_benchmark/oolong_eval_code/src/eval/eval_helpers.py` via `sys.path` — unmodified.

Deviation fixes baked into all three:

1. **Data**: `load_dataset('oolongbench/oolong-synth')['validation']` (trec_coarse is a validation-split task per Corrected scope above — `['test']` would silently return 0 rows), filter `dataset=='trec_coarse'` and `context_len==65536`, `sort('context_window_id')`. Print row count (expect exactly 50) + duplicate-id count.
2. **Unique task key**: ids are non-unique → `task_key = f"{id}|{context_window_id}|{sha1(question)[:8]}"` stored in every result row; resume and dedup key on `task_key`, never `id`.
3. **Resume**: skip only rows with `error is None` — failed rows are re-attempted on the next run instead of being frozen at 0.
4. **Retries**: wrap the model call in a 3-attempt exponential-backoff loop (5s/15s/45s) for transient exceptions; only after 3 failures write an error row.
5. **Prompt parity** (notebook 1): system message = two text blocks `"You are a helpful assistant."` + context window text, user = question — exactly `eval_script_batched.py:142-161`. `USE_LABELS=False` → `context_window_text`.
6. **Reasoning pinned**: notebook 1 passes `extra_body={"reasoning": {"effort": "medium"}}` on the OpenRouter chat-completions call. RLM notebooks pass the equivalent through the fork/PyPI `RLM` sampling plumbing (`sampling_args` / `backend_kwargs` — verify at implementation time which one reaches the OpenRouter payload in 0.1.3; both variants must end up sending the same thing) for the **root** model; sub-model (gpt-5-mini) gets the same treatment via `sub_sampling_args`/other-backend kwargs.
7. Keys from `.env` (`OPENROUTER_API_KEY`) — never hardcoded; strip outputs before committing.

Result rows keep the template's fields (score, attempted_parse, latency, tokens, error, …)
plus `task_key`. Artifacts per run dir: `full_output.jsonl`, `run.log`, `overall.txt`
(drop the per-task `partial_output_*.jsonl` spam — full_output.jsonl is already appended per task).

Each notebook gets a `MAX_TASKS = None` config knob (set to 3 for smoke tests).

## Notebook specs

All under `oolong_benchmark/notebooks/`, results under `oolong_benchmark/results/synth/`:

| # | File | Kernel | Results dir |
|---|---|---|---|
| 1 | `nb1_direct_gpt5_hf_test.ipynb` | rlm-fork (any) | `results/synth/nb1-gpt5-direct-hf-64k/` |
| 2 | `nb2_rlm_base_pypi.ipynb` | **rlm-pypi** | `results/synth/nb2-rlm-base-pypi-64k/` |
| 3 | `nb3_rlm_pruned_fork.ipynb` | rlm-fork | `results/synth/nb3-rlm-pruned-fork-64k/` |

**Notebook 1** = corrected template, OpenRouter `openai/gpt-5`, direct chat completion.

**Notebooks 2 & 3** = byte-identical code except the config cell (results dir + `EXPECTED_VARIANT = 'pypi' | 'fork'` guard). Build nb2 first, copy to nb3, flip config. Per task:

```python
rlm_client = RLM(
    backend='openrouter',
    backend_kwargs={'model': 'openai/gpt-5', 'api_key': OPENROUTER_API_KEY},   # + reasoning plumbing
    other_backends=['openrouter'],
    other_backend_kwargs=[{'model': 'openai/gpt-5-mini', 'api_key': OPENROUTER_API_KEY}],
    environment='local', max_depth=1, max_iterations=10, verbose=False,
)
result = rlm_client.completion(prompt=datapoint[split_to_use], root_prompt=datapoint['question'])
scored = synth_process_response(datapoint, result.response, 'rlm-gpt5+gpt5mini')
```
(Exact constructor args verified against `rlm/rlm/core/rlm.py:49-81`; PyPI 0.1.3 must accept the
same call — the smoke test proves it. Fresh `RLM` per task or `persistent=False` so no state leaks.)

RLM metric extraction (getattr-safe so the same code runs on PyPI, which lacks telemetry):
from `result.usage_summary` — `total_cost`, `total_input_tokens`, `total_output_tokens`,
`total_cached_input_tokens` (fork only), `duplicate_subcalls` (fork only, `getattr(..., 0)`),
per-model `total_calls` (sub-call count = gpt-5-mini's entry), plus `execution_time`.
Do **not** dump full `metadata` trajectories into full_output.jsonl (that's what made the old
notebook 99MB); store iteration count only.

**Summary cell** (all three): overall score, score by task_group, total/mean cost, mean latency,
sub-call totals, duplicate_subcalls (RLM ones) — written to `overall.txt`.

## Execution order

0. Save this plan into the repo as `docs/THREE_NOTEBOOK_BENCHMARK_PLAN.md` (per user request).
1. Create `venv_rlm_pypi`, install, register both kernels; add `venv_rlm_pypi/` to `.gitignore`.
2. Diff PyPI 0.1.3 vs fork (scratchpad) → record delta summary.
3. Write nb1; smoke-run `MAX_TASKS=3`; sanity-check scored rows/artifacts.
4. Write nb2; smoke-run 3 tasks on `rlm-pypi` kernel (guard must pass; RLM constructor/completion works on PyPI 0.1.3).
5. Copy nb2 → nb3, flip config; smoke-run 3 tasks on `rlm-fork` kernel (guard asserts fork; duplicate_subcalls present in output rows).
6. Full runs (user kicks these off — hours of wall time + API spend): nb1, nb2, nb3.
7. After full runs: fill the comparison table (accuracy, cost, sub-calls, duplicate_subcalls) into `docs/PHASE1_EXECUTION_PLAN.md` §7, evaluating the §5 ship/no-ship gate for the salvage fix.

## Verification

- Smoke tests above (3 tasks each) are the primary check: correct scoring dict shape, resume file written, guard cells enforce the right `rlm` per kernel.
- Resume check: interrupt a smoke run after 1 task, re-run → completed task skipped, remainder runs; artificially inject one error row → re-run re-attempts it.
- `pytest tests/repl -q` in the fork still green (untouched, but cheap).
- Old results dirs are left in place (nothing deleted); new runs write only to the three `nb*` dirs.

## Caveats to document in the notebooks

- GPT-5 is nondeterministic; run-to-run noise at n=50 is roughly ±14pp (95% CI at p≈0.5). This is a substantially smaller, noisier sample than originally scoped (~130) — nb2 vs nb3 deltas in accuracy must be read against that; cost/duplicate_subcalls deltas are the sharper, lower-variance signal.
- nb2 (PyPI) cannot report `duplicate_subcalls`/`cached_input_tokens` — those columns will be null for the base case; cost and total sub-calls are the comparable columns.
- The salvage fix only shows an effect on tasks whose RLM run hit a mid-loop exception; a null result on this benchmark is a valid outcome (mechanism already proven by unit tests).
- trec_coarse is a paper validation-only dataset (see Corrected scope) — these three notebooks compare direct/RLM-base/RLM-pruned against each other, not against the paper's published GPT-5 leaderboard number.
- Reasoning effort is pinned to medium as a deliberate, documented deviation from the paper's default-routing methodology (see Reasoning effort section) — for cross-notebook comparability, not fidelity.
