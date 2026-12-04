# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

This repo is a capstone project built around **Oolong**, a benchmark for evaluating long-context reasoning/aggregation in LLMs (paper: arXiv:2511.02817), and **RLM (Recursive Language Model)**, an inference-time scaffold for handling arbitrarily long context via a persistent REPL + recursive sub-LLM calls (paper: arXiv:2512.24601, see `docs/RLM_CONTEXT.md` for a full engineering spec of RLM if you're asked to implement or extend RLM behavior).

The Oolong side is trimmed to the **trec_coarse Oolong-synth workflow** (`validated_data/` contains only `trec_coarse_validated.jsonl`). Beyond Oolong, `notebooks/` also holds CUAD, MAUD and SNIAH+ experiments and Jev sub-call arms (see `rlm-jev/`).

## Repository layout

The repo is split into two working areas plus docs:

- **`notebooks/`** — all experiment notebooks (Oolong nb1–nb9, CUAD, SNIAH, MAUD) plus `run_nano_rlm.py`. Notebooks locate the repo root by walking up to `requirements.txt`.
- **`oolong_benchmark/`** — the Oolong data pipeline + eval code (`oolong_eval_code/`), the run outputs (`results/`), and `trec_coarse_context_windows.md`.
- **`rlm2/`** — RLM variant with semantic sub-call pruning (`import rlm2`); install in its own venv.
- **`rlm-jev/`** — vendored copy of `jhochenbaum/rlm-jev` (MIT): Jev calibrated sub-call tools, experiments and results. Its `[rlm]` extra pulls PyPI `rlms`, so re-run `pip install -e ./rlm` after installing it.
- **`rlm/`** — a clone of the RLM fork (`mehulgupta-bot/rlm`, branch `claude/rlm-v3-pruning-discussion-ls74hv`) where all RLM-architecture changes live (e.g. the pruning/telemetry work). It is **editable-installed** into `venv` (`pip install -e ./rlm`), so `import rlm` resolves to this folder — do not move or rename it or the install breaks. The pruning analysis/plan docs are in `rlm/docs/`.
- **`docs/`** — this capstone's own docs: `RLM_CONTEXT.md` (RLM engineering brief), `RLM_PRUNING_ROADMAP.md`, `PHASE1_EXECUTION_PLAN.md`, `report.tex`, `rlm_gantt_chart.xlsx`, `paper/`, `jev-review-paper/`, `figures/` (system diagram).
- **`report/`** — capstone report LaTeX.

## Setup

```bash
pip install -r requirements.txt
pip install -e ./rlm                          # use the local RLM fork (with our changes), not PyPI rlms
export LITELLM_API_KEY="sk-[your key]"        # for eval_script_batched.py
export OPENROUTER_API_KEY="..."               # for RLM benchmark notebooks, via .env
```

> Note: `requirements.txt` lists `rlms` (unpinned), which pulls the PyPI package. Always re-run `pip install -e ./rlm` afterward so `import rlm` uses the local fork where our telemetry/pruning changes live.

API keys are read from `.env` / environment variables — never hardcode them (a prior hardcoded OpenRouter key was found and removed from a benchmark notebook; watch for this recurring in notebook cell outputs).

## Common commands

**Generate the Oolong-synth dataset** (trec_coarse or other datasets, context lengths as powers of 2 — 14=16K, 15=32K, 16=65K, 17=131K):
```bash
cd oolong_benchmark/oolong_eval_code/src/data_gen/oolong-synth
python generate_dataset.py --dataset trec_coarse --context_windows_at_each_len 10 --context_lens 14 15 16 17
```

**Subsample/balance the generated data** into the final HF dataset (`subsampled_oolong_synth/`):
```bash
python subsample.py
```

**Run direct-LLM (non-RLM) evaluation** via LiteLLM, batch size 1 by default:
```bash
python oolong_benchmark/oolong_eval_code/src/eval/eval_script_batched.py --model [modelname] --dataset [synth|real]
```
Useful flags: `--batch_size N`, `--batch_by_context_window` (seed the cache with one example per context window, then batch the rest), `--max_context_len`/`--min_context_len`, `--labels`, `--reasoning_level`. Writes to `./results/...` relative to CWD — run from `oolong_benchmark/` (or pass `--results_dir`) to keep outputs under `oolong_benchmark/results/`.

**Run RLM evaluation**: via a notebook under `notebooks/`, not a CLI script. Key notebook config cell parameters: `OPENROUTER_API_KEY`, `SELECTED_MODEL` (root model), `SUBCALL_MODEL` (cheap model for sub-calls), `MAX_ITERATIONS` (default 10), `MAX_DEPTH` (default 1), `SPLIT`, `DATASET_PATH`.

Before committing changes to eval code, run `eval_script_batched.py` against a small sample to confirm it still works.

## Architecture

### Data pipeline (`oolong_benchmark/oolong_eval_code/src/data_gen/oolong-synth/`)
Three-stage pipeline, each stage's output feeds the next:
1. **`generate_dataset.py`** + **`task_constructors.py`** + **`constants.py`** — builds long-context windows from validated atoms (individual QA pairs from 10 ICL datasets, e.g. TREC) and generates questions across three complexity tiers (Counting/`most_common_label`-style, User Info/cross-referencing, Timeline). Output: `validated_data/*.jsonl` (source atoms).
2. **`subsample.py`** — subsamples to 50 questions per context window, balances question-type composition. Output: `subsampled_oolong_synth/*.arrow` — this is the actual benchmark dataset.
3. **`EvalContextWindow.py`** / notebooks — consumes the subsampled dataset for evaluation.

To add a new source dataset: add it to `constants.py`, implement a constructor in `task_constructors.py`, register it in `generate_dataset.py`.

### Evaluation (`oolong_benchmark/oolong_eval_code/src/eval/`)
- `eval_script_batched.py` — CLI entrypoint. Loads `oolongbench/oolong-synth` from HF, dispatches via LiteLLM (`api_client.py`), routes responses through `eval_helpers.py` (`synth_process_response`) for scoring, writes to `results/` (relative to CWD).
- Scoring is answer-type-dependent: exact match for labels/user IDs/dates, numeric partial credit `score = 0.75^|y - ŷ|` for counts.
- `oolong_benchmark/results/synth/<model-config>/` holds output run artifacts, one directory per model/config combination.

### RLM (recursive scaffold)
RLM is not a separate model — it's a loop wrapping a base LLM with a persistent Python REPL: the long context is loaded as a REPL variable (never inlined into the LLM's own chat history), and the LLM writes code to slice/query it, including calling `llm_query`/`llm_batch`/`rlm_query` sub-call functions from within that code. Final answers are returned via `FINAL(...)` / `FINAL_VAR(varname)` tags, not typed directly. If asked to build or modify RLM behavior, **read `RLM_CONTEXT.md` first** — it's a complete implementation spec (algorithm, REPL contract, exact system prompts per depth/model-size variant, known failure modes like `FINAL`/`FINAL_VAR` confusion, and an architecture checklist). Read it at `docs/RLM_CONTEXT.md`. The RLM code itself is the editable-installed fork in `rlm/`; current RLM evaluation lives in notebooks under `notebooks/`, not a standalone module under `src/`.

### Key structural facts
- `oolong_benchmark/oolong_eval_code/` is a vendored/adapted copy of the upstream Oolong benchmark release; `docs/report.tex` and `docs/rlm_gantt_chart.xlsx` are this capstone's own paper/timeline, separate from that codebase.
- `README.md` at the root describes this capstone repo (layout, notebooks, setup, system diagram).
