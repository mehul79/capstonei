# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

This repo is a capstone project built around **Oolong**, a benchmark for evaluating long-context reasoning/aggregation in LLMs (paper: arXiv:2511.02817), and **RLM (Recursive Language Model)**, an inference-time scaffold for handling arbitrarily long context via a persistent REPL + recursive sub-LLM calls (paper: arXiv:2512.24601, see `RLM_CONTEXT.md` for a full engineering spec of RLM if you're asked to implement or extend RLM behavior).

This repo has been trimmed to **only the trec_coarse Oolong-synth workflow**. Oolong-real and all other Oolong-synth source datasets (agnews, imdb, multinli, etc.) have been removed — `validated_data/` now contains only `trec_coarse_validated.jsonl`.

## Setup

```bash
pip install -r requirements.txt
export LITELLM_API_KEY="sk-[your key]"        # for eval_script_batched.py
export OPENROUTER_API_KEY="..."               # for RLM benchmark notebooks, via .env
```

API keys are read from `.env` / environment variables — never hardcode them (a prior hardcoded OpenRouter key was found and removed from a benchmark notebook; watch for this recurring in notebook cell outputs).

## Common commands

**Generate the Oolong-synth dataset** (trec_coarse or other datasets, context lengths as powers of 2 — 14=16K, 15=32K, 16=65K, 17=131K):
```bash
cd oolong_eval_code/src/data_gen/oolong-synth
python generate_dataset.py --dataset trec_coarse --context_windows_at_each_len 10 --context_lens 14 15 16 17
```

**Subsample/balance the generated data** into the final HF dataset (`subsampled_oolong_synth/`):
```bash
python subsample.py
```

**Run direct-LLM (non-RLM) evaluation** via LiteLLM, batch size 1 by default:
```bash
python oolong_eval_code/src/eval/eval_script_batched.py --model [modelname] --dataset [synth|real]
```
Useful flags: `--batch_size N`, `--batch_by_context_window` (seed the cache with one example per context window, then batch the rest), `--max_context_len`/`--min_context_len`, `--labels`, `--reasoning_level`.

**Run RLM evaluation**: via the root notebook `oolong_trec_coarse_gpt5_with_logging.ipynb`, not a CLI script. Key notebook config cell parameters: `OPENROUTER_API_KEY`, `SELECTED_MODEL` (root model), `SUBCALL_MODEL` (cheap model for sub-calls), `MAX_ITERATIONS` (default 10), `MAX_DEPTH` (default 1), `SPLIT`, `DATASET_PATH`.

Before committing changes to eval code, run `eval_script_batched.py` against a small sample to confirm it still works.

## Architecture

### Data pipeline (`oolong_eval_code/src/data_gen/oolong-synth/`)
Three-stage pipeline, each stage's output feeds the next:
1. **`generate_dataset.py`** + **`task_constructors.py`** + **`constants.py`** — builds long-context windows from validated atoms (individual QA pairs from 10 ICL datasets, e.g. TREC) and generates questions across three complexity tiers (Counting/`most_common_label`-style, User Info/cross-referencing, Timeline). Output: `validated_data/*.jsonl` (source atoms).
2. **`subsample.py`** — subsamples to 50 questions per context window, balances question-type composition. Output: `subsampled_oolong_synth/*.arrow` — this is the actual benchmark dataset.
3. **`EvalContextWindow.py`** / notebooks — consumes the subsampled dataset for evaluation.

To add a new source dataset: add it to `constants.py`, implement a constructor in `task_constructors.py`, register it in `generate_dataset.py`.

### Evaluation (`oolong_eval_code/src/eval/`)
- `eval_script_batched.py` — CLI entrypoint. Loads `oolongbench/oolong-synth` from HF, dispatches via LiteLLM (`api_client.py`), routes responses through `eval_helpers.py` (`synth_process_response`) for scoring, writes to `results/`.
- Scoring is answer-type-dependent: exact match for labels/user IDs/dates, numeric partial credit `score = 0.75^|y - ŷ|` for counts.
- `results/synth/<model-config>/` holds output run artifacts, one directory per model/config combination.

### RLM (recursive scaffold)
RLM is not a separate model — it's a loop wrapping a base LLM with a persistent Python REPL: the long context is loaded as a REPL variable (never inlined into the LLM's own chat history), and the LLM writes code to slice/query it, including calling `llm_query`/`llm_batch`/`rlm_query` sub-call functions from within that code. Final answers are returned via `FINAL(...)` / `FINAL_VAR(varname)` tags, not typed directly. If asked to build or modify RLM behavior, **read `RLM_CONTEXT.md` first** — it's a complete implementation spec (algorithm, REPL contract, exact system prompts per depth/model-size variant, known failure modes like `FINAL`/`FINAL_VAR` confusion, and an architecture checklist). Current RLM evaluation lives in the Jupyter notebooks, not a standalone module under `src/`.

### Key structural facts
- `oolong_eval_code/` is a vendored/adapted copy of the upstream Oolong benchmark release; top-level `report.tex` and `rlm_gantt_chart.xlsx` are this capstone's own paper/timeline, separate from that codebase.
- `README.md` at the root is the original upstream Oolong project README (describes the full multi-dataset release, including Oolong-real) and is broader in scope than what's actually present in this trimmed repo — treat it as background, not as a description of this repo's current contents.
