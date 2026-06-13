# Oolong Project Memory

## Project Context
- **Name**: Oolong Benchmark
- **Goal**: Evaluate long-context LLMs on aggregation tasks.
- **Focus**: We are **exclusively** working on the **Oolong-synth** part. Oolong-real is currently out of scope.
- **Repository Structure**: 
    - `oolong_eval_code/`: Main codebase.
    - `report.tex`: LaTeX report (likely for the paper).
    - `rlm_gantt_chart.xlsx`: Project timeline.
    - [Evaluation Framework Reference](evaluation.md): Implementation details and scoring schemes for benchmarks (Oolong, RLM).

## Data Relationships (Oolong-synth)
- **`validated_data/*.jsonl`**: These are the **source atoms**. They contain individual, high-quality question-answer pairs (e.g., from TREC) that have been verified to be solvable by strong models in a zero-shot setting.
- **`subsampled_oolong_synth/*.arrow`**: This is the **final benchmark**. It is constructed by taking many "atoms" from the `.jsonl` files and packing them into massive context windows (up to 128k+ tokens) to test if models can find and aggregate information across the entire window.

## Current State
- Codebase is organized into `data_gen` and `eval`.
- Synthetic data generation is functional for several datasets (negation, trec_coarse, etc.).
- Real-world data generation uses Critical Role datasets.
- RLM (Recursive Language Model) evaluation is a key feature, implemented in both scripts and notebooks.

## Observations
- **Hardcoded Secret**: Found an OpenRouter API key in `oolong_eval_code/src/data_gen/oolong-synth/benchmark_with_gpt_mini_OOLONG_report_aligned.ipynb`.
- **Large Files**: The benchmark notebook is ~95MB, likely containing embedded results.
- **Dependencies**: Uses `litellm`, `datasets`, `rlm` (custom?), `pydantic`.

## Todo / Pending Tasks
- [ ] Move hardcoded API key to `.env`.
- [ ] Verify `eval_script_batched.py` functionality with local environment.
- [ ] Explore the `RLM` class/module (not found in `src/eval` or `src/data_gen` yet, might be an external dependency or in a hidden folder).

## Key Discoveries
- Oolong-real preparation involves downloading raw transcripts from a separate repo and stats from Google Sheets.
- The `subsample.py` script is critical for creating the final evaluation set from the raw generated windows.
