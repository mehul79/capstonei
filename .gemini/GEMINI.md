# Oolong Project Instructions

## Overview
Oolong is a benchmark designed to evaluate the long-context reasoning and aggregation capabilities of Large Language Models (LLMs). It consists of two main parts:
- **Oolong-synth**: Synthetic data generated from 10 validated In-Context Learning (ICL) datasets.
- **Oolong-real**: Real-world data based on Critical Role transcripts and statistics.

## The Heart of Oolong
This section describes the core components and direct links to important scripts.

### 核心 (Heart) Components
| Component | Description | Key File |
| :--- | :--- | :--- |
| **Data Generation** | Logic for creating long-context windows and questions. | `oolong_eval_code/src/data_gen/oolong-synth/generate_dataset.py` |
| **Task Construction** | Converting base dataset examples into Oolong tasks. | `oolong_eval_code/src/data_gen/oolong-synth/task_constructors.py` |
| **Subsampling** | Balancing question types and context lengths. | `oolong_eval_code/src/data_gen/oolong-synth/subsample.py` |
| **Evaluation** | Running inference and scoring across models. | `oolong_eval_code/src/eval/eval_script_batched.py` |
| **RLM Evaluation** | Recursive Language Model benchmark notebook. | `oolong_eval_code/src/data_gen/oolong-synth/benchmark_with_gpt_mini_OOLONG_report_aligned.ipynb` |
| **GPT-5 Baseline** | Paper-aligned baseline for TREC Coarse with GPT-5. | `oolong_trec_coarse_gpt5.ipynb` |

### Direct Links & Scripts
- **Dataset Gen (Synth)**: `python oolong_eval_code/src/data_gen/oolong-synth/generate_dataset.py --dataset [name] --context_lens 14 15 16 17`
- **Subsampling**: `python oolong_eval_code/src/data_gen/oolong-synth/subsample.py`
- **CLI Eval**: `python oolong_eval_code/src/eval/eval_script_batched.py --model [model] --dataset [synth/real]`
- **Real Data Prep**: `oolong_eval_code/src/data_gen/oolong-real/prepare_cr_questions.py`

## Development Workflows

### 1. Adding a New Dataset to Oolong-synth
- Add the dataset name to `constants.py`.
- Implement a task constructor in `task_constructors.py`.
- Register the constructor in `generate_dataset.py`.

### 2. Running RLM Benchmark
- Ensure `.env` contains `OPENROUTER_API_KEY`.
- Use the notebook `benchmark_with_gpt_mini_OOLONG_report_aligned.ipynb` for detailed analysis and plots.
- **Security Warning**: Avoid hardcoding API keys in cell outputs or source code.

## Coding Standards
- **Naming**: Use snake_case for Python files and variables.
- **Testing**: Before committing, ensure `eval_script_batched.py` runs with a small sample.
- **Documentation**: Update `Oolong-synth.md` or `Oolong-real.md` when changing data generation logic.

## Environment Setup
```bash
pip install -r oolong_eval_code/requirements.txt
cp .env.example .env # Ensure API keys are set
```
