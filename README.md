# Capstone: Recursive Language Models on long-context benchmarks

This capstone studies **Recursive Language Models (RLMs)** on long-context reasoning and aggregation tasks. An RLM keeps the long context in a Python REPL variable instead of the prompt. The root model writes code to slice that context and sends small pieces to cheaper sub-call models.

We run three kinds of experiments:

1. **Baselines**: direct GPT-5 against stock RLM on [Oolong-synth](https://arxiv.org/abs/2511.02817) (TREC-coarse).
2. **Our RLM changes**: telemetry and pruning in `rlm/`, and *semantic sub-call pruning* in `rlm2/`.
3. **Calibrated sub-calls**: TypeSafe's **Jev** model as the RLM sub-call. It runs through [`rlm-jev`](https://github.com/jhochenbaum/rlm-jev), vendored in `rlm-jev/`. We test it on Oolong, CUAD, MAUD and SNIAH+.

Papers: [Oolong (arXiv:2511.02817)](https://arxiv.org/abs/2511.02817) · [RLM (arXiv:2512.24601)](https://arxiv.org/abs/2512.24601) · [Jev sub-calls write-up](https://www.jordanhochenbaum.com/blog/jev-rlm-sub-calls/)

---

## System design

![System diagram](docs/figures/system-diagram.png)

<sub>Dark version: [`docs/figures/system-diagram-dark.png`](docs/figures/system-diagram-dark.png). Interactive source: [`docs/figures/system-diagram.html`](docs/figures/system-diagram.html).</sub>

### How one benchmark question flows

```mermaid
flowchart LR
    subgraph Data
        HF[(Hugging Face<br/>oolong-synth / SNIAH)]
        CT[(CUAD / MAUD<br/>contracts)]
    end
    NB[Jupyter notebook<br/>notebooks/nb*.ipynb]
    subgraph RLM["RLM scaffold (rlm / rlm2 / rlm-jev)"]
        ROOT[Root LM<br/>GPT-5]
        REPL[[Persistent Python REPL<br/>context = variable]]
        PR{{Semantic pruner<br/>rlm2}}
    end
    subgraph Sub["Sub-calls"]
        MINI[GPT-5-mini<br/>llm_query / llm_batch]
        JEV[Jev<br/>classify / yesno / locate]
    end
    OR[OpenRouter]
    RES[(results/*.jsonl<br/>+ RLM logs)]
    VIS[Next.js visualizer]
    SC[eval_helpers.py<br/>scoring]

    HF --> NB
    CT --> NB
    NB -->|question + context| ROOT
    ROOT <-->|code / output| REPL
    REPL --> PR --> MINI
    REPL --> JEV
    ROOT --> OR
    MINI --> OR
    ROOT -->|"FINAL(...)"| SC --> RES
    REPL -.->|logger| RES
    RES -.->|upload| VIS
```

1. A notebook loads a benchmark split and puts the full context into the RLM as a REPL variable.
2. The **root model** (GPT-5 via OpenRouter) writes Python that inspects the context.
3. Inside that code it calls **sub-call functions**:
   - `llm_query` / `llm_batch` send a chunk to a cheap model (GPT-5-mini).
   - In `rlm2`, a **semantic pruner** first drops chunks that are redundant or irrelevant.
   - In the Jev arm, `jev_classify` / `jev_yesno` / `jev_locate` return **calibrated probabilities**, not free text, so the root model can count and threshold them in code.
4. The root model answers with `FINAL(...)` / `FINAL_VAR(name)`.
5. `eval_helpers.py` scores the answer: exact match for labels, dates and user IDs; `0.75^|y−ŷ|` for counts.
6. Each trajectory is logged to `.jsonl`. You can replay it step by step in the visualizer.

---

## Repository layout

```
capstonei/
├── notebooks/                 # all experiment notebooks (see table below)
│   └── run_nano_rlm.py        # subprocess runner for the Prime Intellect nano-rlm arm
├── oolong_benchmark/
│   ├── oolong_eval_code/      # vendored Oolong data pipeline + eval (eval_helpers.py, eval_script_batched.py)
│   ├── results/synth/         # run outputs, one folder per model/config
│   └── trec_coarse_context_windows.md
├── rlm/                       # our RLM fork: telemetry + pruning (editable install → `import rlm`)
│   └── visualizer/            # Next.js trajectory viewer
├── rlm2/                      # RLM variant with semantic sub-call pruning (`import rlm2`)
├── rlm-jev/                   # vendored jhochenbaum/rlm-jev (MIT): Jev sub-call tools, experiments, results
│   ├── rlm_jev/               #   library: classify / yesno / locate, budget cap, weight fitting
│   ├── jevlab/                #   experiment internals (budget client, label cache, minimal RLM harness)
│   ├── experiments/           #   e0–e12 experiment scripts from the write-up
│   └── results/ figures/      #   raw results, summary.json, figures
├── docs/
│   ├── RLM_CONTEXT.md         # engineering spec of RLM (read before changing RLM code)
│   ├── RLM_PRUNING_ROADMAP.md, RLM2_SEMANTIC_PRUNING_PLAN.md, PHASE1_EXECUTION_PLAN.md, ...
│   ├── paper/                 # final report (markdown + PDF) and evidence notes
│   ├── jev-review-paper/      # LaTeX review paper on Jev sub-calls (ICLR / NeurIPS variants)
│   └── figures/               # system diagram (PNG light/dark + HTML)
├── report/                    # capstone report LaTeX (main.tex, appendix, figures)
└── requirements.txt
```

---

## Notebooks

All notebooks find the repo root by walking up until they reach `requirements.txt`, so you can run them from anywhere inside the repo.

| Notebook | What it runs | Package |
|---|---|---|
| `oolong_trec_coarse_gpt5_with_logging.ipynb` | Direct GPT-5 baseline on Oolong TREC-coarse (original) | — |
| `nb1_direct_gpt5_hf_validation.ipynb` | Direct GPT-5 baseline, HF validation split (rebuilt) | — |
| `nb2_rlm_base_pypi.ipynb` | **Frozen control**: stock RLM from PyPI (`rlms==0.1.3`), GPT-5 root + GPT-5-mini sub-calls | `rlms` (PyPI) |
| `nb3_rlm_pruned_fork.ipynb` | RLM with our pruning/telemetry fork, GPT-5 root + mini | `rlm/` |
| `nb3_rlm_pruned_fork new.ipynb` | Same harness with a DeepSeek-V4-Pro root | `rlm/` |
| `nb4_rlm_semantic_pruning.ipynb` | Semantic sub-call pruning | `rlm2/` |
| `nb5_rlm_jev_gated_64k.ipynb` | Oolong 64K: base RLM vs Jev-gated RLM (paired) | `rlm/` + Jev ⚠️ |
| `nb6_actual_rlm_gpt5_mini_vs_jev_64k.ipynb` | GPT-5 + mini vs GPT-5 + Jev, 5 paired Oolong samples at 64K | `rlm/` + Jev ⚠️ |
| `nb7_maud_full_contract_pilot.ipynb` | MAUD pilot: GPT-5 alone vs RLM + mini vs RLM + Jev | ⚠️ |
| `nb8_maud_organic_delegation.ipynb` | MAUD, 5 contracts × 24 questions, optional delegation | ⚠️ |
| `nb9_maud_large_contracts.ipynb` | MAUD on the 5 largest original contracts (~117k–204k tokens) | ⚠️ |
| `CUAD_Benchmark.ipynb` | CUAD v1: base LLM vs RLM vs Prime Intellect nano-rlm | `rlm/` + `.venv-nanorlm` |
| `CUAD_CaseStudy.ipynb` | Same three arms on two named CUAD contracts | `rlm/` + `.venv-nanorlm` |
| `SNIAH_Benchmark.ipynb` | SNIAH+ multi-needle: base LLM vs RLM vs RLM + semantic pruning | `rlm/` + `rlm2/` |
| `expected_results.ipynb` | **SIMULATED. Makes no API calls.** Projected numbers for semantic pruning on CUAD | — |
| `benchmark_with_gpt_mini.ipynb` | Early RLM benchmark with GPT-5-mini | `rlm/` |

> ⚠️ **Known gap:** nb5–nb9 import helper modules that are not in this repo: `oolong_benchmark.jev_oolong_harness`, `actual_rlm_comparison`, `actual_rlm_smoke`, `maud_pilot`, `maud_bundle` and `maud_large_contracts`. Their saved outputs are kept for reference. To re-run them, add those modules back under `oolong_benchmark/`.

Results are written to `oolong_benchmark/results/<benchmark>/<run>/` (`full_output.jsonl`, `overall.txt`, `logs/`).

---

## Setup

Python 3.11+ is recommended. Keep **one venv per RLM package**. `rlm`, `rlm2`, PyPI `rlms` and nano-rlm all install packages with overlapping names, and an install into the wrong venv silently replaces another package.

### 1. Main venv (rlm fork)

```bash
python -m venv venv_rlm
venv_rlm\Scripts\activate           # Windows
source venv_rlm/bin/activate        # macOS / Linux

pip install -r requirements.txt     # installs PyPI `rlms` ...
pip install -e ./rlm                # ... then this replaces it with our fork
```

To use `rlm2` (semantic pruning) instead, run `pip install -e ./rlm2` in a separate venv.

### 2. rlm-jev (Jev sub-calls)

```bash
pip install -e ./rlm-jev            # core needs only typesafe-sdk
pip install -e ./rlm                # re-run: the rlm-jev[rlm] extra pulls PyPI rlms
```

To reproduce the rlm-jev write-up experiments, follow [`rlm-jev/REPRODUCE.md`](rlm-jev/REPRODUCE.md). It uses `uv sync` inside `rlm-jev/`.

### 3. Prime Intellect arm (CUAD only)

`nano-rlm` installs a top-level `rlm` package that conflicts with our fork. Put it in its own venv, `.venv-nanorlm/`. The notebooks call it through `notebooks/run_nano_rlm.py`.

### 4. API keys

Create `.env` at the repo root. It is gitignored, so never commit it.

```
OPENROUTER_API_KEY=sk-or-...
TYPESAFE_API_KEY=...          # Jev arms only
LITELLM_API_KEY=...           # eval_script_batched.py only
```

---

## Running

**Notebooks:** open any file in `notebooks/`, choose the venv that matches the table above as the kernel, and run the cells top to bottom. The config cell controls `SELECTED_MODEL`, `SUBCALL_MODEL`, `MAX_ITERATIONS` (default 10) and `MAX_DEPTH` (default 1).

**Direct-LLM eval (CLI):**

```bash
cd oolong_benchmark
python oolong_eval_code/src/eval/eval_script_batched.py --model <model> --dataset synth
```

**Regenerate Oolong-synth data** (context lengths are powers of 2: 14=16K … 17=131K):

```bash
cd oolong_benchmark/oolong_eval_code/src/data_gen/oolong-synth
python generate_dataset.py --dataset trec_coarse --context_windows_at_each_len 10 --context_lens 14 15 16 17
python subsample.py
```

**Trajectory visualizer:**

```bash
cd rlm/visualizer        # or rlm2/visualizer
npm install && npm run dev
```

Open http://localhost:3000 and upload a log from `oolong_benchmark/results/**/logs/*.jsonl`.

---

## Docs and report

- [`docs/RLM_CONTEXT.md`](docs/RLM_CONTEXT.md): the complete RLM spec (algorithm, REPL contract, prompts, failure modes).
- [`docs/RLM_PRUNING_ROADMAP.md`](docs/RLM_PRUNING_ROADMAP.md), [`docs/RLM2_SEMANTIC_PRUNING_PLAN.md`](docs/RLM2_SEMANTIC_PRUNING_PLAN.md): pruning design.
- [`docs/BENCHMARK_DEVIATIONS_REPORT.md`](docs/BENCHMARK_DEVIATIONS_REPORT.md): where our runs differ from the papers' setups.
- [`docs/paper/final-report.md`](docs/paper/final-report.md): the final write-up. `report/` holds the LaTeX capstone report.
- [`docs/jev-review-paper/`](docs/jev-review-paper/): the LaTeX review paper on Jev sub-calls.

## Credits

- Oolong benchmark: [arXiv:2511.02817](https://arxiv.org/abs/2511.02817). Code vendored in `oolong_benchmark/oolong_eval_code/`.
- RLM: [arXiv:2512.24601](https://arxiv.org/abs/2512.24601), [alexzhang13/rlm](https://github.com/alexzhang13/rlm).
- `rlm-jev/`: [jhochenbaum/rlm-jev](https://github.com/jhochenbaum/rlm-jev) by Jordan Hochenbaum, MIT license (see `rlm-jev/LICENSE`). Jev is a model from TypeSafe AI.
- Diagram icons: svgl, devicon and Lucide. Brand logos belong to their owners.
