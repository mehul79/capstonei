# Oolong: Evaluating Long Context Reasoning and Aggregation Capabilities

A challenging aggregation benchmark for long-context models; full code and eval scripts release coming soon! See the [paper](https://arxiv.org/abs/2511.02817) for details


## Running Oolong
The example inference script assumes you use LiteLLM as a wrapper around your API of choice. 

set up:
```
pip install -r requirements.txt
export LITELLM_API_KEY="sk-[your key]"
```

inference:
```
python src/eval/eval_script_batched.py --model [modelname] --dataset [synth or real]
```

This will run inference with batch size 1; you can set a batch size with `--batch_size`, or pass `--batch_by_context_window` to pass a single example from each context window to seed the cache and then the remainder of examples from that window in a single batch. 

You can set maximum and minimum input example lengths; Oolong-real will also attempt to infer the maximum input length from the model provided.

## Oolong-synth: Setup and Evaluation (trec_coarse split)

### 1. Generate the Dataset
First, generate the questions and context windows for the `trec_coarse` dataset. You can specify the context lengths as powers of 2 (e.g., 14 for 16K, 15 for 32K, 16 for 65K, 17 for 131K).

```bash
cd src/data_gen/oolong-synth
python generate_dataset.py --dataset trec_coarse --context_windows_at_each_len 10 --context_lens 14 15 16 17
```

### 2. Subsample and Balance
Next, subsample the generated questions to 50 per context window and match the composition of question types. This creates the final HF Dataset in the `subsampled_oolong_synth` directory.

```bash
python subsample.py
```

### 3. Run Evaluation Notebooks
You can run the RLM evaluation using the Jupyter notebooks provided in `src/data_gen/oolong-synth` (e.g., `benchmark_with_gpt_mini.ipynb`). 

Before running the evaluation, configure the following parameters in the notebook's setup cell:
*   **`OPENROUTER_API_KEY`**: Set your API key via the `.env` file or environment variable (`export OPENROUTER_API_KEY="..."`). Do not hardcode it.
*   **`SELECTED_MODEL`**: The main/root model to evaluate (e.g., `"openai/gpt-5"`, `"google/gemma-4-31b-it"`).
*   **`CONTEXT_LENGTHS`**: List of context lengths to evaluate (e.g., `[16384, 32768, 65536, 131072]`).
*   **`MAX_ITERATIONS`**: Maximum reasoning steps for the agent (default is `10`).
*   **`MAX_DEPTH`**: Maximum depth of sub-agent calls (default is `1` for faithful reproduction).
*   **`SUBCALL_MODEL`**: The model used for recursive sub-calls (e.g., `"openai/gpt-5-mini"`). Keep this cheap and fast.
*   **`SPLIT`**: The dataset split to use (e.g., `"validation"`).
*   **`DATASET_PATH`**: Path to the generated data (e.g., `"subsampled_oolong_synth"`).

## More soon!

Release status:
- [x] Output scoring scripts for both splits
- [x] API inference script
- [x] Oolong-synth construction code
- [x] Validated splits of each Oolong-synth source dataset 
- [X] Oolong-real construction code
- [ ] Full output sets for models from the paper
- [ ] Analysis scripts


## BibTeX
```
@misc{bertsch2025oolongevaluatinglongcontext,
      title={Oolong: Evaluating Long Context Reasoning and Aggregation Capabilities}, 
      author={Amanda Bertsch and Adithya Pratapa and Teruko Mitamura and Graham Neubig and Matthew R. Gormley},
      year={2025},
      eprint={2511.02817},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2511.02817}, 
}
