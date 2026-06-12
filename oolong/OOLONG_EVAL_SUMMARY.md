# Oolong Benchmark Evaluation Summary

## Recent Notebook & Evaluation Modifications
To resolve the initial 0% accuracy issue and ensure robust, strict evaluations in `rlm_oolong_benchmark.ipynb`, the following technical changes were implemented across the codebase:

1. **Parser Robustness (`rlm/utils/parsing.py`)**: 
   - Enhanced the `find_code_blocks` function to handle `None` inputs gracefully without crashing.
   - Expanded regex patterns to detect standard ````python```` blocks and XML-style `<tool_call>` tags, in addition to the strict ````repl```` format.
2. **Client Compatibility (`rlm/clients/openai.py`)**:
   - Updated the OpenAI client to automatically convert structured `tool_calls` payloads into stringified XML representations, preventing the parser from receiving empty `None` text.
3. **Strict Evaluation Logic (`check_answer_correctness`)**:
   - **Prediction Strictness:** The model's raw output is evaluated exactly as-is. We intentionally do *not* strip prefixes like "Answer:" from the prediction to enforce strict adherence to prompt formatting.
   - **Gold Answer Normalization:** The ground truth (`gold_answer`) is normalized. Stringified Python objects (like lists `['value']` or `datetime.date(2024, 4, 30)`) are safely parsed and formatted (e.g., to `MM/DD/YYYY` or plain text) so they can be accurately matched against the model's raw string output.
4. **Task Limitation Removal**:
   - Removed the artificial `[:5]` slice in the evaluation loop to allow the benchmark to process the full suite of 50 tasks per context length instead of just a test subset.

## Oolong Dataset Overview
The Oolong dataset is designed to evaluate a model's ability to locate and reason over information hidden within massive context windows. 

### Key Attributes & Fields
- **`id`**: Unique identifier for the task.
- **`context_len`**: The target context length for the evaluation (e.g., 16384, 32768, 65536, 131072 tokens). The core question remains the same across different lengths, but the surrounding padding text expands.
- **`dataset`**: The source distribution dataset (e.g., `trec_coarse`).
- **`context_window_text`**: The massive text payload containing both the padding and the hidden "needle" instances required to answer the question.
- **`question`**: The specific prompt given to the model.
- **`answer` / `gold_answer`**: The ground truth. Often stored as raw Python objects (like `datetime.date`) or string representations of lists.
- **`task_group` & `task`**: Categorization labels for the type of reasoning required.
- **`input_subset` (Boolean)**: A critical difficulty modifier. 
  - When `False`, the question applies to the entire text.
  - When `True`, the model must first filter the massive context based on specific criteria (e.g., "Only consider instances occurring in April...") before performing its reasoning or counting task. This requires the model to ignore irrelevant data and operate strictly on a subset.
