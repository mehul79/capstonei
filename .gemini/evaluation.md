# Benchmark Evaluation Framework

This document defines the data characteristics and evaluation schemes for the benchmarks used in this project, based on the research in *OOLONG: Evaluating Long Context Reasoning and Aggregation Capabilities* (Bertsch et al., 2025) and *Recursive Language Models* (Zhang et al., 2026).

## 1. OOLONG-synth
**Description:** Evaluates information aggregation over long inputs using 10 text classification datasets (e.g., Spam, TREC-QC, IMDB).

### 1.1 Detailed Evaluation Flow
The evaluation follows a rigorous multi-step process to ensure that model failures are attributable to long-context limitations rather than task difficulty:

1.  **Atom Selection & Filtering**:
    *   **Source**: Individual records from 10 validated ICL datasets.
    *   **Cleaning**: Mislabelled or offensive examples are removed.
    *   **Validator Verification**: Every example is pre-tested by two smaller models (GPT-4.1 nano and Llama 4 Maverick). Any example that **both** models fail to solve in a zero-shot setting is excluded.
2.  **Context Window Construction**:
    *   **Packing**: Examples are packed to fill **95%** of the target context length (using Llama 2 tokenizer for estimation).
    *   **Metadata Augmentation**: Each example is prepended with a **User ID** (following a 80/20 power-user distribution) and a **Date** (sampled uniformly from a 40-month range).
    *   **Label Control**: Label distributions are manually sampled to prevent models from "guessing" based on the dataset's natural balance.
3.  **Question Generation**:
    *   **Tiered Complexity**: 25 questions are generated per window across three tiers: **Counting** (statistics), **User Info** (cross-referencing), and **Timeline** (temporal reasoning).
    *   **Caching Efficiency**: Reusing the same massive context window for 25 questions allows for significant prompt caching.
4.  **Prompting & Inference**:
    *   **Instruction Placement**: High-level instructions are placed at the **start and the end** of the full prompt.
    *   **Question Placement**: The specific question is placed **only at the very end** to enable prefix caching.
    *   **Baseline Method**: The direct baseline (no RLM) is run **without a system prompt** to maintain parity with the paper.
5.  **Parsing & Scoring**:
    *   **Best-Effort Parsing**: Extracts the final substring matching the answer type (last number or label) if the model fails to follow the output template.
    *   **Numerical Scoring**: Uses the formula $score(\hat{y}) = 0.75^{|y - \hat{y}|}$ to provide partial credit for close numeric counts.
    *   **Exact Match**: Applied to Labels, User IDs, and Dates.

- **Data Composition:**
    - **Atoms:** Individual short-context classification examples.
    - **Context Window:** Hundreds to thousands of atoms packed together to reach target context lengths (up to 128k+).
    - **Questions:** Requires processing nearly every line to answer counting, user-specific, or timeline-based queries.
- **Evaluation Scheme:**
    - **Exact Match:** For labels, user IDs, and dates.
    - **Numerical Partial Credit:** For counts and statistics, calculated as:
        $$score(\hat{y}) = 0.75^{|y - \hat{y}|}$$
        where $y$ is the ground truth and $\hat{y}$ is the prediction.

## 2. OOLONG-Pairs
**Description:** A quadratic-complexity variant of OOLONG-synth designed to test a model's ability to aggregate information about pairs of entries.
- **Data Composition:** Requires identifying all pairs of user IDs that satisfy specific semantic properties across the entire context.
- **Evaluation Scheme:**
    - **F1 Score:** Calculated over the final list of pairs provided by the model.

## 3. OOLONG-real
**Description:** Aggregation over real-world conversational data using Dungeons & Dragons (D&D) transcripts.
- **Data Composition:** Transcripts from 115 episodes of *Critical Role*. Questions concern character states, dice rolls, and spell casting across episodes.
- **Evaluation Scheme:**
    - **Numeric:** Numerical partial credit ($0.75^{|y - \hat{y}|}$).
    - **String:** Exact Match (case-insensitive).
    - **List:** Set overlap (Intersection over Union or similar).

## 4. S-NIAH (Single Needle-in-a-Haystack)
**Description:** A constant-complexity retrieval task.
- **Data Composition:** A single specific phrase or number (the "needle") is inserted into a large corpus of unrelated text (the "haystack").
- **Evaluation Scheme:**
    - **Accuracy:** Percentage of tasks where the needle is correctly retrieved.

## 5. BrowseComp-Plus (1K documents)
**Description:** A multi-hop question-answering benchmark for research agents.
- **Data Composition:** 1,000 randomly chosen documents (6M-11M tokens total) where the answer requires piecing together evidence from multiple documents.
- **Evaluation Scheme:**
    - **Accuracy:** Percentage of correct answers based on the ground truth evidence.

## 6. LongBench-v2 CodeQA
**Description:** A multi-choice code repository understanding benchmark.
- **Data Composition:** Reasoning over a fixed number of files in a codebase to answer a multi-choice question.
- **Evaluation Scheme:**
    - **Accuracy:** Percentage of correctly selected choices.

## 7. LongCoT-mini
**Description:** Evaluates long-horizon chain-of-thought reasoning across complex domains.
- **Data Composition:** Compositional problems involving interdependent subproblems in domains like MATH, CHEM, CS, LOGIC, and CHESS.
- **Evaluation Scheme:**
    - **Solve Rate:** Percentage of problems solved correctly within each domain.
