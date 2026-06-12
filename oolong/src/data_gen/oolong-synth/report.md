# RLM OOLONG `trec_coarse` Benchmark Reproduction Report

## Objective

This document describes the important factors required for reproducing
the Recursive Language Model (RLM) evaluation on the OOLONG
`trec_coarse` benchmark.

The benchmark measures whether an RLM can aggregate information across
very large contexts instead of retrieving a single answer span.

The required process is generally:

    context examples
            ↓
    semantic understanding/classification
            ↓
    aggregation
            ↓
    final answer

------------------------------------------------------------------------

# Dataset

Use:

    OOLONG-synth
    └── trec_coarse

Only evaluate the `trec_coarse` subset.

Do not mix other OOLONG subsets.

Filtering:

``` python
dataset == "trec_coarse"
```

------------------------------------------------------------------------

# Context Lengths

Evaluate separately:

-   16K tokens
-   32K tokens
-   64K tokens
-   128K tokens

Configuration:

``` python
CONTEXT_LENGTHS = [
    16384,
    32768,
    65536,
    131072
]
```

------------------------------------------------------------------------

# Model Configuration

Root RLM model:

``` python
MODEL = "openai/gpt-5"
```

The root model:

-   controls reasoning
-   executes Python REPL actions
-   decides decomposition
-   calls recursive models
-   produces final aggregation

Recursive model:

``` python
SUBCALL_MODEL = "openai/gpt-5-mini"
```

Architecture:

                     GPT-5

                       |
                  Python REPL

                       |

         GPT-5-mini subcalls

------------------------------------------------------------------------

# Recursion Depth

Faithful reproduction:

``` python
MAX_DEPTH = 1
```

Meaning:

    Root RLM
        |
        +---- normal LLM calls

Depth definitions:

-   depth=0: no subcalling ability
-   depth=1: root calls normal sub LMs
-   depth\>1: recursive sub-RLMs

The main reproduction should use depth 1.

------------------------------------------------------------------------

# Iterations

Recommended:

``` python
MAX_ITERATIONS = 10
```

RLM typically performs:

1.  inspect context
2.  understand task
3.  create decomposition
4.  call submodels
5.  aggregate
6.  answer

Too small iteration limits may terminate before completion.

------------------------------------------------------------------------

# Prompt Setup

Use the original OOLONG task.

Correct:

``` python
prompt = (
    task.context_window_text
    + "\n\n"
    + task.question
)
```

Do not add benchmark-specific instructions.

Avoid:

    Return JSON counts.
    Group examples by month.
    Use map reduce.

Those improve performance but change the benchmark.

------------------------------------------------------------------------

# System Prompt

Use the original RLM system prompt.

The RLM itself should decide:

-   when to inspect context
-   when to split tasks
-   when to call recursive models

------------------------------------------------------------------------

# Expected RLM Logs

Normal behavior:

    Iteration 1

    print(len(context))
    print(context[:2000])

    ...

    sub_lm(...)

    ...

    FINAL(answer)

The model inspecting the context through Python is expected.

------------------------------------------------------------------------

# Answer Parsing

Evaluation flow:

    raw prediction
          ↓
    answer parser
          ↓
    parsed prediction
          ↓
    score calculation

The parser:

1.  Looks for requested answer format.
2.  Otherwise extracts the final substring matching the expected answer
    type.

Example:

Prediction:

    Answer: human being is more common before 2023-09-04

Parsed:

    more common

------------------------------------------------------------------------

# Discrete Answer Scoring

Applies to:

-   labels
-   dates
-   user IDs
-   comparisons

Uses exact match:

``` python
score = int(parsed_prediction == gold_answer)
```

Example:

Correct:

    gold:
    more common

    parsed:
    more common

Score:

    1

------------------------------------------------------------------------

# Numeric Answer Scoring

Formula:

    score = 0.75 ^ abs(gold - prediction)

Example:

Gold:

    9

Prediction:

    5

Score:

    0.75^4

------------------------------------------------------------------------

# Required Logs

Save:

``` json
{
 "task_id": "",
 "context_len": "",
 "task_type": "",
 "gold_answer": "",
 "prediction": "",
 "parsed_prediction": "",
 "score": "",
 "input_tokens": "",
 "output_tokens": "",
 "subcall_count": "",
 "latency_seconds": "",
 "cost": ""
}
```

Both prediction and parsed_prediction are necessary.

------------------------------------------------------------------------

# Common Benchmarking Mistakes

## Adding task hints

Wrong:

    Classify examples and return counts.

This modifies the benchmark.

------------------------------------------------------------------------

## Wrong parsing

Wrong:

    parsed_prediction:
    human being is more common before date

Correct:

    parsed_prediction:
    more common

------------------------------------------------------------------------

## Numeric exact matching

Wrong:

``` python
return prediction == gold
```

Correct:

``` python
return 0.75 ** abs(error)
```

------------------------------------------------------------------------

# Final Configuration

``` python
MODEL = "openai/gpt-5"

SUBCALL_MODEL = "openai/gpt-5-mini"

MAX_DEPTH = 1

MAX_ITERATIONS = 10

DATASET = "trec_coarse"
```

The benchmark should test the RLM mechanism itself, not a manually
engineered aggregation prompt.
