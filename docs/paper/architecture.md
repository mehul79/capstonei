# Architecture and optimization evidence

## Context and delegation

The RLM root reads long inputs through a persistent Python interpreter. It can inspect slices, aggregate intermediate results in code and send excerpts to child models. This adds root turns and interpreter work. A trajectory can also complete without any child call, as all ten MAUD RLM trajectories did. NB6 changes both the model and the child interface: GPT-5-mini returns text, while JEV 1.14 returns typed answers. NB5 instead tries JEV 1.13 with a confidence gate and calls mini for fall-throughs. [OOLONG evidence](oolong-evidence.md) · [Transfer evidence](transfer-evidence.md)

## Fork instrumentation and recovery

The local fork tracks exact duplicate prompts, cache-read usage and per-call behavior. The failed-block recovery preserves completed bindings after an interpreter exception so the root can use results already obtained. Three saved DeepSeek logs show salvage. The seven scored rows had zero exact duplicates across 153 child calls, so that partial run supplies no observed reuse opportunity for an exact prompt cache. [Phase 1 plan](../PHASE1_EXECUTION_PLAN.md) · [DeepSeek logs](../../oolong_benchmark/results/synth/nb3-rlm-pruned-fork/logs/)

## Semantic reuse and its guard

NB4 embeds prompts in a batch and reuses a representative answer for clustered prompts. The retrospective found that common instructions hid disjoint records. All 12 reuses across three clusters were judged false. Use the 12 in the JSONL and notebook summary where the retrospective prose says 13. The 5/5 final score does not validate those substitutions, and the 22-call difference versus NB2 cannot all be attributed to the 12 recorded reuses. LM costs exclude any unreported embedding spend.

The current guard strips shared prefixes and suffixes, then requires embedding cosine similarity of at least 0.92 and token Jaccard overlap of at least 0.60 on the distinguishing text. The retrospective replay reports zero natural clusters with the guard. This shows what the filter rejected in replay. Guarded end-to-end cost and accuracy remain unmeasured. The optional confidence judge scores surviving representatives for predicted usefulness. The code exists, but there is no saved live result for it. [Pruner](../../rlm2/rlm2/core/semantic_pruning.py) · [Batch handling](../../rlm2/rlm2/core/lm_handler.py) · [Project retrospective](../../context_for_new_ideas.md) ? [NB4 JSONL](../../oolong_benchmark/results/synth/nb4-rlm-semantic-pruning/full_output.jsonl)

## Proposed optimizations

The roadmap proposes exact prompt caching, pruning old interpreter outputs, provider prompt-cache tuning, staged compaction and child budgets. These are proposals. Their potential effects on paid tokens, cache hits, accuracy and tail latency have not been measured in the saved comparisons. [Roadmap](../RLM_PRUNING_ROADMAP.md)
