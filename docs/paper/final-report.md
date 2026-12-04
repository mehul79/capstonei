# Typed delegation in recursive language models

Capstone conference draft · OOLONG-Synth and full-contract MAUD

## Abstract

A recursive language model (RLM) lets a root model inspect long input through a Python interpreter and delegate work to child models. We compare text and typed delegation on five paired 65,536-token OOLONG-Synth questions. Both configurations answered four correctly, with different misses. The typed configuration used 59.7% less recorded spend and averaged 178 s per question versus 1,005 s. A semantic-reuse audit found false matches in all 12 recorded substitutions. In a separate five-contract MAUD pilot, every arm scored 5/5 and neither RLM arm delegated.

## 1. Paired OOLONG experiment

OOLONG tests aggregation across records [1]. NB6 used five TREC-coarse validation questions drawn from two contexts. Both arms used a GPT-5 root at medium reasoning and could inspect their inputs through Python. One used GPT-5-mini text responses. The other used JEV 1.14 typed responses without a mini fallback. All ten trajectories completed. This is a comparison of configurations because the child model and its interface changed together.

![Grouped bars of per-question OOLONG cost](figures/oolong-paired-cost.png)

**Figure 1.** Recorded USD per question, in NB6 cell 16 order. An asterisk marks an incorrect answer. JEV cost less on four of five questions.

Mini and JEV cost $1.672157 and $0.674568 in total. Mean latency was 1,005.42 and 178.12 s, with medians of 333.23 and 200.25 s. Mini made 1,726 child calls and JEV made 52. Pair 1 alone accounted for 1,605 mini calls, about 93% of that arm's total. The JEV arm missed that counting question. The mini arm missed the user question in pair 2. Five pairs sharing two contexts yield a descriptive comparison with substantial uncertainty about accuracy at scale.

<!-- pagebreak -->

## 2. Semantic reuse and failed runs

NB2 and NB4 used the same first five 64K questions from a single context, with a GPT-5 root and GPT-5-mini children. The PyPI baseline scored 3/5. The semantic-pruning fork scored 5/5. Reported LM costs were $1.6225 and $1.0824, child calls were 92 and 70, and mean latencies were 305.54 and 333.26 s, respectively. The cost fields cover reported LM charges. They do not establish all-in savings after embedding charges.

NB4 grouped prompts by embedding similarity and reused the representative answer. The project retrospective judged all 12 logged reuses across three clusters false because shared instructions hid disjoint records. The final answers could still be correct. The updated guard strips shared affixes and requires cosine similarity of at least 0.92 and token Jaccard overlap of at least 0.60. The retrospective reports zero natural clusters in replay with the guard. Guarded end-to-end accuracy and spend remain unmeasured.

The local fork preserves completed bindings when a Python block raises an exception. Three logs show this recovery during a partial 128K DeepSeek run. Its seven scored rows yielded 5/7 and 153 child calls with zero exact duplicates. The optional confidence judge for semantic pruning has no saved live result. Exact prompt caching, observation pruning and child budgets remain roadmap items.

NB5 tried JEV 1.13 structured responses with a 0.85 confidence gate. It fell through to mini 3,131 times in 4,755 observed decisions. Credit failures affected 14 of 20 arm rows, leaving three complete pairs. Incomplete billing prevents a ten-pair savings estimate.

## 3. Historical and published comparisons

The legacy direct GPT-5 run scored 21/50 on a regenerated local set, with 49 successful executions. An earlier report-aligned RLM run on 50 local 64K rows averaged 0.416 score, $0.3242 per row and 557.59 s. A separate Gemma snapshot on 50 local 64K rows averaged 0.475 and $0.0228 per row with different scoring. The current direct Hugging Face validation notebook has no saved result.

Zhang et al. report 44.0 for direct GPT-5 and 56.0 for depth-one GPT-5 RLM at 131K in their Table 1 [2]. The published scores and the local pilot use different protocols.

Project sources: [OOLONG evidence](oolong-evidence.md) · [Architecture](architecture.md)

<!-- pagebreak -->

## 4. Transfer to full contracts

MAUD annotates deal points in merger agreements [3]. The pilot gave each arm one question on each of five full original contracts, from 53,263 to 64,363 tokens. Standard MAUD provides the relevant clause. Here direct GPT-5 took the contract inline, while both RLM arms read it through Python. Each arm answered all five correctly.

![Bar charts of MAUD cost and latency](figures/maud-cost-latency.png)

**Figure 2.** Total billed cost for five contracts and mean latency per contract. Mini and JEV were available as children, but the root made all model calls in both RLM arms. Four interpreter errors occurred in the JEV-enabled runs, and all five trajectories completed.

The JEV-enabled arm cost 48.6% less than direct GPT-5 and took about 3.5 times as long on average. Zero child calls across ten RLM trajectories means the cost difference cannot estimate a JEV delegation effect. The MAUD follow-ups for bundled questions and longer contracts have no saved outputs. SNIAH+ has a written one-example smoke test. CUAD [4] provides study designs and a simulation with no empirical benchmark results in this checkout. The JEV and MAUD runner modules are absent, so the saved notebook outputs are the evidence for those pilots.

## 5. Conclusion

Typed delegation reduced recorded costs and latency in the paired OOLONG pilot. The two arms missed different questions and shared only two contexts, so the observed 4/5 tie does not establish accuracy equivalence. The pruning audit shows that similar instructions can hide different evidence. MAUD shows that an available child model can go unused throughout an evaluation.

## References

[1] Bertsch et al. [OOLONG: Evaluating long context reasoning and aggregation capabilities](https://arxiv.org/abs/2511.02817).

[2] Zhang, Kraska, and Khattab. [Recursive language models, v3](https://arxiv.org/abs/2512.24601v3), Table 1.

[3] Wang et al. [MAUD: An expert-annotated legal NLP dataset for merger agreement understanding](https://aclanthology.org/2023.emnlp-main.1019/).

[4] Hendrycks et al. [CUAD: An expert-annotated NLP dataset for legal contract review](https://arxiv.org/abs/2103.06268).

Project source: [Transfer evidence](transfer-evidence.md)
