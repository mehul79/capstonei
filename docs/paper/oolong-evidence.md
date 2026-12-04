# OOLONG evidence

The project uses OOLONG-Synth TREC-coarse questions. These ask for aggregates across records, including counts and user-level results. The Hugging Face validation runs and older locally regenerated runs use different selections. The notebook numbers below identify experiments, rather than replications of one protocol.

## Notebook inventory and results

| Notebook | Saved evidence |
|---|---|
| [NB1 direct GPT-5](../../notebooks/nb1_direct_gpt5_hf_validation.ipynb) | Configures the Hugging Face validation baseline. No execution output. |
| [Legacy direct GPT-5](../../notebooks/oolong_trec_coarse_gpt5_with_logging.ipynb) | 21/50 on a regenerated local set, with 49 successful executions. The failure stays in the denominator. |
| [NB2 PyPI RLM](../../notebooks/nb2_rlm_base_pypi.ipynb) | GPT-5 root and GPT-5-mini children, medium reasoning. First five 65,536-token questions from one context. Cell 8 reports 3/5, $1.6225 in reported LM costs, 92 mini calls and mean latency 305.54 s. |
| [NB3 GPT-5 fork](../../notebooks/nb3_rlm_pruned_fork.ipynb) | Configures GPT-5 and mini across 64K and 128K, with setup output only. |
| [NB3 DeepSeek fork](../../notebooks/nb3_rlm_pruned_fork%20new.ipynb) | DeepSeek-V4-Pro as root and child at 131,072 tokens. Partial run with seven scored rows, 5/7, 153 child calls and zero exact duplicates. Failed-block salvage appears in three logs. [Result logs](../../oolong_benchmark/results/synth/nb3-rlm-pruned-fork/) |
| [NB4 semantic pruning](../../notebooks/nb4_rlm_semantic_pruning.ipynb) | Same five questions as NB2. Cell 8 reports 5/5, $1.0824 in reported LM costs, 70 mini calls and mean latency 333.26 s. The retrospective judged all 12 recorded reuses across three clusters false. See [architecture notes](architecture.md). |
| [NB5 gated JEV](../../notebooks/nb5_rlm_jev_gated_64k.ipynb) | JEV 1.13 returns structured rows with a 0.85 gate. 3,131 of 4,755 observed results fell through to GPT-5-mini. Credit failures affected 14/20 arm rows, leaving three complete pairs. The printed 68.7% aggregates partial costs and cannot represent savings across the ten planned pairs. |
| [NB6 paired actual RLM](../../notebooks/nb6_actual_rlm_gpt5_mini_vs_jev_64k.ipynb) | Five paired questions from two 65,536-token contexts. GPT-5 medium root for both arms. The mini arm used text responses. JEV 1.14 used a typed interface with no mini fallback. All ten trajectories completed. The runner module is absent from this checkout. |

Four mirrored files match byte for byte (NB1, both NB3 versions and legacy direct). NB2 and NB4 differ at the byte level, but their parsed notebook JSON matches. The remaining notebooks, including the root exploratory notebook, are covered in [transfer evidence](transfer-evidence.md).

## NB6 per-question results

Order follows cell 16. The cell prints rounded pair costs and times. Use the saved aggregate for total costs.

| Pair | Task / context | Score mini / JEV | USD mini / JEV | Seconds mini / JEV | Children mini / JEV |
|---|---|---|---|---|---|
| 1 | Count / 4 | 1 / 0 | 0.5147 / 0.1105 | 1948.2 / 142.9 | 1605 / 13 |
| 2 | User / 3 | 0 / 1 | 0.1352 / 0.1844 | 203.2 / 200.3 | 12 / 10 |
| 3 | User / 4 | 1 / 1 | 0.1751 / 0.0656 | 255.4 / 104.3 | 13 / 2 |
| 4 | Count / 3 | 1 / 1 | 0.5646 / 0.1950 | 2287.0 / 233.7 | 96 / 18 |
| 5 | Count / 4 | 1 / 1 | 0.2826 / 0.1190 | 333.2 / 209.4 | 0 / 9 |

Mini and JEV each scored 4/5. Their recorded costs were $1.672157 and $0.674568, a 59.7% decrease. Mean latency was 1005.42 and 178.12 s, with medians of 333.23 and 200.25 s. Child-call totals were 1,726 and 52. The results measure both the child model and the interface used by the root. Five pairs from two contexts cannot establish accuracy equivalence.

## Historical runs and external reference

- At commit `dcd1231`, `benchmark_with_gpt_mini_OOLONG_report_aligned.ipynb` records 50 local 64K rows, mean score 0.416, mean $0.3242 per row and mean latency 557.59 s.
- At commit `2f225de`, the Gemma snapshot `rlm_oolong_benchmark.ipynb` records 50 local 64K rows, mean score 0.475 and mean $0.0228 per row, under a different scoring procedure. The five-row Gemma 128K summary in the root notebook belongs to a separate run.
- Zhang et al. Table 1 reports published OOLONG scores of 44.0 for direct GPT-5 and 56.0 for depth-one RLM with GPT-5 at 131K. Compare only within that paper's protocol. [Published table](https://arxiv.org/abs/2512.24601v3)
- OOLONG measures aggregation across context records. [Bertsch et al.](https://arxiv.org/abs/2511.02817)
