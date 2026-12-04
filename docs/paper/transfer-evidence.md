# What the legal and retrieval experiments establish

Cell numbers below count markdown and code cells, starting at one. The MAUD pilot retains execution outputs. The SNIAH+ notebook retains a written account of one run. The other legal notebooks provide study designs or simulations. The checked-in results directory contains only the synth runs.

## MAUD full-contract pilot

Each arm answered the same question about each of five distinct merger contracts. The direct GPT-5 arm read the entire contract in its prompt. Both recursive language model (RLM) arms used GPT-5 to inspect the contract through a persistent Python interpreter. One could call GPT-5-mini for text answers. The other could call JEV 1.14 for typed answers. Both could finish without delegation. The five inputs contained 53,263 to 64,363 tokens. The experiment used original contracts and test annotations. Standard MAUD supplies the relevant clause. [Notebook, cells 1, 5, 7 and 8](../../notebooks/nb7_maud_full_contract_pilot.ipynb)

| Configuration | Correct | Total billed USD | Mean seconds per question | Root calls | Child calls |
|---|---:|---:|---:|---:|---:|
| GPT-5 direct | 5/5 | 0.406021 | 14.35 | 5 | 0 |
| GPT-5 with mini available | 5/5 | 0.243030 | 54.10 | 18 | 0 |
| GPT-5 with JEV available | 5/5 | 0.208765 | 50.00 | 17 | 0 |

Cell 8 marks all 15 costs complete. Its per-question table records four interpreter errors across the JEV-enabled runs, although all five trajectories completed. The JEV-enabled configuration cost 48.6% less than direct GPT-5 and took about 3.5 times as long on average. The root handled every question in both RLM arms, so these runs cannot estimate the effect of changing the child model. Five correct answers also leave no observed accuracy gap to explain. [Trajectory table and summary, cell 8](../../notebooks/nb7_maud_full_contract_pilot.ipynb)

Two follow-ups ask what makes the root delegate. Both retain zero execution outputs and set the paid-run flag to false.

| Notebook | Question | Design and interpretation |
|---|---|---|
| [Multiple questions, cells 1 and 2](../../notebooks/nb8_maud_organic_delegation.ipynb) | Does asking more questions make delegation useful? | Five other contracts, 24 distinct questions per contract across at least four categories. Each arm answers all 24 in one trajectory. The 120 planned answers share just five contracts. Report cost per contract and per answer. |
| [Longer contracts, cells 1 and 2](../../notebooks/nb9_maud_large_contracts.ipynb) | Does document length alone elicit delegation? | Target the five longest eligible original contracts within 100,000 to 262,144 tokens. One question per contract. The length limits are selection criteria, with no measured accuracy, latency or spend. |

The notebooks import project modules called maud_pilot, maud_bundle and maud_large_contracts. These modules and the MAUD request logs are absent from this checkout. The pilot's per-question table is the closest available evidence to the original requests.

## SNIAH+ retrieval and the risk of merging different answers

The project extends a single-needle retrieval task. It concatenates eight source haystacks, plants ten four-digit codes at different depths, adds 120 decoy numbers, and requests the codes and their sum. Measuring with the GPT-5 tokenizer matters here. The notebook reports roughly 8,236 tokens for one source haystack labeled 32,768. The saved markdown describes one approximately 70,000-token example. The ten-example configuration has no saved output. [Task construction and smoke-test account, cells 1, 2, 6 and 9](../../notebooks/SNIAH_Benchmark.ipynb)

| One reported example | Codes recovered | Exact sum | USD | Seconds | Child calls |
|---|---:|---|---:|---:|---:|
| Direct GPT-5 | 10/10 | Yes | 0.151 | 91 | 0 |
| Base RLM | 5/10 | No | 0.315 | 466 | 8 |
| RLM with semantic pruning | 7/10 | No | 0.344 | 619 | 22 |

The pruner merged zero prompts in the reported trajectory. The root checked different candidate numbers in different excerpts. The higher recall in the third row cannot be attributed to a merge. A separate diagnostic divided the same text into 24 chunks and applied one repeated extraction question. The notebook reports 22 merges. Fourteen paired a chunk containing a code with one containing none, in either direction. The diagnostic checked only whether each chunk contained any code. Two chunks with different codes could pass that check. It did not measure end-to-end answer accuracy under forced chunking. No executable output or raw log for either result accompanies this checkout. [Written results and diagnostic code, cells 2 and 24](../../notebooks/SNIAH_Benchmark.ipynb)

## CUAD clause detection

The benchmark configures ten contracts at evenly spaced length percentiles. For each contract the model lists which of 41 clause categories occur. The scorer computes precision and recall from the predicted and gold sets, counts invented names against precision, and averages contract-level F1. The three arms all use GPT-5-mini. They receive the contract inline, through a Python variable, or in a file accessible to Prime Intellect's nano-rlm. The two RLM arms differ in implementation and context access. An observed difference would cover both. The notebook has no saved execution outputs or corresponding local result rows. Its text refers to older GPT-5-root runs whose model and directory differ. [Benchmark, cells 1, 5, 7, 10 and 16](../../notebooks/CUAD_Benchmark.ipynb)

The PhaseBio and Ceres case study configures the same arms and exposes disagreements for the 82 contract-category pairs. It also has no saved output. The case study can support a qualitative error analysis once the predictions and gold sets are available. In both notebooks, the runner path is under oolong_benchmark/notebooks, while this checkout stores the helper in the top-level notebooks directory. [Case study, cells 5, 7 and 23](../../notebooks/CUAD_CaseStudy.ipynb) · [Runner](../../notebooks/run_nano_rlm.py)

The expected-results notebook simulates 30 contracts with GPT-4o-mini. The reported 18.6% sub-call reduction, 9.6% lower cost and 1.5 percentage point accuracy loss follow from the simulator's inputs. They provide no empirical evidence about pruning. Its introductory text cites prior GPT-5-mini accuracy values of 68%, 79% and 76%, but the linked benchmark scores F1 and compares nano-rlm in its third arm. The underlying records for those cited accuracies are absent. Keep them out of the empirical comparison. [Simulator configuration, assumptions and output, cells 3 to 5 and 16](../../notebooks/expected_results.ipynb)

## Earlier configurable OOLONG notebook

The root notebook selects GPT-5, initializes a GPT-5-mini child, and lists 50 validation tasks in the 65,536-token bucket. The execution-loop cell has no saved output. The analysis cell raises a NameError. A later saved summary points to a Gemma directory and reports a mean score of 80.0% and mean cost of $0.0212 for five 128K tasks. The saved error analysis names a relative-frequency question where the model predicted zero and the gold label was one. This mismatch in model, context and denominator prevents attributing those summary statistics to the configured GPT-5 run. The code also stores total API calls, including root calls, in a field named subcall_count. [Configuration, data, evaluation and stale summary, cells 3, 7, 9, 11, 13, 15 and 19](../../benchmark_with_gpt_mini.ipynb)
