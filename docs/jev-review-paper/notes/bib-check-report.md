# Reference check for ref.bib

Checked 21 entries on 2026-11-29. OK: 17, CHECK: 1, NOT FOUND: 0, WEB: 3.

OK means at least two independent databases found the paper and agree with your entry, so it was replaced with clean BibTeX that a second database confirms. CHECK means something in your entry is wrong, or only one database confirms it. NOT FOUND means no matching paper was found anywhere, so check it by hand. WEB means a website or software entry. Paper databases do not list these, so only the link was checked. UNCHECKED means the entry could not be parsed, so it was not looked up; fix its syntax.

## Needs your attention

### CHECK: `zhang2024infty`

- Your entry: "Bench: Extending Long Context Evaluation Beyond 100K Tokens", Zhang; Chen; Hu; Xu; ..., 2024
- Closest real paper: "∞Bench: Extending Long Context Evaluation Beyond 100K Tokens", Zhang; Chen; Hu; Xu; ..., 2024, Proceedings of the 62nd Annual Meeting of the Association for Computational L... (found in Crossref)
- Confirmed by: Crossref, DBLP, OpenAlex, Semantic Scholar, arXiv
- Problem: the venue differs (yours says 2023.12.15ARR; the databases list Proceedings of the 62nd Annual Meeting of the Association...; Proceedings of the conference - Association for Computati...; Volume 1)
- Links: [Google Scholar](https://scholar.google.com/scholar?hl=en&q=%22%E2%88%9EBench%3A+Extending+Long+Context+Evaluation+Beyond+100K+Tokens%22) | [Crossref](https://doi.org/10.18653/v1/2024.acl-long.814) | [DOI](https://doi.org/10.18653/v1/2024.acl-long.814)

Suggested replacement (from Crossref):

```bibtex
@inproceedings{zhang2024infty,
  author    = {Zhang, Xinrong and Chen, Yingfa and Hu, Shengding and Xu, Zihang and Chen, Junhao and Hao, Moo and Han, Xu and Thai, Zhen and Wang, Shuo and Liu, Zhiyuan and Sun, Maosong},
  title     = {∞Bench: Extending Long Context Evaluation Beyond 100{K} Tokens},
  booktitle = {Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  pages     = {15262--15277},
  publisher = {Association for Computational Linguistics},
  year      = {2024},
  doi       = {10.18653/v1/2024.acl-long.814}
}
```

## All entries

| Status | Key | Title | Confirmed by | BibTeX from | Notes |
|---|---|---|---|---|---|
| WEB | `hochenbaum2026jev` | Jev (System One) sub-calls for Recursive Language Models | - | yours | the url in the entry works |
| WEB | `hochenbaum2026rlmjev` | rlm-jev: Jev decision-model tools for Recursive Language Models | - | yours | the url in the entry works; lookup trouble: Semantic Scholar did not answer |
| WEB | `typesafe2026jev` | Jev model documentation | - | yours | the url in the entry works; lookup trouble: Semantic Scholar did not answer |
| OK | `zhang2025rlmblog` | Recursive Language Models | DBLP, OpenAlex, Semantic Scholar | DBLP | same paper as zhang2025recursive; you may want to merge these keys |
| OK | `zhang2025recursive` | Recursive Language Models | DBLP, OpenAlex, Semantic Scholar, arXiv | DBLP | same paper as zhang2025rlmblog; you may want to merge these keys |
| OK | `bertsch2025oolong` | Oolong: Evaluating Long Context Reasoning and Aggregation Capabilities | DBLP, OpenAlex, Semantic Scholar, arXiv | DBLP |  |
| OK | `chen2025browsecomp` | BrowseComp-Plus: A More Fair and Transparent Evaluation Benchmark o... | DBLP, OpenAlex, Semantic Scholar, arXiv | DBLP |  |
| CHECK | `zhang2024infty` | Bench: Extending Long Context Evaluation Beyond 100K Tokens | Crossref, DBLP, OpenAlex, Semantic Scholar, arXiv | yours |  |
| OK | `khattab2023dspy` | DSPy: Compiling Declarative Language Model Calls into Self-Improvin... | DBLP, OpenAlex, Semantic Scholar, arXiv | DBLP | a published version exists (ICLR), and the new BibTeX cites it |
| OK | `guo2017on` | On Calibration of Modern Neural Networks | DBLP, Semantic Scholar, arXiv | yours | a published version exists (ICML), and the new BibTeX cites it; the DBLP record describes a different version (Proceedings of the 34th International Conferenc..., 2017) from the one your entry cites, which arXiv also lists, so your entry was kept as it is |
| OK | `zhao2021calibrate` | Calibrate Before Use: Improving Few-Shot Performance of Language Mo... | DBLP, OpenAlex, Semantic Scholar, arXiv | yours | a published version exists (ICML), and the new BibTeX cites it; the DBLP record describes a different version (Proceedings of the 38th International Conferenc..., 2021) from the one your entry cites, which arXiv also lists, so your entry was kept as it is |
| OK | `chen2023frugalgpt` | FrugalGPT: How to Use Large Language Models While Reducing Cost and... | DBLP, OpenAlex, arXiv | yours | a published version exists (TMLR), and the new BibTeX cites it; the DBLP record describes a different version (Trans. Mach. Learn. Res., 2024) from the one your entry cites, which arXiv also lists, so your entry was kept as it is; lookup trouble: Semantic Scholar did not answer |
| OK | `liu2023lost` | Lost in the Middle: How Language Models Use Long Contexts | Crossref, DBLP, OpenAlex, arXiv | yours | the Crossref record describes a different version (Transactions of the Association for Computation..., 2024) from the one your entry cites, which arXiv also lists, so your entry was kept as it is; lookup trouble: Semantic Scholar did not answer |
| OK | `geifman2017selective` | Selective Classification for Deep Neural Networks | DBLP, Semantic Scholar, arXiv | yours | a published version exists (NeurIPS), and the new BibTeX cites it; the DBLP record describes a different version (Advances in Neural Information Processing Syste..., 2017) from the one your entry cites, which arXiv also lists, so your entry was kept as it is |
| OK | `williams2017a` | A Broad-Coverage Challenge Corpus for Sentence Understanding throug... | Crossref, DBLP, OpenAlex, Semantic Scholar, arXiv | yours | a published version exists (NAACL), and the new BibTeX cites it; the DBLP record describes a different version (Proceedings of the 2018 Conference of the North..., 2018) from the one your entry cites, which arXiv also lists, so your entry was kept as it is |
| OK | `zhang2025qwen3` | Qwen3 Embedding: Advancing Text Embedding and Reranking Through Fou... | DBLP, OpenAlex, Semantic Scholar, arXiv | DBLP |  |
| OK | `packer2023memgpt` | MemGPT: Towards LLMs as Operating Systems | DBLP, OpenAlex, Semantic Scholar, arXiv | DBLP |  |
| OK | `wang2024executable` | Executable Code Actions Elicit Better LLM Agents | DBLP, OpenAlex, Semantic Scholar, arXiv | yours | a published version exists (ICML), and the new BibTeX cites it; the DBLP record describes a different version (Forty-first International Conference on Machine..., 2024) from the one your entry cites, which arXiv also lists, so your entry was kept as it is |
| OK | `hsieh2024ruler` | RULER: What's the Real Context Size of Your Long-Context Language M... | DBLP, Semantic Scholar, arXiv | DBLP |  |
| OK | `yao2022react` | ReAct: Synergizing Reasoning and Acting in Language Models | DBLP, OpenAlex, Semantic Scholar, arXiv | yours | a published version exists (ICLR), and the new BibTeX cites it; the DBLP record describes a different version (The Eleventh International Conference on Learni..., 2023) from the one your entry cites, which arXiv also lists, so your entry was kept as it is |
| OK | `schick2023toolformer` | Toolformer: Language Models Can Teach Themselves to Use Tools | Crossref, DBLP, OpenAlex, Semantic Scholar, arXiv | yours | a published version exists (NeurIPS), and the new BibTeX cites it; the DBLP record describes a different version (Advances in Neural Information Processing Syste..., 2023) from the one your entry cites, which arXiv also lists, so your entry was kept as it is |

## Google Scholar links

- `zhang2025rlmblog`: https://scholar.google.com/scholar?hl=en&q=%22Recursive+Language+Models%22
- `zhang2025recursive`: https://scholar.google.com/scholar?hl=en&q=%22Recursive+Language+Models%22
- `bertsch2025oolong`: https://scholar.google.com/scholar?hl=en&q=%22Oolong%3A+Evaluating+Long+Context+Reasoning+and+Aggregation+Capabilities%22
- `chen2025browsecomp`: https://scholar.google.com/scholar?hl=en&q=%22BrowseComp-Plus%3A+A+More+Fair+and+Transparent+Evaluation+Benchmark+of+Deep-Research+Agent%22
- `zhang2024infty`: https://scholar.google.com/scholar?hl=en&q=%22%E2%88%9EBench%3A+Extending+Long+Context+Evaluation+Beyond+100K+Tokens%22
- `khattab2023dspy`: https://scholar.google.com/scholar?hl=en&q=%22DSPy%3A+Compiling+Declarative+Language+Model+Calls+into+Self-Improving+Pipelines%22
- `guo2017on`: https://scholar.google.com/scholar?hl=en&q=%22On+Calibration+of+Modern+Neural+Networks%22
- `zhao2021calibrate`: https://scholar.google.com/scholar?hl=en&q=%22Calibrate+Before+Use%3A+Improving+Few-shot+Performance+of+Language+Models%22
- `chen2023frugalgpt`: https://scholar.google.com/scholar?hl=en&q=%22FrugalGPT%3A+How+to+Use+Large+Language+Models+While+Reducing+Cost+and+Improving+Performance%22
- `liu2023lost`: https://scholar.google.com/scholar?hl=en&q=%22Lost+in+the+Middle%3A+How+Language+Models+Use+Long+Contexts%22
- `geifman2017selective`: https://scholar.google.com/scholar?hl=en&q=%22Selective+Classification+for+Deep+Neural+Networks%22
- `williams2017a`: https://scholar.google.com/scholar?hl=en&q=%22A+Broad-Coverage+Challenge+Corpus+for+Sentence+Understanding+through+Inference%22
- `zhang2025qwen3`: https://scholar.google.com/scholar?hl=en&q=%22Qwen3+Embedding%3A+Advancing+Text+Embedding+and+Reranking+Through+Foundation+Models%22
- `packer2023memgpt`: https://scholar.google.com/scholar?hl=en&q=%22MemGPT%3A+Towards+LLMs+as+Operating+Systems%22
- `wang2024executable`: https://scholar.google.com/scholar?hl=en&q=%22Executable+Code+Actions+Elicit+Better+LLM+Agents%22
- `hsieh2024ruler`: https://scholar.google.com/scholar?hl=en&q=%22RULER%3A+What%27s+the+Real+Context+Size+of+Your+Long-Context+Language+Models%3F%22
- `yao2022react`: https://scholar.google.com/scholar?hl=en&q=%22ReAct%3A+Synergizing+Reasoning+and+Acting+in+Language+Models%22
- `schick2023toolformer`: https://scholar.google.com/scholar?hl=en&q=%22Toolformer%3A+Language+Models+Can+Teach+Themselves+to+Use+Tools%22
