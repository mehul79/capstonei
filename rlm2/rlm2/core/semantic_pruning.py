"""
Semantic sub-call pruning for rlm2.

When the root model emits a batch of sub-call prompts, this module prunes the
batch before dispatch:

1. Semantic dedup (primary): cluster near-identical prompts by OpenAI-embedding
   cosine similarity. Only one representative per cluster is actually dispatched;
   its answer is fanned back out to every prompt in the cluster.
2. Confidence pruning (secondary, opt-in): score each surviving representative's
   expected usefulness with one cheap batched judge call and drop prompts below
   a threshold.

Wiring (positional re-expansion, dispatch) lives in ``lm_handler.py`` — this
module only implements the pure clustering/scoring logic and must stay
self-contained: any exception here fails open (identity clustering / keep
everything) so a pruning failure can never crash an RLM run.

False-merge defense (the biggest risk, see docs/RLM2_SEMANTIC_PRUNING_PLAN.md §9).
Chunked-aggregation batches ("classify questions 0-199" / "...200-399" / ...)
share a large fixed instruction template and differ only in a chunk marker plus
the actual payload. Two such prompts are DIFFERENT work but embed almost
identically, because (a) the shared template dominates the vector and (b) even
after removing the template, a long list of heterogeneous items averages to the
same genre centroid regardless of the specific items. Merging them silently
drops real work. ``cluster`` defends against this with two independent signals,
both computed on the *distinguishing* content after the shared batch-wide
prefix/suffix is stripped:
  - embedding cosine >= ``sim_threshold`` (catches rephrasing), AND
  - token-level Jaccard overlap >= ``min_lexical_overlap`` (confirms the cores
    are actually the same text, not just the same genre).
On observed trec_coarse runs this cleanly separates true duplicates (Jaccard
~1.0) from same-genre-different-content false merges (Jaccard ~0.28), with a ~3x
margin — so no fragile ``sim_threshold`` bump is needed. The gate is deliberately
conservative (it will decline to merge a genuine paraphrase whose wording
differs a lot); that is the right trade because a false merge corrupts the
answer while a missed merge only costs one extra sub-call.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from typing import Any

logger = logging.getLogger(__name__)


def _prompt_to_text(prompt: str | dict[str, Any]) -> str:
    """Coerce a batch prompt (str or dict-shaped message) to a string for embedding."""
    if isinstance(prompt, str):
        return prompt
    try:
        return json.dumps(prompt, default=str, sort_keys=True)
    except Exception:
        return str(prompt)


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _common_prefix_len(texts: list[str]) -> int:
    """Length of the longest character prefix shared by every string in ``texts``."""
    if not texts:
        return 0
    lo, hi = min(texts), max(texts)  # only lexicographic extremes can bound the LCP
    i = 0
    while i < len(lo) and lo[i] == hi[i]:
        i += 1
    return i


def _strip_shared_affixes(texts: list[str]) -> list[str]:
    """Remove the batch-wide longest common prefix and suffix from every string.

    This targets template domination: chunked-aggregation prompts share a big
    fixed instruction header (and sometimes footer), so stripping it leaves only
    the distinguishing content (chunk marker + payload) to embed/compare. If
    stripping would leave an empty/whitespace-only core for some item (it equals
    the shared affixes entirely — degenerate), that item keeps its full text.
    """
    if len(texts) <= 1:
        return list(texts)
    p = _common_prefix_len(texts)
    s = _common_prefix_len([t[::-1] for t in texts])
    out = []
    for t in texts:
        end = len(t) - s
        core = t[p:end] if end > p else ""
        out.append(core if core.strip() else t)
    return out


def _token_set(s: str) -> set[str]:
    """Lowercased alphanumeric token set, for cheap lexical-overlap comparison."""
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 1.0
    return len(a & b) / len(union)


def _extract_json_array(text: str) -> str:
    """Pull the first top-level JSON array out of a model response.

    Judge models often wrap output in markdown fences or add a sentence before/
    after the array; this strips down to `[...]` so json.loads has a chance.
    """
    match = re.search(r"\[.*\]", text, flags=re.DOTALL)
    if match is None:
        raise ValueError("No JSON array found in judge response")
    return match.group(0)


class SemanticPruner:
    """
    Clusters/scores a batch of sub-call prompts. Pure logic only — does not
    dispatch any LM calls itself except the one embeddings call (and, when
    confidence_pruning is on, the one judge call passed a client to use).
    """

    def __init__(
        self,
        embed_model: str = "text-embedding-3-small",
        sim_threshold: float = 0.92,
        confidence_pruning: bool = False,
        confidence_threshold: float = 0.20,
        judge_model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        min_lexical_overlap: float = 0.6,
    ):
        self.embed_model = embed_model
        self.sim_threshold = sim_threshold
        self.confidence_pruning = confidence_pruning
        self.confidence_threshold = confidence_threshold
        self.judge_model = judge_model
        # Lexical-overlap gate: two prompts merge only if BOTH their embedding
        # cosine >= sim_threshold AND the token Jaccard of their distinguishing
        # (boilerplate-stripped) cores >= this. Blocks same-genre-different-
        # content false merges (Jaccard ~0.28) while keeping true duplicates
        # (Jaccard ~1.0). Set to 0.0 to disable the gate (pure embedding dedup).
        self.min_lexical_overlap = min_lexical_overlap
        # Defaults to a direct OpenAI account (OPENAI_API_KEY, base_url=None ->
        # api.openai.com). Pass base_url="https://openrouter.ai/api/v1" with an
        # OpenRouter key to route embeddings through OpenRouter instead — it
        # proxies the same embedding models without needing separate OpenAI
        # billing.
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self._base_url = base_url
        self._openai_client = None

    def _get_openai_client(self):
        if self._openai_client is None:
            from openai import OpenAI

            self._openai_client = OpenAI(api_key=self._api_key, base_url=self._base_url)
        return self._openai_client

    def cluster(self, prompts: list[str | dict[str, Any]]) -> list[int]:
        """Return `rep_of[i]`: the index of the cluster representative prompt i
        maps to (rep_of[i] == i for representatives).

        The batch-wide shared prefix/suffix (fixed instruction template) is
        stripped first, and both the embeddings and the lexical-overlap gate are
        computed on the resulting distinguishing *cores* — so a large common
        template can't inflate similarity. Then greedily assigns each prompt (in
        order) to the first existing representative for which BOTH
        cosine(core) >= sim_threshold AND token-Jaccard(core) >=
        min_lexical_overlap; else makes it a new representative. The lexical gate
        is what blocks same-genre-different-content false merges that embeddings
        alone cannot (see module docstring). Fails open (identity clustering,
        i.e. no pruning) on any embedding error.
        """
        n = len(prompts)
        identity = list(range(n))
        if n <= 1:
            return identity

        try:
            texts = [_prompt_to_text(p) for p in prompts]
            # Compare/embed only the distinguishing content, not the shared template.
            cores = _strip_shared_affixes(texts)
            client = self._get_openai_client()
            response = client.embeddings.create(model=self.embed_model, input=cores)
            embeddings = [item.embedding for item in response.data]
        except Exception:
            logger.exception(
                "SemanticPruner.cluster: embedding call failed, falling back to no pruning"
            )
            return identity

        token_sets = [_token_set(c) for c in cores]
        rep_of = list(range(n))
        representatives: list[int] = []
        for i in range(n):
            matched_rep = None
            for rep in representatives:
                cos = _cosine(embeddings[i], embeddings[rep])
                if cos < self.sim_threshold:
                    continue
                # Lexical confirmation: the cores must actually share content,
                # not merely be the same genre/length. This is the guard against
                # chunked-aggregation false merges.
                if _jaccard(token_sets[i], token_sets[rep]) < self.min_lexical_overlap:
                    continue
                matched_rep = rep
                break
            if matched_rep is None:
                representatives.append(i)
                rep_of[i] = i
            else:
                rep_of[i] = matched_rep
        return rep_of

    def score_confidence(
        self,
        prompts: list[str | dict[str, Any]],
        judge_client: Any = None,
    ) -> list[float]:
        """Return a 0..1 usefulness estimate per prompt via one batched judge call.

        Only meaningful when confidence_pruning=True. ``judge_client`` is the
        LM client to send the judge prompt through (the caller wires in the
        handler's existing cheap sub-model client — no new backend is created
        here). Fails open (returns 1.0 for everything, i.e. prune nothing) on
        any call or parse failure, or if no judge_client is given.
        """
        n = len(prompts)
        fail_open = [1.0] * n
        if n == 0:
            return []
        if judge_client is None:
            return fail_open

        texts = [_prompt_to_text(p) for p in prompts]
        judge_prompt = (
            "You are scoring a batch of sub-queries about to be dispatched to sub-agents. "
            "Each sub-agent will independently try to answer its query using a large "
            "document it has not seen yet. For each query below, estimate the probability "
            "(0 to 1) that answering it will meaningfully contribute to solving the overall "
            "task. Respond with ONLY a JSON array of floats, one per query, in the same "
            "order as the queries below. No other text.\n\n"
            + "\n".join(f"{i}. {text}" for i, text in enumerate(texts))
        )
        try:
            response = judge_client.completion(judge_prompt)
            scores = json.loads(_extract_json_array(response))
            if not isinstance(scores, list) or len(scores) != n:
                return fail_open
            return [float(min(1.0, max(0.0, float(s)))) for s in scores]
        except Exception:
            logger.exception(
                "SemanticPruner.score_confidence: judge call failed, failing open"
            )
            return fail_open
