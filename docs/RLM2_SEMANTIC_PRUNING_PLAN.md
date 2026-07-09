# RLM2 — Semantic Sub-call Pruning (implementation spec)

This is an **implementation prompt/spec**, not code. Follow it top-to-bottom to build a
semantic-pruning variant of RLM in a **completely separate package** (`rlm2` / dist `rlms2`)
so it never touches the shared `rlm/` fork that another contributor uses for the exact-duplicate
telemetry work (see `docs/RLM_PRUNING_ROADMAP.md`, `docs/PHASE1_EXECUTION_PLAN.md`).

The evaluation harness lives in a new notebook `oolong_benchmark/notebooks/nb4_rlm_semantic_pruning.ipynb`,
mirroring `oolong_benchmark/notebooks/nb3_rlm_pruned_fork new.ipynb`.

---

## 1. Objective

When the root model emits a **batch** of sub-calls, prune the batch *before* dispatch:

1. **Semantic dedup (primary, default ON).** Cluster near-identical sub-call prompts by
   OpenAI-embedding cosine similarity. Run **one** representative per cluster; fan its answer
   back to every prompt in the cluster.
2. **Confidence pruning (secondary, default OFF).** Optionally score each surviving prompt's
   expected usefulness with one cheap batched judge call; drop prompts below a threshold
   (default 0.20) and return a sentinel response for those slots.

Both must **preserve list length and positional alignment** of the returned completions —
REPL code that did `results[i]` on the batch must still work.

---

## 2. Hard separation principle

- **Do not edit anything under `rlm/`.** All changes live under a new sibling directory `rlm2/`.
- New importable package name: **`rlm2`**. New distribution name: **`rlms2`**.
- New notebook, new results directory, new telemetry field names — nothing shared with nb3.
- Both packages can be editable-installed side by side: `import rlm` (friend's) and
  `import rlm2` (this work) resolve independently.

---

## 3. Step 0 — Clone and rename the fork into `rlm2/`

Run from repo root (`C:\Users\vshar\OneDrive\Desktop\capstonei`). Bash tool syntax:

```bash
# 3.1 copy the fork, excluding VCS/build/venv cruft
cp -r rlm rlm2
rm -rf rlm2/.git rlm2/.github rlm2/uv.lock rlm2/*.egg-info rlm2/**/__pycache__

# 3.2 rename the inner import package: rlm2/rlm  ->  rlm2/rlm2
mv rlm2/rlm rlm2/rlm2

# 3.3 rewrite internal imports (there are ~25 files referencing `rlm.` / `import rlm`)
grep -rl --include=*.py -e 'from rlm\.' -e 'from rlm import' -e 'import rlm\b' rlm2/rlm2 \
  | xargs sed -i 's/from rlm\./from rlm2./g; s/from rlm import/from rlm2 import/g; s/\bimport rlm\b/import rlm2/g'
```

Then edit `rlm2/pyproject.toml`:
- `name = "rlms"` → `name = "rlms2"`
- Update any `[tool.setuptools] packages` / `package-dir` / `find` entries that name `rlm` so
  they point at the `rlm2` package (grep the file for `rlm` and fix each).
- Keep `openai>=2.14.0` in dependencies (already present — this is our embedding client; **no new
  dependency is required**).

Install and verify isolation:

```bash
pip install -e ./rlm2
python -c "import rlm, rlm2; print(rlm.__file__); print(rlm2.__file__)"   # two distinct paths
```

Acceptance: `import rlm2` works, `rlm2.__file__` points under `.../capstonei/rlm2/rlm2/`, and
`import rlm` still points under `.../capstonei/rlm/rlm/`.

---

## 4. Step 1 — New module `rlm2/rlm2/core/semantic_pruning.py`

Self-contained; no changes to other files depend on its internals beyond the public API below.

### 4.1 Public API

```python
class SemanticPruner:
    def __init__(
        self,
        embed_model: str = "text-embedding-3-small",
        sim_threshold: float = 0.92,          # cosine >= this => same cluster
        confidence_pruning: bool = False,
        confidence_threshold: float = 0.20,
        judge_model: str | None = None,       # cheap model for confidence; falls back to sub-model
        api_key: str | None = None,           # OPENAI_API_KEY if None
    ): ...

    def cluster(self, prompts: list[str]) -> list[int]:
        """Return a list `rep_of[i]` giving, for each prompt index i, the index of the
        cluster representative it maps to (rep_of[i] == i for representatives)."""

    def score_confidence(self, prompts: list[str]) -> list[float]:
        """Return a 0..1 usefulness estimate per prompt. Only called when
        confidence_pruning=True."""
```

### 4.2 `cluster` implementation notes
- Embed all prompts in **one** `OpenAI().embeddings.create(model=embed_model, input=prompts)` call.
- Cosine similarity on L2-normalized vectors. Greedy single-linkage: iterate prompts in order;
  assign prompt `i` to the first existing representative `r` with `cos(i, r) >= sim_threshold`,
  else make `i` a new representative.
- Coerce dict-shaped prompts to their string form before embedding (batches can carry
  `str | dict` per `LMRequest.prompts`).
- Deterministic and pure — no network beyond the single embeddings call.

### 4.3 `score_confidence` implementation notes
- Build one judge prompt listing all candidate sub-call prompts, asking for a JSON array of
  floats in `[0,1]` = "probability this query meaningfully contributes to answering it."
- Send via the **same LM client** the handler already has (cheap sub-model), not a new backend.
- Parse defensively; on any parse failure return `1.0` for all (fail-open — never prune on a
  judge error).

### 4.4 Resilience
- Any exception in embedding/scoring must **fail open**: log and return the identity clustering
  (`rep_of[i] = i`, no pruning). Pruning must never crash a run.

---

## 5. Step 2 — Wire pruning into `LMRequestHandler._handle_batched`

File: `rlm2/rlm2/core/lm_handler.py` (currently around line 84). Insert the prune step
**after** `client = handler.get_client(...)` and **before** building the async tasks.

Algorithm:

1. `prompts = request.prompts`. If `handler.pruner is None` or `len(prompts) <= 1`, behave exactly
   as today (no change).
2. `rep_of = handler.pruner.cluster(prompts)`. Representatives = indices where `rep_of[i] == i`.
3. If `confidence_pruning`: `scores = handler.pruner.score_confidence([prompts[r] for r in reps])`.
   Any representative with `score < confidence_threshold` is marked **killed**.
4. **Dispatch only surviving representatives** (not killed) through the existing
   `run_all()` / semaphore path — unchanged concurrency logic, just a shorter list.
5. **Re-expand to full length**, positionally:
   - representative slot → its own dispatched response;
   - clustered (non-rep) slot → **copy** its representative's response (mark reused);
   - killed slot (and every prompt clustered onto a killed rep) → sentinel
     `RLMChatCompletion(..., response="[pruned: low-confidence sub-call]", error=None)`.
6. Return `LMResponse.batched_success_response(chat_completions=<full-length list>)`.

Keep `handler.record_subcall(...)` behavior intact so any existing exact-duplicate telemetry the
base fork carried still populates; the semantic counts below are **additive**.

---

## 6. Step 3 — Thread config `RLM → LMHandler → handler`

- **`rlm2/rlm2/core/rlm.py`**, `RLM.__init__` (around line 49): add kwargs
  `semantic_pruning: bool = False`, `sim_threshold: float = 0.92`,
  `confidence_pruning: bool = False`, `confidence_threshold: float = 0.20`,
  `embed_model: str = "text-embedding-3-small"`, `judge_model: str | None = None`.
  Default OFF so `rlm2` with no flags == base behavior.
- Where `LMHandler(...)` is constructed (around line 241): if `semantic_pruning`, build a
  `SemanticPruner(...)` and pass it in.
- **`rlm2/rlm2/core/lm_handler.py`**, `LMHandler.__init__`: accept `pruner: SemanticPruner | None = None`,
  store as `self.pruner`. `LMRequestHandler` reaches it via the `handler` arg it already receives.

---

## 7. Step 4 — Telemetry on `UsageSummary`

File: `rlm2/rlm2/core/types.py` (fields near line 83). Add, with defaults and in `to_dict`/`from_dict`:

- `semantic_pruned_subcalls: int = 0` — non-representative prompts whose answer was reused.
- `low_confidence_pruned_subcalls: int = 0` — prompts killed by confidence filter.
- `semantic_clusters_formed: int = 0` — count of clusters with size > 1.

Accumulate these on `LMHandler` (like the existing `duplicate_subcalls`) and surface them in
`get_usage_summary()` around line 280. **Use new field names** — do not reuse the friend's
`duplicate_subcalls*` fields.

---

## 8. Step 5 — Notebook `oolong_benchmark/notebooks/nb4_rlm_semantic_pruning.ipynb`

Copy `oolong_benchmark/notebooks/nb3_rlm_pruned_fork new.ipynb` and change:

- **Title/markdown**: describe semantic pruning + OpenAI embeddings; state it makes no API calls
  until run.
- **Variant guard cell**: assert `import rlm2` resolves under `.../capstonei/rlm2/` (not `rlm/`,
  not site-packages), and that the new telemetry fields exist on `UsageSummary`.
- **Imports**: `from rlm2 import RLM` (not `from rlm import RLM`).
- **Config cell**: add `SEMANTIC_PRUNING = True`, `SIM_THRESHOLD = 0.92`,
  `CONFIDENCE_PRUNING = False`, `CONFIDENCE_THRESHOLD = 0.20`,
  `EMBED_MODEL = "text-embedding-3-small"`. Pass them into `RLM(...)` in `build_rlm_client`.
  Ensure `OPENAI_API_KEY` is loaded from `.env` (embeddings use it; OpenRouter key still drives
  the root/sub models).
- **Results dir**: `RESULTS_DIR = BENCH / 'results/synth/nb4-rlm-semantic-pruning'`.
- **Interpret/summary cells**: add the three new telemetry columns to per-task rows and to the
  overall summary so accuracy/latency/cost/prune-counts can be diffed against nb2 (base) and
  nb3 (exact-dup). Keep the resume/dedup-by-`task_key` and 3-attempt retry logic unchanged.

---

## 9. Caveats to encode as comments in the code

- **Chunk-index false merge (biggest risk).** Prompts differing only in which chunk/index they
  target ("summarize chunk 5" vs "chunk 6") embed almost identically and may be wrongly merged,
  silently dropping real work. Mitigation: keep `sim_threshold` high (≥0.92) and validate on a
  small sample (`MAX_TASKS = 5`) before trusting a full run.
- **Confidence pruning is guesswork** — the judge rates usefulness *without* the underlying data.
  Keep it OFF by default; only enable to measure its separate effect. Always fail-open.
- **Cost of pruning itself**: one embeddings call per batch (+ one judge call if confidence on).
  Net savings must beat that overhead — track it via the new telemetry.

---

## 10. Acceptance criteria

1. `pip install -e ./rlm2` succeeds; `import rlm` and `import rlm2` resolve to distinct paths; no
   file under `rlm/` was modified (`git status` shows changes only under `rlm2/`, `docs/`, and the
   new notebook).
2. `rlm2` with all pruning flags default/off reproduces base RLM behavior.
3. With `SEMANTIC_PRUNING=True` on a 5-task sample: run completes, returned batch lists keep full
   length, telemetry reports non-zero `semantic_clusters_formed` when duplicates exist, and
   accuracy is within noise of nb3 on that sample.
4. Any embedding/judge failure logs and falls through to no-pruning rather than erroring the task.
