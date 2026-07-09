# Oolong: Evaluating Long Context Reasoning and Aggregation Capabilities

A challenging aggregation benchmark for long-context models; full code and eval scripts release coming soon! See the [paper](https://arxiv.org/abs/2511.02817) for details

## Running RLM (local fork) in its own venv

The RLM code in this repo is edited locally in `rlm/` (and its variant `rlm2/`), not installed from PyPI. To run `nb4_rlm_semantic_pruning.ipynb` against your local changes, create a dedicated venv and editable-install the fork into it:

```bash
python -m venv venv_rlm
# Windows:
venv_rlm\Scripts\activate
# macOS/Linux:
source venv_rlm/bin/activate

pip install -r requirements.txt
pip install -e ./rlm          # or: pip install -e ./rlm2
```

`requirements.txt` pulls the PyPI `rlms` package first — the `pip install -e ./rlm` (or `./rlm2`) afterward overrides it so `import rlm` (or `import rlm2`) resolves to your local fork with its changes. Keep venvs isolated per checkout (don't editable-install a second fork into a venv already pointed at the first) to avoid one fork's install silently shadowing the other.

## Running nb4 (`nb4_rlm_semantic_pruning.ipynb`)

Add your OpenRouter key to `.env` at the repo root (never hardcode it):
```
OPENROUTER_API_KEY=sk-or-[your key]
```

Open `oolong_benchmark/notebooks/nb4_rlm_semantic_pruning.ipynb` in Jupyter, select `venv_rlm` as the kernel so it picks up the local fork instead of a stale/PyPI install, then run the cells top to bottom.

## Running the trajectory visualizer

Both `rlm/visualizer` and `rlm2/visualizer` are separate Next.js apps for viewing RLM run logs (the `.jsonl` files under `oolong_benchmark/results/synth/<run>/logs/`). Start either one from its own folder:

```bash
cd rlm/visualizer      # or: cd rlm2/visualizer
npm install            # first time only
npm run dev
```

Open `http://localhost:3000` and upload the log file you want to inspect via the file uploader.
