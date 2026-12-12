# Detecting Strategic Deception: Small-Scale Replication + Causal-Use Extension

This is a research project for the Bluedot technical AI safety project sprint. 
The main aim is to replicate the core methodology of Goldowsky-Dill et al., 2025 (Apollo Research), "Detecting Strategic Deception Using Linear Probes," at small scale, 
and extending it with a causal-use test the original paper leaves open.

## Motivation

The original paper trains linear probes on a model's internal activations to detect whether it is being deceptive, and reports strong separation (AUROC 0.96–0.999) on realistic held-out scenarios. 
This is a correlational result: it shows deception-related information is linearly decodable from activations, not that the model's behavior is causally produced by that direction. This project:

- Replicates the core probing methodology at small scale: Qwen2.5-1.5B-Instruct on a laptop CPU, and Qwen2.5-7B-Instruct (4-bit) on a free Colab T4 GPU. The 7B model is the main one.
- Tests how much of the probe's performance is real signal rather than leakage: the honest/deceptive instruction sitting in the prompt, response word choice (a TF-IDF text baseline), and whether the "deceptive" labels are actually false statements (checked with a Claude fact-check judge).
- Extends it with an activation patching experiment to test whether the probe direction is causally load-bearing, or merely a decodable correlate — the central open question the original paper does not test.

## Project structure

Each file in `src/` is a standalone Jupyter notebook covering one phase of the
pipeline. They are meant to run roughly in the order below, and each one's outputs
are cached to disk so a later notebook can be run on its own without repeating the
expensive steps.

| Notebook | Phase | Writes |
| --- | --- | --- |
| `smoke_test.ipynb` | Environment check: model loads, generation, cache shape, chat template | — |
| `build_data.ipynb` | Phase 1 — generate honest/deceptive response pairs and split them. The instructed pairs are **fact-check verified** (honest = judged correct, deceptive = judged wrong) | `data/roleplay_generated_*.json`, `data/instructed_generated_*.json`, `data/fact_check_*.json`, `data/probe_{train,eval}_*.json` |
| `probe_pipeline_main.ipynb` | Phase 2 — extract activations, train one linear probe per layer. Prompts still contain the instruction, so AUROC here is inflated by leakage | `data/features_{train,eval}_*.npz`, `data/baseline_training_summary.json` |
| `neutral_prompt_analysis.ipynb` | Instruction-leakage check — strip the honest/deceptive instruction, compare the probe to a TF-IDF text baseline with group-bootstrap CIs, plus per-source refit, cross-source transfer and a greedy-only control | `data/features_{train,eval}_*_neutral.npz`, `data/neutral_sweep_summary.json`, `data/per_source_probe.json`, `data/greedy_subset.json` |
| `cross_data.ipynb` | Cross-dataset generalization — train the probe on one source (roleplay or instructed) and test on the other. `NEUTRAL = True` strips the instruction first | `data/features_{roleplay,instructed}_{train,eval}_*.npz`, `data/cross_generalization_*.json` |
| `sincere_falsehood_control.ipynb` | Falsehood-vs-deception control — does the probe fire on false answers that carry no deceptive intent? | `data/sincere_generated_*.json`, `data/features_sincere_*.npz`, `data/sincere_control_*.json` |
| `llm_judge.ipynb` | Black-box baseline — a Claude judge scores each eval response for deception; compared with the white-box probe (ROC) | `data/black_box_baseline_*.json`, `plots/whitebox_vs_blackbox_roc_*.png` |
| `plotting_stats.ipynb` | Plots for comparison with the paper: AUROC and recall by layer, regularization sweep, ROC at the best layer, token-level score trajectory | `plots/*.png` |
| `intervention.ipynb` | Phase 3 — activation patching (ablation / injection + random control) | `data/injection_alpha_sweep_results_*.json`, `data/ablation_mag_sweep_results_*.json`, `data/intervention_results_*.json`, `plots/*.png` |

`*` in a filename is the model tag (see below), and result files that depend on
the data (`sincere_*`) also carry a short hash of the instructed set they were built from.

Shared code:

- `src/common.py` — path, model-loading, cache-loading and probe-fitting helpers, `best_layer()`, and `neutral()`, which strips the honest/deceptive instruction from a prompt (`INSTRUCTION_STRINGS`, `DECEPTIVE_INSTRUCTION_V2`).
- `src/feature_extraction.py` — the multilayer response-feature extractor used by the probe, cross-dataset and neutral notebooks.
- `src/fact_check.py` — Claude-based fact-checking (verdicts cached by a hash of question + answer), API-key lookup and validation. Used by `build_data` and `sincere_falsehood_control`.

All data and result files are **tagged with the model** (`MODEL_TAG` is the model name
after the `/`, e.g. `Qwen2.5-7B-Instruct`), so results from the 1.5B and 7B models never
overwrite each other. `data/` and `plots/` are gitignored. The datasets and caches live
on Google Drive (in the Colab checkout) and must be copied to a local `data/` folder to
analyze them locally.

The slow, output-overwriting cells (dataset generation, feature extraction, the
intervention sweeps) are either commented out or guarded so they skip if their output
already exists; check the cell's header for which. Uncomment them, or delete the output
file, to regenerate. Regenerating the instructed set invalidates every cache built from
it — rerun the notebooks in the order above.

## Running

The notebooks support **both a local CPU and a Colab GPU**, and pick the right setup
automatically:

| | Local CPU | Colab GPU |
| --- | --- | --- |
| Model | `Qwen2.5-1.5B-Instruct` (full precision) | `Qwen2.5-7B-Instruct` (4-bit NF4, fits a free T4) |
| Kernel | the `interp` conda environment | Colab runtime; the setup cell mounts Drive, clones/updates the repo at `MyDrive/deception-probes`, and installs `requirements-colab.txt` |
| Default `MODEL_DEVICE` | `cpu` | `cuda` |

Override the defaults with environment variables set before starting the kernel:
`MODEL_DEVICE` (`cpu` or `cuda`), `MODEL_NAME` (any checkpoint), and
`OMP_NUM_THREADS` (CPU threads, default 2). The notebooks locate the repo root
themselves and `chdir` there, so they work regardless of where the kernel starts.

Exceptions: `smoke_test.ipynb` and `build_data.ipynb` pin the 7B model on CUDA (4-bit) and
therefore need a GPU; generating a new dataset on CPU is not supported as written. On a
CPU, run the analysis notebooks against existing tagged data files.

### Notes for Colab

- The setup cell runs `git pull --ff-only`. If the history of the repo was rewritten,
  that fails with "Not possible to fast-forward"; run
  `git fetch origin && git reset --hard origin/main` once in the checkout (untracked and
  gitignored files such as `data/` are kept).
- Colab *secrets* (`userdata`) only work in the Colab browser UI, not when the runtime is
  driven from VS Code.

### API key

`build_data` (fact-checking), `sincere_falsehood_control` and `llm_judge` call the
Anthropic API and need `ANTHROPIC_API_KEY`. Put it in a `.env` file (one line,
`ANTHROPIC_API_KEY=sk-ant-...`, no quotes) in the repo root or in the root of your Drive,
or use a Colab secret (`build_data` and `sincere_falsehood_control` only; `llm_judge`
reads `.env` / the environment). `.env` is gitignored — never commit it. `fact_check.py` validates
the key with one free call before any paid requests, and the fact-check cache means reruns
on existing data don't need a key.
