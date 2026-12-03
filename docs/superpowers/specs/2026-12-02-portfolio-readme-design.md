# Design: Professional Portfolio Presentation for Few-Shot Flower Classification

**Date:** 2026-12-02
**Status:** Awaiting approval
**Owner:** Dang Minh Sang

## Intent and why

The repository is a few-shot image classification project (Oxford Flowers 102) used
as a **CV / portfolio piece**. Recruiters will not run the code; they will skim the
README for roughly 30 seconds. "Professional" therefore means:

1. A README that reads as a finished, credible project.
2. Real evidence: measured numbers and figures, not an empty results table.
3. Engineering signals: tests, CI, license, formatting, contributor files.

The repository currently has a good `src/` layout and working training code, but:
- No `LICENSE` although the README badge links to one.
- The results table is entirely `-` (never trained).
- No tests, no CI, no lint/format config, no packaging metadata.
- `requirements.txt` is missing `PyYAML`, so `pip install -r requirements.txt`
  then running any script crashes in `load_config()`.
- Several declared dependencies are never imported (`opencv-python`,
  `albumentations`, `einops`).
- `SiameseDataset` pair count is hard-coded in `train_siamese.py`, so runtime
  cannot be scaled from config.

## Goals

- README in English that presents the project as a finished piece of work.
- A reproducible, quick local training run producing real results and figures.
- The figures committed under `docs/figures/` and embedded in the README.
- Basic tests that pass without downloading the dataset, wired into GitHub Actions.
- Missing community/quality files added (LICENSE, CITATION.cff, CONTRIBUTING,
  issue/PR templates, pyproject with ruff+pytest config, .editorconfig).
- Fix the reproducibility blockers (PyYAML, pair count config, optional deps).

## Non-goals

- No refactor into an installable package / console entry points (rejected option C).
- No change to model mathematics, training algorithms, or experiment semantics.
- No full-length (50/50/100 epoch) training run on this machine.
- No Kaggle execution in this pass; the design leaves a documented path for it.
- No rewrite of `src/` module structure or moving root scripts.

## Anti-goals

- Reporting invented or estimated numbers. Every number in the README must come
  from an actual run in this working tree.
- Making the repo look professional by hiding that it is a student/course project
  — the README states the context honestly.
- Committing large artifacts (checkpoints, raw dataset).

## Constraints

- Trainer epochs are read from YAML config; per-model CLI `--epochs` exists for
  baseline and protonet, but the full runner passes only `--config`.
- `run_experiments.py` evaluates checkpoints at fixed paths:
  `checkpoints/{baseline,siamese,protonet,protonet_aug}/best_model.pth`.
- Oxford Flowers 102 `train` split is 1020 images (10 per class), `val` 1020,
  `test` 6149. Training on the small `train` split is cheap.
- Image pipeline uses torchvision only; `albumentations`/`opencv`/`einops` unused.
- `.gitignore` ignores `results/*.png` and `*.pth`, so figures must live in
  `docs/figures/` and checkpoints stay untracked.
- Platform: Windows 11, RTX 3060 Laptop (6 GB), PyTorch 2.5.1+cu121.

## Approaches considered

**A. Presentation-only.** Rewrite README + add LICENSE/CI/tests, no training.
Fast, but the results table stays empty, which undermines the credibility the
change is meant to create.

**B. Presentation + real results (chosen).** Do A, then run a moderate local
training and evaluation to populate the table and figures with measured values.

**C. B + repackage into a pip-installable package.** Strongest engineering signal
but requires refactoring working code and carries regression risk for little CV
gain relative to B.

B was chosen: for a portfolio, real numbers and figures matter more than a
packaging refactor, and C's risk is not justified.

## Design

### 1. Reproducibility fixes

- `requirements.txt`: add `pyyaml`; keep all runtime deps; move `wandb` to an
  optional extra documented in README. Remove unused `albumentations`,
  `opencv-python`, `einops` (not imported anywhere) — or, if preferred, move them
  to an `requirements-extra.txt`. Default: remove.
- `train_siamese.py`: read `train_pairs` / `val_pairs` from the siamese config
  section (defaults 15000 / 3000), so pair count is config-driven.
- Add `configs/moderate.yaml` (copy of `config.yaml`, tuned for a ~30–45 min run):
  - baseline: 20 epochs
  - siamese: 20 epochs, `train_pairs: 3000`, `val_pairs: 600`
  - protonet: 40 epochs × 50 episodes per epoch
  - evaluation: `n_episodes: 300`, shots `[1, 5, 10]`, 5-way, 15 query
  - `logging.use_wandb: false`
- Keep `config.yaml` as the full/heavy reference config and say so in the README.
- Update `.gitignore` for `.pytest_cache/` and `.ruff_cache/`; ensure
  `docs/figures/*.png` is not ignored.

### 2. Training and evaluation run

Executed locally in this order:

1. `python scripts/download_dataset.py` (creates `data/{train,val,test}/...`).
2. `python train_baseline.py --config configs/moderate.yaml`
3. `python train_siamese.py --config configs/moderate.yaml`
4. `python train_protonet.py --config configs/moderate.yaml`
5. `python train_protonet.py --config configs/moderate.yaml --augment_support`
6. `python run_experiments.py --config configs/moderate.yaml --skip_training`
7. `python scripts/visualize_results.py`

Artifacts: `results/all_results.json`, `results/comparison_table.csv`, learning
curve PNGs. Every reported number is copied from `all_results.json` / the console
table. Hardware, epochs, episodes, and seed (42) are recorded in the README.

### 3. New figure generator

Add `scripts/generate_figures.py` that reads `results/` and writes to
`docs/figures/`:
- `model_comparison.png` — grouped bars with 95% CI error bars.
- `learning_curves.png` — train/val curves per model.
- `tsne_embeddings.png` — t-SNE of ProtoNet embeddings on a held-out subset.
- `confusion_matrix.png` — 5-way episode confusion matrix.
- `episode_example.png` — one 5-way 5-shot episode with support/query grid.

Reuses existing `src/utils/visualization.py` helpers where possible; adds only
what is missing. Deterministic (seeded).

### 4. README (English, portfolio-style)

Sections, in order:
- Title + one-line pitch + badges: Python, PyTorch, MIT license, CI status.
- **Results at a glance**: table of 5-way 1/5/10-shot accuracy ± 95% CI for all
  models, plus `model_comparison.png`. Numbers are real, with the exact run
  conditions stated (seed, epochs, hardware).
- **What this project does / why it is interesting**: the three approaches and
  the few-shot problem framing.
- **Architecture** diagram (Mermaid) + ProtoNet formula.
- **Dataset** (Oxford Flowers 102, splits and counts).
- **Installation** and **Quickstart** (measured commands, `configs/moderate.yaml`,
  note for Windows venv activation).
- **Reproducibility** block: seed, config, hardware, approximate runtime.
- **Project structure** (updated tree).
- **Testing** (`pytest`, what is covered).
- **Roadmap / limitations** (honest: small train split, no full meta-training
  schedule, student project context).
- **Citation** (links CITATION.cff) and **License**.

Vietnamese README is replaced by English (user choice); original Vietnamese
content is preserved in git history.

### 5. Community and quality files

- `LICENSE` — MIT, copyright 2026 Dang Minh Sang.
- `CITATION.cff` — author Dang Minh Sang, title, year 2026.
- `CONTRIBUTING.md` — setup, style, running tests, PR expectations.
- `.github/ISSUE_TEMPLATE/bug_report.md`, `feature_request.md`.
- `.github/PULL_REQUEST_TEMPLATE.md`.
- `.github/workflows/ci.yml` — on push/PR: install CPU torch + deps, run
  `ruff check`, `ruff format --check`, `pytest -q`. Matrix: Python 3.10.
- `pyproject.toml` — `[project]` metadata (name `few-shot-flower-classification`),
  `[tool.ruff]` (line-length 100, target py39), `[tool.pytest.ini_options]`.
- `.editorconfig`.

### 6. Tests (no dataset required)

New `tests/`:
- `test_metrics.py` — confidence-interval math; `compute_few_shot_accuracy` with a
  stub model and stub sampler.
- `test_models.py` — ProtoNet/Siamese/Baseline forward shapes with
  `pretrained=False` on tiny inputs.
- `test_losses.py` — Contrastive, Triplet, Prototypical loss values on synthetic
  tensors (monotonic sanity checks).
- `test_episode_sampler.py` — sampler produces correct support/query shapes and
  label ranges using generated dummy image files in `tmp_path`.
- `test_io.py` — config save/load round-trip; results save/load.

Tests must pass on CPU in CI without network access beyond installing deps.

### 7. Kaggle path (documented, not executed)

README documents scaling: run the same scripts on a Kaggle GPU with the full
`config.yaml`, then copy `results/all_results.json` and figures back. No Kaggle
notebook is added in this pass unless requested.

## Decisions made by the builder (check these while reading)

- Remove unused deps rather than keep them behind an extra file.
- Add `configs/moderate.yaml` instead of editing `config.yaml`, so the full
  reference config survives and both are documented.
- Evaluation uses 300 episodes (not 600) for the moderate run to keep runtime
  sane; the README states this explicitly so numbers are not over-claimed.
- Figures are generated by a new standalone script rather than extending
  `scripts/visualize_results.py`, keeping existing behavior intact.
- CI installs CPU-only torch to keep workflow fast.

## What is left to the implementer

- Exact wording and layout of the English README.
- Precise figure styling consistent with existing matplotlib helpers.
- Any additional tests discovered to be cheap and valuable.
- Whether to keep a `README.vi.md` (default: no).
