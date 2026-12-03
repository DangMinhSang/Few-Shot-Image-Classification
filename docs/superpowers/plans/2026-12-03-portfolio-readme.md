# Portfolio README & Real Results Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the Few-Shot Flower Classification repo into a credible portfolio piece: reproducible environment, real measured results/figures in the README, tests, CI, and community/quality files.

**Architecture:** Fix reproducibility blockers first (missing PyYAML, hard-coded Siamese pair counts, eval split), add zero-dataset unit tests and CI scaffolding, then run a moderate local training/evaluation pass and generate figures into `docs/figures/`, and finally rewrite the README in English around the measured numbers.

**Tech Stack:** Python 3.10+ (local 3.12), PyTorch 2.5.1+cu121, torchvision, PyYAML, pytest, ruff, GitHub Actions, matplotlib.

**Spec:** `docs/superpowers/specs/2026-12-02-portfolio-readme-design.md`

## Global Constraints

- Do not refactor `src/` structure, model math, or training algorithms.
- Do not report invented numbers; every README number comes from `results/all_results.json` or the console table of this run.
- Do not commit checkpoints, raw dataset, or `data/`.
- Figures go in `docs/figures/` (not `results/`, which is gitignored for `*.png`).
- `config.yaml` stays as the full/heavy reference; `configs/moderate.yaml` is the showcase run.
- python target `py39`, ruff line length `100`.
- Seed is `42` everywhere.
- Platform: Windows 11, RTX 3060 Laptop 6 GB, PyTorch 2.5.1+cu121.

## Review Focus

1. **10-shot evaluation on the `val` split (10 images/class) crashes the episode sampler** (`assert len(valid_classes) >= n_way`). Evaluation must read a configurable split and default to `test` (6149 images). Covered by Task 4's sampler constraint test and Task 8's split test.
2. **Fresh `pip install -r requirements.txt` then running any script crashes on `import yaml`.** Covered by Task 2 (requirements test).
3. **CI must run on CPU-only torch and without the dataset.** Covered by Task 6 (CI) and all tests in Tasks 3–5.
4. **`scripts/generate_figures.py` with partial or missing results must skip gracefully, not crash.** Covered by Task 9's partial-results test.
5. **README numbers must match `all_results.json` exactly.** Covered by Task 12's verification step (diff table vs JSON).

---

### Task 1: Project metadata, ruff/pytest config, editor + ignore hygiene

**Files:**
- Create: `pyproject.toml`, `.editorconfig`, `conftest.py`
- Modify: `.gitignore`
- Test: command-based (no unit test)

**Interfaces:**
- Produces: `[tool.ruff]` line-length 100, target `py39`; `[tool.pytest.ini_options]` `testpaths = ["tests"]`; project metadata name `few-shot-flower-classification`.

- [ ] **Step 1: Create `pyproject.toml`**

```toml
[project]
name = "few-shot-flower-classification"
version = "0.1.0"
description = "Few-shot image classification on Oxford Flowers 102 (Baseline, Siamese, Prototypical Networks)"
readme = "README.md"
requires-python = ">=3.9"
license = { text = "MIT" }
authors = [{ name = "Dang Minh Sang" }]

[tool.ruff]
line-length = 100
target-version = "py39"

[tool.ruff.lint]
select = ["E4", "E7", "E9", "F"]
ignore = ["E501"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q"
```

- [ ] **Step 2: Create `.editorconfig`**

```ini
root = true

[*]
charset = utf-8
end_of_line = lf
insert_final_newline = true
trim_trailing_whitespace = true
indent_style = space
indent_size = 4

[*.{yml,yaml,toml,json}]
indent_size = 2

[*.md]
trim_trailing_whitespace = false
```

- [ ] **Step 2b: Create root `conftest.py`**

Ensures `src` and `scripts` are importable when pytest runs from the repo root:

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
```

- [ ] **Step 3: Update `.gitignore`**

Add under `# Python`:

```
.pytest_cache/
.ruff_cache/
```

Add at the end:

```
# Docs figures are tracked
!docs/figures/*.png
```

- [ ] **Step 4: Run ruff and fix autofixable findings**

Run: `python -m ruff check . --fix`
Then: `python -m ruff check .`
Expected: `All checks passed!` (if remaining findings are unused imports, remove them manually in the named file and re-run).

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml .editorconfig conftest.py .gitignore
git commit -m "chore: add project metadata, ruff/pytest config, editorconfig"
```

---

### Task 2: Reproducibility fixes (deps, configs, Siamese pair count)

**Files:**
- Modify: `requirements.txt`, `config.yaml:41-55` (siamese block + evaluation), `train_siamese.py:44-56`
- Create: `configs/moderate.yaml`
- Test: `tests/test_configs.py`

**Interfaces:**
- Produces: `configs/moderate.yaml` with keys `baseline.num_epochs`, `siamese.num_epochs`, `siamese.train_pairs`, `siamese.val_pairs`, `protonet.num_epochs`, `protonet.episodes_per_epoch`, `evaluation.split`.
- Consumes: `src.utils.io.load_config`.

- [ ] **Step 1: Write the failing test**

`tests/test_configs.py`:

```python
from pathlib import Path

from src.utils.io import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_requirements_include_pyyaml_and_drop_unused():
    req = (ROOT / "requirements.txt").read_text().lower()
    assert "pyyaml" in req or "yaml" in req
    for unused in ("albumentations", "opencv-python", "einops"):
        assert unused not in req


def test_moderate_config_has_required_keys():
    cfg = load_config(str(ROOT / "configs" / "moderate.yaml"))
    assert cfg["siamese"]["train_pairs"] == 3000
    assert cfg["siamese"]["val_pairs"] == 600
    assert cfg["baseline"]["num_epochs"] == 20
    assert cfg["siamese"]["num_epochs"] == 20
    assert cfg["protonet"]["num_epochs"] == 40
    assert cfg["protonet"]["episodes_per_epoch"] == 50
    assert cfg["evaluation"]["split"] == "test"


def test_full_config_has_eval_split_and_pair_counts():
    cfg = load_config(str(ROOT / "config.yaml"))
    assert cfg["evaluation"]["split"] == "test"
    assert "train_pairs" in cfg["siamese"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_configs.py -v`
Expected: FAIL (missing `pyyaml`, no `configs/moderate.yaml`).

- [ ] **Step 3: Update `requirements.txt`**

Add `PyYAML>=6.0`; remove `opencv-python`, `albumentations`, `einops`. Keep `wandb` with a comment marking it optional:

```
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.24.0
pandas>=2.0.0
matplotlib>=3.7.0
seaborn>=0.12.0
scikit-learn>=1.3.0
tqdm>=4.65.0
Pillow>=9.5.0
PyYAML>=6.0
```

- [ ] **Step 4: Add `siamese.train_pairs`/`val_pairs` and `evaluation.split` to `config.yaml`**

In the `siamese` block add `train_pairs: 15000` and `val_pairs: 3000`. In the `evaluation` block add `split: test`.

- [ ] **Step 5: Make `train_siamese.py` read pair counts from config**

Replace the hard-coded `n_pairs=15000` / `n_pairs=3000` with:

```python
train_pairs = siamese_cfg.get('train_pairs', 15000)
val_pairs = siamese_cfg.get('val_pairs', 3000)
```

and pass `n_pairs=train_pairs` / `n_pairs=val_pairs`.

- [ ] **Step 6: Create `configs/moderate.yaml`**

Copy `config.yaml` and set: `baseline.num_epochs: 20`, `siamese.num_epochs: 20`, `siamese.train_pairs: 3000`, `siamese.val_pairs: 600`, `protonet.num_epochs: 40`, `protonet.episodes_per_epoch: 50`, `evaluation.n_episodes: 300`, `evaluation.split: test`, `logging.use_wandb: false`. Add header comment: `# Moderate showcase run: ~30-45 min on RTX 3060 Laptop.`

- [ ] **Step 7: Run test to verify it passes**

Run: `pytest tests/test_configs.py -v`
Expected: PASS (3 tests).

- [ ] **Step 8: Commit**

```bash
git add requirements.txt config.yaml configs/moderate.yaml train_siamese.py tests/test_configs.py
git commit -m "fix: reproducible deps, config-driven siamese pairs, moderate config"
```

---

### Task 3: Tests for metrics and losses

**Files:**
- Create: `tests/test_metrics.py`, `tests/test_losses.py`
- Test: themselves

**Interfaces:**
- Consumes: `src.utils.metrics.compute_confidence_interval`, `compute_few_shot_accuracy`; `src.losses.ContrastiveLoss`, `TripletLoss`, `PrototypicalLoss`.

- [ ] **Step 1: Write `tests/test_metrics.py`**

```python
import math

import torch

from src.utils.metrics import compute_confidence_interval, compute_few_shot_accuracy


class _StubSampler:
    def __init__(self):
        self.episodes = [
            {
                "s": torch.zeros(2, 1, 4, 4),
                "sl": torch.tensor([[0], [1]]),
                "q": torch.zeros(2, 1, 4, 4),
                "ql": torch.tensor([0, 1]),
            }
        ]

    def __len__(self):
        return 1

    def __getitem__(self, i):
        class E:
            pass
        e = E()
        d = self.episodes[i % len(self.episodes)]
        e.support_images, e.support_labels = d["s"], d["sl"]
        e.query_images, e.query_labels = d["q"], d["ql"]
        return e


class _StubModel:
    def __init__(self, correct: bool):
        self.correct = correct

    def eval(self):
        return self

    def predict(self, s, sl, q):
        return torch.tensor([0, 1]) if self.correct else torch.tensor([1, 0])


def test_confidence_interval_math():
    values = [1.0, 1.0, 1.0, 1.0]
    mean, ci = compute_confidence_interval(values)
    assert mean == 1.0
    assert ci == 0.0


def test_confidence_interval_half_width():
    values = [0.0, 1.0, 0.0, 1.0]
    _, ci = compute_confidence_interval(values)
    expected = 1.96 * 0.5 / math.sqrt(4)
    assert abs(ci - expected) < 1e-9


def test_few_shot_accuracy_perfect_and_zero():
    acc, ci = compute_few_shot_accuracy(_StubModel(True), _StubSampler(), n_episodes=4)
    assert acc == 1.0 and ci == 0.0
    acc, ci = compute_few_shot_accuracy(_StubModel(False), _StubSampler(), n_episodes=4)
    assert acc == 0.0 and ci == 0.0
```

- [ ] **Step 2: Write `tests/test_losses.py`**

```python
import torch

from src.losses import ContrastiveLoss, PrototypicalLoss, TripletLoss


def test_contrastive_loss_zero_for_close_positive():
    emb = torch.nn.functional.normalize(torch.randn(4, 8), dim=1)
    loss = ContrastiveLoss(margin=1.0)(emb, emb, torch.zeros(4))
    assert loss.item() < 1e-6


def test_contrastive_loss_penalizes_violating_negative():
    a = torch.zeros(1, 4)
    b = torch.ones(1, 4) * 0.1
    loss = ContrastiveLoss(margin=1.0)(a, b, torch.ones(1))
    assert loss.item() > 0.0


def test_triplet_loss_zero_when_ordered():
    a = torch.zeros(2, 4)
    p = torch.ones(2, 4) * 0.1
    n = torch.ones(2, 4) * 2.0
    assert TripletLoss(margin=0.3)(a, p, n).item() == 0.0


def test_prototypical_loss_and_accuracy():
    log_probs = torch.log(torch.tensor([[0.9, 0.1], [0.2, 0.8]]))
    labels = torch.tensor([0, 1])
    crit = PrototypicalLoss()
    assert crit.accuracy(log_probs, labels) == 1.0
    assert crit(log_probs, labels).item() < 1.0
    wrong = torch.tensor([1, 0])
    assert crit.accuracy(log_probs, wrong) == 0.0
```

- [ ] **Step 3: Run tests**

Run: `pytest tests/test_metrics.py tests/test_losses.py -v`
Expected: PASS (8 tests).

- [ ] **Step 4: Commit**

```bash
git add tests/test_metrics.py tests/test_losses.py
git commit -m "test: add metrics and loss unit tests"
```

---

### Task 4: Tests for model shapes, episode sampler, and io

**Files:**
- Create: `tests/test_models.py`, `tests/test_episode_sampler.py`, `tests/test_io.py`
- Test: themselves

**Interfaces:**
- Consumes: `PrototypicalNetwork`, `SiameseNetwork`, `BaselineClassifier` with `pretrained=False`; `EpisodeSampler`; `src.utils.io.save_results/load_results`.

- [ ] **Step 1: Write `tests/test_models.py`**

```python
import torch

from src.models import BaselineClassifier, PrototypicalNetwork, SiameseNetwork


def test_protonet_forward_and_predict_shapes():
    model = PrototypicalNetwork(backbone_name="resnet18", pretrained=False, embedding_dim=32)
    model.eval()
    s = torch.randn(3, 2, 3, 64, 64)
    sl = torch.tensor([[0, 0], [1, 1], [2, 2]])
    q = torch.randn(9, 3, 64, 64)
    with torch.no_grad():
        log_probs, protos = model(s, sl, q)
        preds = model.predict(s, sl, q)
    assert log_probs.shape == (9, 3)
    assert protos.shape == (3, 32)
    assert preds.shape == (9,)


def test_siamese_forward_and_encode():
    model = SiameseNetwork(backbone_name="resnet18", pretrained=False, embedding_dim=16)
    model.eval()
    a = torch.randn(2, 3, 64, 64)
    b = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        e1, e2, d = model(a, b)
        enc = model.encode(a)
    assert e1.shape == e2.shape == enc.shape == (2, 16)
    assert d.shape == (2,)
    assert torch.allclose(enc.norm(dim=1), torch.ones(2), atol=1e-5)


def test_baseline_shapes_and_feature_extraction():
    model = BaselineClassifier(num_classes=7, backbone_name="resnet18", pretrained=False)
    model.eval()
    x = torch.randn(4, 3, 64, 64)
    with torch.no_grad():
        logits = model(x)
        feats = model.extract_features(x)
    assert logits.shape == (4, 7)
    assert feats.shape == (4, 512)
```

- [ ] **Step 2: Write `tests/test_episode_sampler.py`**

```python
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from src.datasets import EpisodeSampler


def _make_split(root: Path, n_classes: int, per_class: int):
    class_to_samples, idx_to_class = {}, {}
    for c in range(n_classes):
        d = root / f"class_{c}"
        d.mkdir(parents=True)
        paths = []
        for i in range(per_class):
            p = d / f"{i}.jpg"
            Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(p)
            paths.append(str(p))
        class_to_samples[c] = paths
        idx_to_class[c] = f"class_{c}"
    return class_to_samples, idx_to_class


def test_episode_shapes_and_labels(tmp_path):
    c2s, i2c = _make_split(tmp_path, n_classes=6, per_class=30)
    sampler = EpisodeSampler(c2s, i2c, n_way=5, k_shot=5, n_query=15, n_episodes=2, image_size=32)
    ep = sampler[0]
    assert ep.support_images.shape == (5, 5, 3, 32, 32)
    assert ep.support_labels.shape == (5, 5)
    assert ep.query_images.shape == (75, 3, 32, 32)
    assert ep.query_labels.shape == (75,)
    assert set(ep.query_labels.tolist()) == {0, 1, 2, 3, 4}
    assert len(ep.class_names) == 5


def test_ten_shot_requires_enough_images_per_class(tmp_path):
    # 10-shot + 15 query needs classes with >= 15 images under the relaxed rule.
    c2s, i2c = _make_split(tmp_path, n_classes=6, per_class=10)
    with pytest.raises(AssertionError):
        EpisodeSampler(c2s, i2c, n_way=5, k_shot=10, n_query=15, n_episodes=1, image_size=32)


def test_sampler_works_when_classes_have_60_images(tmp_path):
    c2s, i2c = _make_split(tmp_path, n_classes=6, per_class=60)
    sampler = EpisodeSampler(c2s, i2c, n_way=5, k_shot=10, n_query=15, n_episodes=1, image_size=32)
    ep = sampler[0]
    assert ep.support_images.shape == (5, 10, 3, 32, 32)
    assert ep.query_images.shape == (75, 3, 32, 32)
```

- [ ] **Step 3: Write `tests/test_io.py`**

```python
from src.utils.io import load_results, save_results


def test_results_round_trip(tmp_path):
    path = tmp_path / "results" / "out.json"
    data = {"ResNet18": {"5-shot": {"acc": 0.5, "ci95": 0.01}}}
    save_results(data, str(path))
    assert load_results(str(path)) == data
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_models.py tests/test_episode_sampler.py tests/test_io.py -v`
Expected: PASS (6 tests).

- [ ] **Step 5: Commit**

```bash
git add tests/test_models.py tests/test_episode_sampler.py tests/test_io.py
git commit -m "test: add model shape, episode sampler, and io tests"
```

---

### Task 5: Evaluation split helper and wiring

**Files:**
- Modify: `src/utils/io.py:8-14` (add helper), `src/utils/__init__.py`, `run_experiments.py:204,229`, `train_protonet.py:129-137`
- Test: `tests/test_configs.py` (append)

**Interfaces:**
- Produces: `get_eval_split(config: Dict[str, Any]) -> str` returning `config["evaluation"]["split"]`, default `"test"`.

- [ ] **Step 1: Write the failing test** (append to `tests/test_configs.py`)

```python
from src.utils.io import get_eval_split


def test_get_eval_split_default_and_value():
    assert get_eval_split({}) == "test"
    assert get_eval_split({"evaluation": {}}) == "test"
    assert get_eval_split({"evaluation": {"split": "val"}}) == "val"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_configs.py::test_get_eval_split_default_and_value -v`
Expected: FAIL with `ImportError` / `cannot import name`.

- [ ] **Step 3: Implement helper**

In `src/utils/io.py`:

```python
def get_eval_split(config: Dict[str, Any]) -> str:
    """Return the evaluation split from config, defaulting to 'test'."""
    return config.get('evaluation', {}).get('split', 'test')
```

Export it from `src/utils/__init__.py`.

- [ ] **Step 4: Wire it into evaluation**

In `run_experiments.py`, replace the single `val_dataset = FlowersDataset(... split='val' ...)` used for evaluation with:

```python
eval_dataset = FlowersDataset(root=data_dir, split=get_eval_split(config), image_size=image_size)
```

and pass `eval_dataset` to `evaluate_baseline_fewshot`, `evaluate_siamese_fewshot`, and `evaluate_protonet`. Import `get_eval_split`.

In `train_protonet.py`, change the final-evaluation dataset to:

```python
eval_base = FlowersDataset(root=data_dir, split=get_eval_split(config), image_size=image_size)
```

and use `eval_base.class_to_samples` / `eval_base.idx_to_class` in the final eval sampler. Import `get_eval_split`.

- [ ] **Step 5: Run tests**

Run: `pytest tests/test_configs.py -v`
Expected: PASS (5 tests).

- [ ] **Step 6: Commit**

```bash
git add src/utils/io.py src/utils/__init__.py run_experiments.py train_protonet.py tests/test_configs.py
git commit -m "fix: evaluate on configurable split (default test) to support 10-shot"
```

---

### Task 6: License, citation, contributing, templates, CI

**Files:**
- Create: `LICENSE`, `CITATION.cff`, `CONTRIBUTING.md`, `.github/ISSUE_TEMPLATE/bug_report.md`, `.github/ISSUE_TEMPLATE/feature_request.md`, `.github/PULL_REQUEST_TEMPLATE.md`, `.github/workflows/ci.yml`
- Test: command-based

**Interfaces:**
- Produces: CI job `test` running `ruff check .` and `pytest -q` on Python 3.10 with CPU torch.

- [ ] **Step 1: Create `LICENSE`** (MIT, `Copyright (c) 2026 Dang Minh Sang`, full standard text)

- [ ] **Step 2: Create `CITATION.cff`**

```yaml
cff-version: 1.2.0
message: "If you use this code, please cite it as below."
title: "Few-Shot Image Classification on Oxford Flowers 102"
authors:
  - family-names: Dang
    given-names: Minh Sang
year: 2026
license: MIT
type: software
```

- [ ] **Step 3: Create `CONTRIBUTING.md`**

Sections: setup (`python -m venv venv`, `pip install -r requirements.txt`, `pytest -q`), style (`ruff check .`), running experiments (`configs/moderate.yaml`), PR expectations (tests pass, one logical change per PR).

- [ ] **Step 4: Create the templates**

`bug_report.md` (what happened / expected / steps / env), `feature_request.md` (motivation / proposal), `PULL_REQUEST_TEMPLATE.md` (summary / changes / testing / checklist).

- [ ] **Step 5: Create `.github/workflows/ci.yml`**

```yaml
name: CI

on:
  push:
  pull_request:

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.10"
      - name: Install CPU torch
        run: pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
      - name: Install deps
        run: pip install -r requirements.txt pytest ruff
      - name: Lint
        run: ruff check .
      - name: Test
        run: pytest -q
```

- [ ] **Step 6: Verify locally**

Run: `python -m ruff check .` and `pytest -q`
Expected: `All checks passed!` and all tests pass.

- [ ] **Step 7: Commit**

```bash
git add LICENSE CITATION.cff CONTRIBUTING.md .github
git commit -m "chore: add license, citation, contributing, templates, and CI"
```

---

### Task 7: Figure generation script

**Files:**
- Create: `scripts/generate_figures.py`
- Test: `tests/test_generate_figures.py`

**Interfaces:**
- Produces: `generate_all(results_dir: str = "results", figures_dir: str = "docs/figures") -> list[str]` returning written file paths.
- Consumes: `results/all_results.json`, `results/*_history.json` (optional), existing `src/utils/visualization.py` helpers.

- [ ] **Step 1: Write the failing test**

`tests/test_generate_figures.py`:

```python
import json
from pathlib import Path

from scripts.generate_figures import generate_all


def _write_results(results_dir: Path):
    results_dir.mkdir(parents=True, exist_ok=True)
    all_results = {
        "ResNet18": {f"{s}-shot": {"acc": 0.4 + 0.05 * s, "ci95": 0.01} for s in (1, 5, 10)},
        "ProtoNet": {f"{s}-shot": {"acc": 0.6 + 0.05 * s, "ci95": 0.01} for s in (1, 5, 10)},
    }
    (results_dir / "all_results.json").write_text(json.dumps(all_results))
    (results_dir / "baseline_history.json").write_text(
        json.dumps({"history": {"train_loss": [1, 0.8, 0.6], "val_loss": [1.1, 0.9, 0.7],
                                "train_acc": [0.5, 0.6, 0.7], "val_acc": [0.45, 0.55, 0.65]}})
    )


def test_generates_comparison_and_curves(tmp_path):
    results_dir = tmp_path / "results"
    figures_dir = tmp_path / "figures"
    _write_results(results_dir)
    written = generate_all(str(results_dir), str(figures_dir))
    names = {Path(p).name for p in written}
    assert "model_comparison.png" in names
    assert "learning_curves.png" in names
    assert all(Path(p).exists() and Path(p).stat().st_size > 0 for p in written)


def test_partial_results_do_not_crash(tmp_path):
    results_dir = tmp_path / "results"
    figures_dir = tmp_path / "figures"
    results_dir.mkdir()
    (results_dir / "all_results.json").write_text(json.dumps({"ResNet18": {}}))
    written = generate_all(str(results_dir), str(figures_dir))
    assert isinstance(written, list)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_generate_figures.py -v`
Expected: FAIL (`ModuleNotFoundError: scripts.generate_figures`). Ensure `scripts/__init__.py` exists (it does).

- [ ] **Step 3: Implement `scripts/generate_figures.py`**

Requirements for the implementation:
- `matplotlib.use("Agg")` before pyplot import.
- Read `all_results.json`; skip any model/shot entry missing `acc`.
- `model_comparison.png`: grouped bars over shots `[1, 5, 10]` with 95% CI error bars (values ×100).
- `learning_curves.png`: plot available `*_history.json` histories (`train_loss`/`val_loss`) in a 1×N subplot grid.
- Optional figures are built from already-computed artifacts and must skip silently when absent (do not reconstruct predictions in this script): `confusion_matrix.png` from `results/<model>_predictions.json`, `tsne_embeddings.png` from `results/<model>_embeddings.npz`, `episode_example.png` from `results/episode_example.json` (all produced by the optional Task 8b step).
- `main()` with argparse `--results_dir`, `--figures_dir`; print each written path.
- Return the list of written paths.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_generate_figures.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add scripts/generate_figures.py tests/test_generate_figures.py
git commit -m "feat: add figure generation script with graceful partial-results handling"
```

---

### Task 8: Download dataset and run moderate training/evaluation

**Files:**
- No source changes; produces `data/`, `checkpoints/`, `results/`.

**Interfaces:**
- Consumes: `configs/moderate.yaml`, all training scripts.
- Produces: `results/all_results.json` with keys `ResNet18`, `Siamese`, `ProtoNet`, `ProtoNet+Aug`.

- [ ] **Step 1: Download dataset**

Run: `python scripts/download_dataset.py`
Expected: prints counts (`train: 1020 images`, `val: 1020 images`, `test: 6149 images`).

- [ ] **Step 2: Train baseline**

Run: `python train_baseline.py --config configs/moderate.yaml`
Expected: finishes 20 epochs; `checkpoints/baseline/best_model.pth` exists.

- [ ] **Step 3: Train Siamese**

Run: `python train_siamese.py --config configs/moderate.yaml`
Expected: finishes 20 epochs; `checkpoints/siamese/best_model.pth` exists.

- [ ] **Step 4: Train ProtoNet (no aug)**

Run: `python train_protonet.py --config configs/moderate.yaml`
Expected: finishes 40 epochs × 50 episodes; `checkpoints/protonet/best_model.pth` exists.

- [ ] **Step 5: Train ProtoNet (support aug)**

Run: `python train_protonet.py --config configs/moderate.yaml --augment_support`
Expected: `checkpoints/protonet_aug/best_model.pth` exists.

- [ ] **Step 6: Evaluate all on test split**

Run: `python run_experiments.py --config configs/moderate.yaml --skip_training`
Expected: comparison table prints; `results/all_results.json` contains all four model keys, each with `1-shot`, `5-shot`, `10-shot`.

- [ ] **Step 7: Verify no NaN / empty values**

Run: `python -c "import json;d=json.load(open('results/all_results.json'));print({k:list(v) for k,v in d.items()} if False else {k: {s: round(v[s]['acc']*100,2) for s in v} for k,v in d.items()})"`
Expected: four models, three shots each, percentages printed.

- [ ] **Step 8: Commit nothing** (artifacts are gitignored). Record the printed table in the working notes for Task 12.

- [ ] **Step 8b (optional): Emit artifacts for richer figures**

If time allows, run a small ad-hoc script that, using the trained ProtoNet checkpoint and the `test` split, writes three artifacts consumed by Task 9:
- `results/protonet_predictions.json` — `{"log_probs": [[...]], "query_labels": [...], "episode_classes": [...]}` for one fixed seeded 5-way episode (uses `EpisodeSampler` with a fixed seed, `n_episodes=1`).
- `results/protonet_embeddings.npz` — `np.savez` of `embeddings` (N×256) and `labels` (N,) for a random subset of `test` images.
- `results/episode_example.json` — `{"support": [paths], "query": [paths], "labels": [...], "class_names": [...]}` for one seeded episode.

If skipped, Task 9 still produces `model_comparison.png` and `learning_curves.png`; the three optional figures are simply absent and must be omitted from the README.


---

### Task 9: Generate committed figures

**Files:**
- Create: `docs/figures/model_comparison.png`, `docs/figures/learning_curves.png`, and optional `tsne_embeddings.png`, `confusion_matrix.png`, `episode_example.png`

**Interfaces:**
- Consumes: `results/`, checkpoints, dataset.

- [ ] **Step 1: Run the generator**

Run: `python scripts/generate_figures.py --results_dir results/ --figures_dir docs/figures/`
Expected: prints each written path.

- [ ] **Step 2: Verify figures exist and are non-trivial**

Run: `python -c "from pathlib import Path;[print(p.name, p.stat().st_size) for p in Path('docs/figures').glob('*.png')]"`
Expected: `model_comparison.png` and `learning_curves.png` present with size > 10 KB.

- [ ] **Step 3: Commit figures**

```bash
git add docs/figures
git commit -m "docs: add result figures generated from moderate run"
```

---

### Task 10: Rewrite README in English (portfolio)

**Files:**
- Modify: `README.md` (full rewrite)

**Interfaces:**
- Consumes: `results/all_results.json`, `docs/figures/*.png`, `configs/moderate.yaml`.

- [ ] **Step 1: Write the README**

Sections in order: title + pitch + badges (Python, PyTorch, MIT, CI); Results at a glance (table with measured 5-way 1/5/10-shot accuracy ± 95% CI from `all_results.json`, embedded `model_comparison.png`); What it does; Architecture (Mermaid) + ProtoNet formula; Dataset (split counts); Installation; Quickstart (drop-in commands with `configs/moderate.yaml`); Reproducibility (seed 42, epochs, 300 eval episodes, test split, hardware RTX 3060 Laptop, approx runtime); Project structure; Testing; Limitations/Roadmap (honest: 10 images/class train split, 300 eval episodes, student project); Citation; License. Only embed figures that exist in `docs/figures/` (never link a missing image). Include a short **Scaling up** note: run the same scripts on a Kaggle GPU with the full `config.yaml`, then copy `results/all_results.json` and figures back.

- [ ] **Step 2: Verify numbers match the JSON**

Run: `python -c "import json;d=json.load(open('results/all_results.json'));print(d)"`
Manually diff every table cell against this output. No estimates.

- [ ] **Step 3: Verify links and images resolve**

Run: `python -c "from pathlib import Path;print([str(p) for p in ['LICENSE','CITATION.cff','docs/figures/model_comparison.png','configs/moderate.yaml'] if not Path(p).exists()])"`
Expected: `[]`.

- [ ] **Step 4: Commit**

```bash
git add README.md
git commit -m "docs: rewrite README as English portfolio with measured results"
```

---

### Task 11: Final verification and cleanup

**Files:**
- No new files.

- [ ] **Step 1: Full test + lint pass**

Run: `pytest -q` and `python -m ruff check .`
Expected: all tests pass; `All checks passed!`.

- [ ] **Step 2: Confirm ignored artifacts are not staged**

Run: `git status --short`
Expected: no `data/`, `checkpoints/`, `*.pth`, or `results/*.png` entries.

- [ ] **Step 3: Review git log**

Run: `git log --oneline -15`
Expected: the commits from Tasks 1–10 in order.

- [ ] **Step 4: Push check (no push without user approval)**

Do not push. Report the branch state and the measured results table to the user.
