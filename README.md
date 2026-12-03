# 🌸 Few-Shot Image Classification — Oxford Flowers 102

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/DangMinhSang/Few-Shot-Image-Classification/actions/workflows/ci.yml/badge.svg)](https://github.com/DangMinhSang/Few-Shot-Image-Classification/actions/workflows/ci.yml)

Few-shot image classification on the [Oxford Flowers 102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) dataset. The project compares three learning strategies on the same data — a supervised **baseline**, a **Siamese network** trained on pairs, and a **Prototypical Network** trained episodically — and evaluates all of them under an identical N-way K-shot protocol.

---

## 📊 Results at a glance

5-way classification accuracy with **95% confidence intervals**, evaluated on the held-out `test` split over 300 episodes. Higher is better.

| Model | 1-shot | 5-shot | 10-shot |
|-------|--------|--------|---------|
| ResNet18 baseline (nearest-prototype) | 93.48 ± 0.68% | 97.75 ± 0.27% | 98.17 ± 0.23% |
| Siamese (contrastive) | 79.36 ± 1.41% | 85.67 ± 1.06% | 86.67 ± 0.99% |
| ProtoNet | 55.96 ± 1.48% | 63.32 ± 1.19% | 65.64 ± 1.28% |
| ProtoNet + support augmentation (15 epochs) | 46.37 ± 1.05% | 53.16 ± 1.06% | 54.23 ± 1.04% |

![Model comparison](docs/figures/model_comparison.png)

> Protocol note: the official Oxford Flowers *train* and *val* splits contain exactly 10 images per class, so ProtoNet is trained with 5-way 5-shot **5-query** episodes and evaluated on the larger *test* split with 15 queries per class. See [Reproducibility](#-reproducibility) for the full protocol.

---

## 🔍 What it does

| Approach | Idea |
|----------|------|
| **Baseline** | Standard ResNet18 supervised classifier over all 102 classes. Evaluated few-shot by nearest-prototype on its feature embeddings. |
| **Siamese** | Learns a metric: embeddings of same-class pairs are pulled together, different-class pairs are pushed apart (contrastive loss with margin). |
| **Prototypical Network** | Episodic meta-training. Each class is represented by the mean of its support embeddings (its *prototype*); queries are classified by distance to prototypes. |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    S[Support set<br/>N-way K-shot] --> E1[Shared encoder<br/>ResNet18 → FC]
    Q[Query set] --> E1
    E1 --> P[Class prototypes<br/>mean of support embeddings]
    E1 --> QE[Query embeddings]
    P --> D[Distance<br/>Euclidean / cosine]
    QE --> D
    D --> SM[Softmax over −distances]
    SM --> L[NLL loss]
```

Prototype of class $c$:

$$p_c = \frac{1}{|S_c|}\sum_{(x_i,y_i)\in S_c} f_\phi(x_i)$$

Query classification:

$$P(y=c \mid x) = \frac{\exp\!\left(-d(f_\phi(x), p_c)\right)}{\sum_{c'} \exp\!\left(-d(f_\phi(x), p_{c'})\right)}$$

---

## 🌺 Dataset

[Oxford Flowers 102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) — 102 flower categories, high intra-class variation.

| Split | Images | Classes | Per class |
|-------|--------|---------|-----------|
| train | 1,020 | 102 | 10 |
| val   | 1,020 | 102 | 10 |
| test  | 6,149 | 102 | ≥ 20 |

Downloaded and re-organized into `class_name/image.jpg` folders by `scripts/download_dataset.py`.

---

## 📦 Installation

```bash
git clone https://github.com/DangMinhSang/Few-Shot-Image-Classification.git
cd Few-Shot-Image-Classification

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
python scripts/download_dataset.py
```

Requires Python 3.10+ and PyTorch 2.0+. Training runs on CPU or CUDA automatically.

---

## 🚀 Quickstart

The showcase configuration runs in roughly 30–45 minutes on a single RTX 3060 Laptop GPU:

```bash
# 1. Train the three models (+ ProtoNet with support augmentation)
python train_baseline.py  --config configs/moderate.yaml
python train_siamese.py   --config configs/moderate.yaml
python train_protonet.py  --config configs/moderate.yaml
python train_protonet.py  --config configs/moderate.yaml --augment_support

# 2. Evaluate every trained model on the test split
python run_experiments.py --config configs/moderate.yaml --skip_training

# 3. Generate figures into docs/figures/
python scripts/generate_figures.py
```

Results land in `results/all_results.json` and `results/comparison_table.csv`.

---

## 🔬 Reproducibility

| | |
|---|---|
| Seed | `42` (Python, NumPy, PyTorch, CUDA) |
| Config | [`configs/moderate.yaml`](configs/moderate.yaml) |
| Training | Baseline 20 epochs · Siamese 20 epochs · ProtoNet 40 epochs × 50 episodes |
| Evaluation | 300 episodes, 5-way, 15 queries/class, `test` split |
| Hardware | NVIDIA RTX 3060 Laptop (6 GB), PyTorch 2.5.1 + CUDA 12.1 |
| Runtime | ~20 minutes (training) + ~25 minutes (evaluation) |

Checkpoints are selected by best validation performance: baseline at epoch 17/20, Siamese at epoch 7/20, ProtoNet at epoch 22/40, and ProtoNet+Augmentation at epoch 10/15 (a shorter run). Every number in this README comes from evaluating these checkpoints on the `test` split with 300 episodes.

---

## 📁 Project structure

```
├── configs/
│   └── moderate.yaml       # Showcase run (~30–45 min)
├── config.yaml             # Full reference configuration
├── src/
│   ├── datasets/           # Flowers dataset, episode sampler, Siamese pairs
│   ├── models/             # Baseline, Siamese, Prototypical networks
│   ├── losses/             # Contrastive, Triplet, Prototypical losses
│   ├── trainers/           # Training loops per model
│   └── utils/              # Config I/O, metrics, seeding, visualization
├── scripts/
│   ├── download_dataset.py
│   ├── evaluate_fewshot.py
│   ├── visualize_results.py
│   └── generate_figures.py
├── tests/                  # Unit tests (CPU, no dataset required)
├── docs/figures/           # Figures embedded in this README
├── notebooks/              # Analysis walkthrough
├── train_baseline.py
├── train_siamese.py
├── train_protonet.py
└── run_experiments.py
```

---

## 🧪 Testing

```bash
pip install pytest ruff
pytest -q
ruff check .
```

Tests cover metric math, loss behaviour, model output shapes, the episode sampler, config loading, and the figure generator. They run on CPU and need no dataset download. GitHub Actions runs them on every push and pull request.

---

## ⚠️ Limitations & roadmap

- **Small training split.** Oxford Flowers provides only 10 images per class for training, so ProtoNet is trained with 5-query episodes. Results are meant to compare methods, not to be a state-of-the-art claim.
- **Moderate evaluation budget.** 300 episodes gives honest confidence intervals without a long run.
- **Roadmap:** longer training and larger backbones; more shots; comparison with MAML / matching networks.

### Scaling up

For longer runs, use the full `config.yaml` (50/50/100 epochs, 600 evaluation episodes) on a Kaggle GPU:

```bash
python run_experiments.py --config config.yaml
```

Then copy `results/all_results.json` and regenerated figures back into the repo.

---

## 🙏 Citation

If you use this code, please cite it as described in [`CITATION.cff`](CITATION.cff):

```bibtex
@software{dang2026fewshot,
  author = {Dang, Minh Sang},
  title  = {Few-Shot Image Classification on Oxford Flowers 102},
  year   = {2026},
  url    = {https://github.com/DangMinhSang/Few-Shot-Image-Classification}
}
```

## 📄 License

Released under the [MIT License](LICENSE).
