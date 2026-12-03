#!/usr/bin/env python3
"""
Generate portfolio-ready figures from experiment results.

Usage:
    python scripts/generate_figures.py
    python scripts/generate_figures.py --results_dir results --figures_dir docs/figures
"""
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

SHOTS = [1, 5, 10]
_COLORS = [
    "#2196F3", "#FF5722", "#4CAF50", "#9C27B0",
    "#FFC107", "#00BCD4", "#795548", "#607D8B",
]


def _load_json(path: Path):
    with open(path, "r") as f:
        return json.load(f)


def _save(fig, path: Path, written: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    written.append(str(path))


def _valid_models(all_results: Dict) -> Dict[str, Dict]:
    """Keep only models that have at least one shot entry carrying an 'acc'."""
    valid: Dict[str, Dict] = {}
    if not isinstance(all_results, dict):
        return valid
    for model, per_shot in all_results.items():
        if not isinstance(per_shot, dict):
            continue
        clean = {}
        for shot in SHOTS:
            entry = per_shot.get(f"{shot}-shot")
            if not isinstance(entry, dict) or "acc" not in entry:
                continue
            try:
                acc = float(entry["acc"])
            except (TypeError, ValueError):
                continue
            if not np.isfinite(acc):
                continue
            try:
                ci = float(entry.get("ci95", 0.0))
            except (TypeError, ValueError):
                ci = 0.0
            if not np.isfinite(ci):
                ci = 0.0
            clean[shot] = (acc, ci)
        if clean:
            valid[model] = clean
    return valid


def plot_model_comparison(all_results: Dict, figures_dir: Path, written: List[str]) -> None:
    """Grouped bars over shots with 95% CI error bars (percentages)."""
    models = _valid_models(all_results)
    if not models:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(SHOTS))
    width = 0.8 / len(models)

    for i, (model, per_shot) in enumerate(models.items()):
        accs = np.array([per_shot[s][0] if s in per_shot else np.nan for s in SHOTS]) * 100
        cis = np.array([per_shot[s][1] if s in per_shot else np.nan for s in SHOTS]) * 100
        offset = (i - len(models) / 2 + 0.5) * width
        color = _COLORS[i % len(_COLORS)]

        bars = ax.bar(x + offset, accs, width * 0.9, label=model, color=color, alpha=0.85)
        ax.errorbar(
            x + offset, accs, yerr=np.nan_to_num(cis, nan=0.0),
            fmt="none", color="black", capsize=3, linewidth=1.2,
        )
        for bar, acc in zip(bars, accs):
            if np.isnan(acc):
                continue
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{acc:.1f}", ha="center", va="bottom", fontsize=8,
            )

    ax.set_xlabel("Number of Shots")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Few-Shot Classification Accuracy (5-way)", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}-shot" for s in SHOTS])
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()

    _save(fig, figures_dir / "model_comparison.png", written)


def _collect_histories(results_dir: Path) -> List[tuple]:
    histories = []
    for path in sorted(results_dir.glob("*_history.json")):
        try:
            data = _load_json(path)
        except (OSError, ValueError):
            continue
        history = data.get("history") if isinstance(data, dict) else None
        if not isinstance(history, dict):
            continue
        if not ("train_loss" in history or "val_loss" in history):
            continue
        name = path.name.replace("_history.json", "").replace("_", " ").title()
        histories.append((name, history))
    return histories


def plot_learning_curves(results_dir: Path, figures_dir: Path, written: List[str]) -> None:
    """One subplot per available history (1xN grid)."""
    histories = _collect_histories(results_dir)
    if not histories:
        return

    n = len(histories)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4.2), squeeze=False)
    axes = axes[0]

    for ax, (name, history) in zip(axes, histories):
        train = history.get("train_loss") or []
        val = history.get("val_loss") or []
        n_epochs = max(len(train), len(val))
        epochs = range(1, n_epochs + 1)

        if train:
            ax.plot(epochs, train, color="#2196F3", label="Train Loss", linewidth=2)
        if val:
            ax.plot(epochs, val, color="#FF5722", linestyle="--", label="Val Loss", linewidth=2)

        ax.set_title(name, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Training Curves", fontsize=14, fontweight="bold")
    fig.tight_layout()

    _save(fig, figures_dir / "learning_curves.png", written)


def _first_existing(results_dir: Path, pattern: str) -> Optional[Path]:
    matches = sorted(results_dir.glob(pattern))
    return matches[0] if matches else None


def plot_confusion_matrix(results_dir: Path, figures_dir: Path, written: List[str]) -> None:
    """Confusion matrix from an already-computed <model>_predictions.json."""
    path = _first_existing(results_dir, "*_predictions.json")
    if path is None:
        return
    try:
        data = _load_json(path)
        log_probs = np.asarray(data["log_probs"], dtype=float)
        labels = np.asarray(data["query_labels"], dtype=int)
        if log_probs.ndim != 2 or log_probs.shape[0] != labels.shape[0]:
            return
        preds = log_probs.argmax(axis=1)

        n_classes = int(max(labels.max(), preds.max())) + 1
        cm = np.zeros((n_classes, n_classes), dtype=float)
        for true, pred in zip(labels, preds):
            cm[true, pred] += 1
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)

        class_names = data.get("episode_classes")
        if not isinstance(class_names, Sequence) or len(class_names) != n_classes:
            class_names = [f"Class {i}" for i in range(n_classes)]

        fig, ax = plt.subplots(figsize=(max(7, n_classes * 0.9), max(6, n_classes * 0.75)))
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(range(n_classes))
        ax.set_yticks(range(n_classes))
        ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(class_names, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title("Confusion Matrix (normalized)", fontweight="bold")
        fig.tight_layout()
        _save(fig, figures_dir / "confusion_matrix.png", written)
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return


def plot_tsne_embeddings(results_dir: Path, figures_dir: Path, written: List[str]) -> None:
    """t-SNE scatter from an already-computed <model>_embeddings.npz."""
    path = _first_existing(results_dir, "*_embeddings.npz")
    if path is None:
        return
    try:
        with np.load(path) as data:
            embeddings = np.asarray(data["embeddings"], dtype=float)
            labels = np.asarray(data["labels"]).ravel()
        if embeddings.ndim != 2 or embeddings.shape[0] != labels.shape[0] or len(labels) < 2:
            return

        coords = None
        if len(labels) >= 5:
            try:
                from sklearn.manifold import TSNE

                perplexity = max(2, min(30, len(labels) - 1))
                coords = TSNE(
                    n_components=2, perplexity=perplexity, init="pca",
                    random_state=42, learning_rate="auto",
                ).fit_transform(embeddings)
            except Exception:
                coords = None
        if coords is None:
            centered = embeddings - embeddings.mean(axis=0, keepdims=True)
            u, s, _ = np.linalg.svd(centered, full_matrices=False)
            coords = u[:, :2] * s[:2]

        fig, ax = plt.subplots(figsize=(10, 8))
        unique = np.unique(labels)
        cmap = matplotlib.colormaps["tab20"]
        for i, label in enumerate(unique):
            mask = labels == label
            ax.scatter(
                coords[mask, 0], coords[mask, 1],
                s=25, alpha=0.75, color=cmap(i % 20), label=f"Class {label}",
            )
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.set_title("t-SNE Embedding Visualization", fontweight="bold")
        if len(unique) <= 20:
            ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        _save(fig, figures_dir / "tsne_embeddings.png", written)
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return


def plot_episode_example(results_dir: Path, figures_dir: Path, written: List[str]) -> None:
    """Support/query image grid from an already-computed episode_example.json."""
    path = results_dir / "episode_example.json"
    if not path.exists():
        return
    try:
        data = _load_json(path)
        support = list(data.get("support") or [])
        query = list(data.get("query") or [])
        labels = list(data.get("labels") or [])
        class_names = list(data.get("class_names") or [])
        if not support and not query:
            return

        def _read(path_str):
            img_path = Path(path_str)
            if not img_path.is_absolute():
                img_path = results_dir / img_path
            if not img_path.exists():
                img_path = Path(path_str)
            if not img_path.exists():
                return None
            try:
                return plt.imread(str(img_path))
            except (OSError, ValueError):
                return None

        rows = [("Support", support), ("Query", query)]
        n_cols = max(len(support), len(query))
        if n_cols == 0:
            return

        fig, axes = plt.subplots(2, n_cols, figsize=(2 * n_cols, 4.4), squeeze=False)
        loaded = False
        for row_idx, (row_name, paths) in enumerate(rows):
            for col_idx in range(n_cols):
                ax = axes[row_idx, col_idx]
                ax.axis("off")
                if col_idx >= len(paths):
                    continue
                img = _read(paths[col_idx])
                if img is None:
                    continue
                ax.imshow(img)
                loaded = True
                title = f"{row_name} {col_idx + 1}"
                if row_name == "Query" and col_idx < len(labels):
                    label = labels[col_idx]
                    if isinstance(label, int) and label < len(class_names):
                        title = str(class_names[label])
                    else:
                        title = f"Label {label}"
                ax.set_title(title, fontsize=8)

        if not loaded:
            plt.close(fig)
            return
        fig.suptitle("Few-Shot Episode Example", fontweight="bold")
        fig.tight_layout()
        _save(fig, figures_dir / "episode_example.png", written)
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return


def generate_all(
    results_dir: str = "results",
    figures_dir: str = "docs/figures",
) -> List[str]:
    """Generate all available figures and return the paths written."""
    results_path = Path(results_dir)
    figures_path = Path(figures_dir)
    figures_path.mkdir(parents=True, exist_ok=True)

    written: List[str] = []

    all_results_path = results_path / "all_results.json"
    if all_results_path.exists():
        try:
            all_results = _load_json(all_results_path)
        except (OSError, ValueError):
            all_results = {}
        try:
            plot_model_comparison(all_results, figures_path, written)
        except Exception:
            pass

    for plot_fn in (
        lambda: plot_learning_curves(results_path, figures_path, written),
        lambda: plot_confusion_matrix(results_path, figures_path, written),
        lambda: plot_tsne_embeddings(results_path, figures_path, written),
        lambda: plot_episode_example(results_path, figures_path, written),
    ):
        try:
            plot_fn()
        except Exception:
            pass

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate figures from experiment results")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--figures_dir", type=str, default="docs/figures")
    args = parser.parse_args()

    written = generate_all(args.results_dir, args.figures_dir)
    if not written:
        print("No figures generated (no usable results found).")
        return
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
