#!/usr/bin/env python3
"""Generate optional artifacts consumed by scripts/generate_figures.py.

Writes into results/:
  - protonet_predictions.json   : one fixed seeded 5-way episode (log_probs + labels)
  - protonet_embeddings.npz     : embeddings + labels for a subset of the eval split
  - episode_example.json        : support/query image paths for one seeded episode

Usage:
    python scripts/make_artifacts.py --config configs/moderate.yaml \
        --checkpoint checkpoints/protonet/best_model.pth
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.datasets import FlowersDataset
from src.models import PrototypicalNetwork
from src.utils import get_eval_split, load_config, set_seed


def _select_classes(dataset, n_way, rng):
    classes = [c for c, s in dataset.class_to_samples.items() if len(s) >= 20]
    if len(classes) < n_way:
        classes = list(dataset.class_to_samples)
    return rng.sample(classes, n_way)


def main(args):
    config = load_config(args.config)
    set_seed(config["project"].get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = config["dataset"].get("data_dir", "data/")
    image_size = config["dataset"].get("image_size", 224)
    proto_cfg = config.get("protonet", {})
    embedding_dim = proto_cfg.get("embedding_dim", 256)
    n_way = config.get("evaluation", {}).get("n_way", 5)

    split = get_eval_split(config)
    dataset = FlowersDataset(root=data_dir, split=split, image_size=image_size)
    print(f"Using split '{split}': {len(dataset)} images, {dataset.num_classes} classes")

    model = PrototypicalNetwork(
        backbone_name="resnet18", pretrained=False,
        embedding_dim=embedding_dim, distance=proto_cfg.get("distance", "euclidean"),
    )
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device).eval()

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # --- Episode example + predictions (fixed seed, explicit paths) ---
    random.seed(42)
    np.random.seed(42)
    rng = random.Random(42)
    episode_classes = _select_classes(dataset, n_way, rng)

    from PIL import Image

    def _tensor(path):
        return dataset.transform(Image.open(path).convert("RGB"))

    support_paths, query_paths = [], []
    support_tensors, query_tensors = [], []
    for cls in episode_classes:
        samples = dataset.class_to_samples[cls][:20]
        support_paths.append(samples[:5])
        query_paths.append(samples[5:20])
        support_tensors.append(torch.stack([_tensor(p) for p in samples[:5]]))
        query_tensors.extend(_tensor(p) for p in samples[5:20])

    support_images = torch.stack(support_tensors)                 # (n_way, 5, C, H, W)
    support_labels = torch.arange(n_way).unsqueeze(1).repeat(1, 5)  # (n_way, 5)
    query_images = torch.stack(query_tensors)                    # (n_way*15, C, H, W)
    query_labels = torch.arange(n_way).repeat_interleave(15)     # (n_way*15,)

    episode_example = {
        "support": support_paths,
        "query": query_paths,
        "labels": list(range(n_way)),
        "class_names": [dataset.idx_to_class[c] for c in episode_classes],
    }
    with open(results_dir / "episode_example.json", "w") as f:
        json.dump(episode_example, f, indent=2)

    with torch.no_grad():
        log_probs, _ = model(
            support_images.to(device), support_labels.to(device), query_images.to(device)
        )
    predictions = {
        "log_probs": log_probs.cpu().tolist(),
        "query_labels": query_labels.tolist(),
        "episode_classes": [dataset.idx_to_class[c] for c in episode_classes],
    }
    with open(results_dir / "protonet_predictions.json", "w") as f:
        json.dump(predictions, f)

    # --- Embeddings for t-SNE (subset, fixed seed) ---
    all_classes = _select_classes(dataset, min(10, len(dataset.class_to_samples)), rng)
    emb_list, label_list = [], []

    with torch.no_grad():
        for idx, cls in enumerate(all_classes):
            paths = dataset.class_to_samples[cls][:10]
            for p in paths:
                img = dataset.transform(Image.open(p).convert("RGB"))
                img = img.unsqueeze(0).to(device)
                emb = model.encode(img).cpu().numpy()[0]
                emb_list.append(emb)
                label_list.append(idx)
    np.savez(
        results_dir / "protonet_embeddings.npz",
        embeddings=np.stack(emb_list),
        labels=np.array(label_list),
    )
    print(f"wrote artifacts to {results_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/moderate.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/protonet/best_model.pth")
    parser.add_argument("--results_dir", default="results")
    main(parser.parse_args())
