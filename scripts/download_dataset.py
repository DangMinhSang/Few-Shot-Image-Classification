#!/usr/bin/env python3
"""
Prepare Oxford Flowers 102 for this repository.

Two modes:
  1. torchvision (default): download via torchvision into data/ and reorganize.
  2. Kaggle dataset (--dataset-root): reconstruct the official splits from a
     Kaggle dataset that ships the raw images, then organize into class folders.

The Kaggle mode exists because the original Oxford host is very slow in some
regions. It downloads only imagelabels.mat and setid.mat (~1 MB total) to
recover the exact official train/val/test membership.
"""
import argparse
import shutil
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

OXFORD_PREFIX = "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/"
FLOWER_NAMES = [
    'pink_primrose', 'hard-leaved_pocket_orchid', 'canterbury_bells', 'sweet_pea',
    'english_marigold', 'tiger_lily', 'moon_orchid', 'bird_of_paradise', 'monkshood',
    'globe_thistle', 'snapdragon', "colts_foot", 'king_protea', 'spear_thistle',
    'yellow_iris', 'globe-flower', 'purple_coneflower', 'peruvian_lily', 'balloon_flower',
    'giant_white_arum_lily', 'fire_lily', 'pincushion_flower', 'fritillary', 'red_ginger',
    'grape_hyacinth', 'corn_poppy', 'prince_of_wales_feathers', 'stemless_gentian',
    'artichoke', 'sweet_william', 'carnation', 'garden_phlox', 'love_in_the_mist',
    'mexican_aster', 'alpine_sea_holly', 'ruby-lipped_cattleya', 'cape_flower',
    'great_masterwort', 'siam_tulip', 'lenten_rose', 'barbeton_daisy', 'daffodil',
    'sword_lily', 'poinsettia', 'bolero_deep_blue', 'wallflower', 'marigold', 'buttercup',
    'oxeye_daisy', 'common_dandelion', 'petunia', 'wild_pansy', 'primula', 'sunflower',
    'pelargonium', 'bishop_of_llandaff', 'gaura', 'geranium', 'orange_dahlia',
    'pink-yellow_dahlia', 'cautleya_spicata', 'japanese_anemone', 'black-eyed_susan',
    'silverbush', 'californian_poppy', 'osteospermum', 'spring_crocus', 'bearded_iris',
    'windflower', 'tree_poppy', 'gazania', 'azalea', 'water_lily', 'rose', 'thorn_apple',
    'morning_glory', 'passion_flower', 'lotus', 'toad_lily', 'anthurium', 'frangipani',
    'clematis', 'hibiscus', 'columbine', 'desert-rose', 'tree_mallow', 'magnolia',
    'cyclamen', 'watercress', 'canna_lily', 'hippeastrum', 'bee_balm', 'pink_quill',
    'foxglove', 'bougainvillea', 'camellia', 'mallow', 'mexican_petunia', 'bromelia',
    'blanket_flower', 'trumpet_creeper', 'blackberry_lily',
]


def _class_name(label: int) -> str:
    return FLOWER_NAMES[label] if label < len(FLOWER_NAMES) else f'class_{label:03d}'


def _download(url: str, dest: Path):
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {dest.name} ...")
    urllib.request.urlretrieve(url, dest)


def _read_split_ids(meta_dir: Path):
    from scipy.io import loadmat

    labels = loadmat(meta_dir / "imagelabels.mat", squeeze_me=True)["labels"]
    setid = loadmat(meta_dir / "setid.mat", squeeze_me=True)
    # setid keys: trnid, valid, tstid  (1-based image ids)
    return labels, {
        "train": np.asarray(setid["trnid"]).astype(int),
        "val": np.asarray(setid["valid"]).astype(int),
        "test": np.asarray(setid["tstid"]).astype(int),
    }


def _organize(src_index, labels, split_ids, data_dir: Path):
    """Copy images from src_index {image_id: path} into data/<split>/<class>/."""
    for split, ids in split_ids.items():
        split_dir = data_dir / split
        n = 0
        for image_id in ids:
            path = src_index.get(int(image_id))
            if path is None:
                raise FileNotFoundError(f"image {image_id} missing from source dataset")
            label = int(labels[image_id - 1]) - 1  # 1-based labels -> 0-based
            class_dir = split_dir / _class_name(label)
            class_dir.mkdir(parents=True, exist_ok=True)
            dest = class_dir / path.name
            if not dest.exists():
                shutil.copy2(path, dest)
            n += 1
        n_classes = len([d for d in split_dir.iterdir() if d.is_dir()]) if split_dir.exists() else 0
        print(f"  {split}: {n} images, {n_classes} classes")


def prepare_from_torchvision(data_dir: Path):
    import torchvision.datasets as dsets

    for split in ["train", "val", "test"]:
        dataset = dsets.Flowers102(root=str(data_dir), split=split, download=True)
        split_dir = data_dir / split
        for img_path, label in zip(dataset._image_files, dataset._labels):
            class_dir = split_dir / _class_name(label)
            class_dir.mkdir(parents=True, exist_ok=True)
            dest = class_dir / img_path.name
            if not dest.exists():
                shutil.copy2(str(img_path), str(dest))


def prepare_from_kaggle(dataset_root: Path, data_dir: Path, meta_dir: Path):
    meta_dir.mkdir(parents=True, exist_ok=True)
    _download(OXFORD_PREFIX + "imagelabels.mat", meta_dir / "imagelabels.mat")
    _download(OXFORD_PREFIX + "setid.mat", meta_dir / "setid.mat")
    labels, split_ids = _read_split_ids(meta_dir)

    # Build {image_id: path} by scanning the Kaggle dataset.
    index = {}
    for p in dataset_root.rglob("image_*.jpg"):
        stem = p.stem.replace("image_", "")
        index[int(stem)] = p
    print(f"  found {len(index)} images in {dataset_root}")
    if not index:
        # maybe the archive needs extraction
        for tgz in dataset_root.rglob("*.tgz"):
            print(f"  extracting {tgz.name}")
            with tarfile.open(tgz) as t:
                t.extractall(dataset_root)
        for p in dataset_root.rglob("image_*.jpg"):
            index[int(p.stem.replace("image_", ""))] = p
        print(f"  found {len(index)} images after extraction")

    _organize(index, labels, split_ids, data_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/")
    parser.add_argument("--dataset-root", default=None,
                        help="Kaggle dataset root (uses offline split reconstruction)")
    parser.add_argument("--meta-dir", default=".cache/flowers102-meta",
                        help="Where to cache imagelabels.mat / setid.mat")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset_root:
        print("Preparing from Kaggle dataset and official split files...")
        prepare_from_kaggle(Path(args.dataset_root), data_dir, Path(args.meta_dir))
    else:
        print("Downloading Oxford Flowers 102 via torchvision...")
        prepare_from_torchvision(data_dir)

    print(f"\nDataset ready at {data_dir.resolve()}")
    for split in ["train", "val", "test"]:
        split_dir = data_dir / split
        if split_dir.exists():
            classes = [d for d in split_dir.iterdir() if d.is_dir()]
            total = sum(len(list(c.glob("*.jpg"))) for c in classes)
            print(f"  {split}/: {len(classes)} classes, {total} images")


if __name__ == "__main__":
    main()
