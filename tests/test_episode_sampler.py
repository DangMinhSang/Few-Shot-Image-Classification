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
    c2s, i2c = _make_split(tmp_path, n_classes=6, per_class=60)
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
