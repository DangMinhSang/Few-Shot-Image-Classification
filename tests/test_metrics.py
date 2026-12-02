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
