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
