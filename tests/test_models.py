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
