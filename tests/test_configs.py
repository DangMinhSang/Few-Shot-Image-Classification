from pathlib import Path

from src.utils.io import get_eval_split, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_get_eval_split_default_and_value():
    assert get_eval_split({}) == "test"
    assert get_eval_split({"evaluation": {}}) == "test"
    assert get_eval_split({"evaluation": {"split": "val"}}) == "val"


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
