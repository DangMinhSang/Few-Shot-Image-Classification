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
