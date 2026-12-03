from src.utils.io import load_results, save_results


def test_results_round_trip(tmp_path):
    path = tmp_path / "results" / "out.json"
    data = {"ResNet18": {"5-shot": {"acc": 0.5, "ci95": 0.01}}}
    save_results(data, str(path))
    assert load_results(str(path)) == data
