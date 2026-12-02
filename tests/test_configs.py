from src.utils.io import get_eval_split


def test_get_eval_split_default_and_value():
    assert get_eval_split({}) == "test"
    assert get_eval_split({"evaluation": {}}) == "test"
    assert get_eval_split({"evaluation": {"split": "val"}}) == "val"
