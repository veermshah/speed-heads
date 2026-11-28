import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "run_matrix", Path(__file__).parents[1] / "scripts/bench/run_matrix.py"
)
run_matrix = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_matrix)


def test_expand_methods():
    methods = [
        {"method": "baseline"},
        {"method": "eagle3", "num_speculative_tokens": [3, 5]},
        {"method": "dflash", "hf_id": "org/d", "optional": True},
    ]
    out = run_matrix.expand_methods(methods, head="/heads/v0")
    assert [(m["method"], k) for m, k in out] == [
        ("baseline", None),
        ("eagle3", 3),
        ("eagle3", 5),
        ("dflash", None),
    ]
    assert out[1][0]["model"] == "/heads/v0" and out[3][0]["model"] == "org/d"
    no_head = run_matrix.expand_methods(methods, head=None)
    assert [m["method"] for m, _ in no_head] == ["baseline", "dflash"]
