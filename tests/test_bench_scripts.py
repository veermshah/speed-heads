import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/bench/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_check_bench_equality_pairs_runs():
    m = load("check_bench_equality")
    assert m.parse_name("spark-eagle3-k5-gsm8k-b4-n32-r2.json") == {
        "hardware": "spark",
        "method_label": "eagle3-k5",
        "dataset": "gsm8k",
        "batch_size": 4,
        "num_prompts": 32,
        "repeat": 2,
    }
    assert m.parse_name("spark-eagle3-k5-warmup.json") is None
    names = [
        "spark-baseline-gsm8k-b4-n32-r0.json",
        "spark-eagle3-k5-gsm8k-b4-n32-r0.json",
        "spark-eagle3-sched-gsm8k-b4-n32-r0.json",
        "spark-eagle3-k5-gsm8k-b1-n16-r0.json",  # no baseline at b1: not paired
        "spark-eagle3-k5-warmup.json",
    ]
    pairs = m.pair_runs(names)
    assert [(c["method_label"], b, cand) for c, b, cand in pairs] == [
        ("eagle3-k5", names[0], names[1]),
        ("eagle3-sched", names[0], names[2]),
    ]


def test_dump_greedy_sampling_and_prompts():
    m = load("dump_greedy")
    rows = [{"id": str(i), "prompt_token_ids": [i]} for i in range(20)]
    a = m.sample_rows(rows, 5, seed=0)
    assert a == m.sample_rows(rows, 5, seed=0) and len(a) == 5
    assert [int(r["id"]) for r in a] == sorted(int(r["id"]) for r in a)
    assert m.sample_rows(rows, None, 0) == rows and m.sample_rows(rows, 50, 0) == rows
    assert m.engine_prompt(rows[3]) == {"prompt_token_ids": [3]}
    with pytest.raises(ValueError, match="prepare_prompts"):
        m.engine_prompt({"id": "x", "prompt": "text"})
