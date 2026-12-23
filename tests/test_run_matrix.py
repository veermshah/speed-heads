import importlib.util
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("run_matrix", ROOT / "scripts/bench/run_matrix.py")
run_matrix = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_matrix)


def test_expand_methods():
    methods = [
        {"method": "baseline"},
        {"method": "eagle3", "num_speculative_tokens": [3, 5]},
        {"method": "dflash", "hf_id": "org/d", "optional": True},
    ]
    out = run_matrix.expand_methods(methods, head="/heads/v0")
    assert [(m["method"], k, label) for m, k, label in out] == [
        ("baseline", None, "baseline"),
        ("eagle3", 3, "eagle3-k3"),
        ("eagle3", 5, "eagle3-k5"),
        ("dflash", None, "dflash"),
    ]
    assert out[1][0]["model"] == "/heads/v0" and out[3][0]["model"] == "org/d"
    no_head = run_matrix.expand_methods(methods, head=None)
    assert [m["method"] for m, _, _ in no_head] == ["baseline", "dflash"]


def test_bench_configs_give_dflash_its_trained_draft_length():
    for name in ("spark-m4", "matrix"):
        cfg = yaml.safe_load((ROOT / f"configs/bench/{name}.yaml").read_text())
        methods = [m for m in cfg["methods"] if m["method"] == "dflash"]
        [(m, k, label)] = run_matrix.expand_methods(methods, head=None)
        assert (k, label) == (7, "dflash")
        assert run_matrix.speculative_config(m, k)["num_speculative_tokens"] == 7


def test_expand_schedule_uses_max_k_and_own_label():
    methods = [{"method": "eagle3", "schedule": [[1, 1, 5], [2, 4, 4], [5, 16, 3]]}]
    [(m, k, label)] = run_matrix.expand_methods(methods, head="/h")
    assert (k, label, m["model"]) == (5, "eagle3-sched", "/h")


def test_resolve_picks():
    methods = [
        {"method": "baseline"},
        {"method": "eagle3", "num_speculative_tokens": "from_pick"},
        {"method": "eagle3", "schedule": "from_pick", "label": "eagle3-sched"},
    ]
    pick = {"best_single_k": 4, "schedule": [[1, 1, 5], [2, 16, 4]]}
    out = run_matrix.resolve_picks(methods, pick)
    assert out[1]["num_speculative_tokens"] == [4]
    assert out[2]["schedule"] == [[1, 1, 5], [2, 16, 4]]
    flat = run_matrix.resolve_picks(methods, {"best_single_k": 4, "schedule": [[1, 16, 4]]})
    assert len(flat) == 2  # a one-k schedule would repeat the single-k run
    with pytest.raises(ValueError, match="--pick"):
        run_matrix.resolve_picks(methods, None)


def test_num_prompts_per_batch_and_resume():
    ds = {"n": 80, "max_tokens": 1024, "n_by_batch": {1: 16, 4: 32}}
    assert [run_matrix.num_prompts_for(ds, b) for b in (1, 4, 16)] == [16, 32, 80]
    cfg = {"datasets": {"mtbench": ds}, "batch_sizes": [1, 4, 16], "repeats": 3}
    methods = run_matrix.expand_methods(
        [{"method": "baseline"}, {"method": "eagle3", "num_speculative_tokens": [3]}], "/h"
    )
    plan = run_matrix.plan_cells(cfg, methods, "spark", None, set())
    assert len(plan) == 6 and plan[0]["num_prompts"] == 16
    done = run_matrix.done_cells(
        [
            {
                "hardware": "spark",
                "method": "baseline",
                "method_label": "baseline",
                "dataset": "mtbench",
                "batch_size": 1,
                "num_prompts": 16,
                "output_len": 1024,
            },
            # an incomplete run is redone
            {
                "hardware": "spark",
                "method": "eagle3",
                "method_label": "eagle3-k3",
                "dataset": "mtbench",
                "batch_size": 1,
                "num_prompts": 16,
                "output_len": 1024,
                "all_completed": False,
            },
        ]
    )
    left = run_matrix.plan_cells(cfg, methods, "spark", None, done)
    assert len(left) == 5
    assert ("baseline", 1) not in {(c["label"], c["batch_size"]) for c in left}
    only = run_matrix.plan_cells(cfg, methods, "spark", ["eagle3-k3"], set())
    assert {c["label"] for c in only} == {"eagle3-k3"}


def test_tokenize_mismatches():
    rows = [
        {"id": "a", "prompt": "x y", "prompt_token_ids": [1, 2]},
        {"id": "b", "prompt": "x z", "prompt_token_ids": [1, 3]},
    ]
    vocab = {"x": 1, "y": 2, "z": 4}
    assert run_matrix.tokenize_mismatches(rows, lambda s: [vocab[w] for w in s.split()]) == ["b"]
    with pytest.raises(ValueError, match="prompt_token_ids"):
        run_matrix.tokenize_mismatches([{"id": "c", "prompt": "x"}], lambda s: [])


@pytest.mark.parametrize("name", ["spark-sanity", "spark-m3", "spark-m4", "matrix"])
def test_bench_configs_plan_and_respect_spark_memory(name, capsys):
    cfg = yaml.safe_load((ROOT / f"configs/bench/{name}.yaml").read_text())
    assert cfg["hardware"]["spark"]["gpu_memory_utilization"] <= 0.70
    pick = {"best_single_k": 4, "schedule": [[1, 1, 5], [2, 4, 4], [5, 16, 3]]}
    methods = run_matrix.expand_methods(run_matrix.resolve_picks(cfg["methods"], pick), "/h")
    labels = [label for _, _, label in methods]
    assert len(labels) == len(set(labels)), "method labels must be unique"
    plan = run_matrix.plan_cells(cfg, methods, "spark", None, set())
    assert plan and all(c["num_prompts"] > 0 for c in plan)
    for ds in cfg["datasets"].values():
        for b in cfg["batch_sizes"]:
            assert run_matrix.num_prompts_for(ds, b) <= ds["n"]
