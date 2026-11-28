import json

import pytest

from speed_heads.bench.vllm_cli import (
    aggregate_repeats,
    bench_command,
    normalize_result,
    serve_command,
    speculative_config,
)


def test_speculative_config():
    assert speculative_config({"method": "baseline"}, None) is None
    cfg = speculative_config({"method": "eagle3", "model": "/heads/v0"}, 5)
    assert cfg == {"method": "eagle3", "model": "/heads/v0", "num_speculative_tokens": 5}


def test_serve_command_only_differs_by_spec_config():
    common = dict(
        port=8000, gpu_memory_utilization=0.85, max_model_len=8192, max_num_seqs=16, seed=0
    )
    base = serve_command("nb", spec=None, **common)
    spec = serve_command("nb", spec={"method": "eagle3", "model": "h"}, **common)
    assert spec[: len(base)] == base
    assert spec[len(base)] == "--speculative-config"
    assert json.loads(spec[len(base) + 1])["method"] == "eagle3"
    assert "--no-enable-prefix-caching" in base


def test_bench_command_is_greedy_and_fixed_concurrency():
    cmd = bench_command(
        "nb",
        port=8000,
        dataset_path="p.jsonl",
        num_prompts=80,
        output_len=1024,
        concurrency=4,
        warmups=8,
        seed=0,
        result_dir="r",
        result_filename="f.json",
        label="x",
    )
    assert cmd[:3] == ["vllm", "bench", "serve"]
    assert cmd[cmd.index("--temperature") + 1] == "0"
    assert cmd[cmd.index("--max-concurrency") + 1] == "4"
    assert "--skip-chat-template" in cmd


RAW = {
    "completed": 80,
    "duration": 40.0,
    "output_throughput": 52.0,
    "request_throughput": 2.0,
    "mean_tpot_ms": 18.0,
    "mean_e2el_ms": 9000.0,
    "spec_decode_acceptance_length": 3.4,
}


def test_normalize_and_aggregate():
    ctx = {"hardware": "spark", "num_prompts": 80}
    recs = [normalize_result({**RAW, "output_throughput": v}, ctx) for v in (50.0, 52.0, 60.0)]
    agg = aggregate_repeats(recs)
    assert agg["output_tok_s"] == 52.0
    assert agg["output_tok_s_min"] == 50.0 and agg["output_tok_s_max"] == 60.0
    assert agg["acceptance_length"] == 3.4 and agg["repeats"] == 3
    assert agg["all_completed"] is True
    recs[1]["all_completed"] = False
    assert aggregate_repeats(recs)["all_completed"] is False
    with pytest.raises(ValueError):
        aggregate_repeats([])


def test_check_record():
    from speed_heads.bench.vllm_cli import check_record

    check_record({"all_completed": True, "num_drafts": 10}, speculative=True)
    check_record({"all_completed": True}, speculative=False)
    with pytest.raises(RuntimeError, match="no drafts"):
        check_record({"all_completed": True, "num_drafts": 0}, speculative=True)
    with pytest.raises(RuntimeError, match="completed"):
        check_record({"all_completed": False, "completed": 70, "num_prompts": 80}, False)
