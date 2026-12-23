"""Build `vllm serve` / `vllm bench serve` commands and normalize their results.

Pure functions, so the exact commands every benchmark runs are unit-tested and logged.
Flag names were checked against vLLM `main` on 2026-11-28 (vllm/benchmarks/serve.py and
vllm/benchmarks/datasets/datasets.py); re-check them when the pinned version changes.

Prompts are rendered with the model's chat template ahead of time and sent to
/v1/completions with --skip-chat-template and add_special_tokens=false (the rendered text
already starts with Nanbeige's BOS, <|im_start|>), so every method sees byte-identical
inputs, including the thinking-mode setting. Re-checked against vLLM 0.34.0
(vllm/benchmarks/serve.py) on 2026-12-21.
"""

from __future__ import annotations

import json
import statistics
from typing import Any

RESULT_FIELDS = {
    "output_tok_s": "output_throughput",
    "request_s": "request_throughput",
    "mean_ttft_ms": "mean_ttft_ms",
    "p99_ttft_ms": "p99_ttft_ms",
    "mean_tpot_ms": "mean_tpot_ms",
    "median_tpot_ms": "median_tpot_ms",
    "p99_tpot_ms": "p99_tpot_ms",
    "mean_itl_ms": "mean_itl_ms",
    "mean_e2el_ms": "mean_e2el_ms",
    "p99_e2el_ms": "p99_e2el_ms",
    "completed": "completed",
    "total_output_tokens": "total_output_tokens",
    "duration_s": "duration",
    "acceptance_length": "spec_decode_acceptance_length",
    "acceptance_rate_pct": "spec_decode_acceptance_rate",
    "num_drafts": "spec_decode_num_drafts",
}
# Lists, aggregated element-wise (median) across repeats.
LIST_FIELDS = {"acceptance_per_pos": "spec_decode_per_position_acceptance_rates"}
# Sent with every benchmark request: the rendered prompt already holds the BOS token.
REQUEST_EXTRA_BODY = {"add_special_tokens": False}


def speculative_config(method: dict[str, Any], k: int | None) -> dict[str, Any] | None:
    """The --speculative-config payload for one method, or None for the baseline.

    A `schedule` of [batch_lo, batch_hi, k] rows becomes vLLM's
    num_speculative_tokens_per_batch_size (config/speculative.py:570, validated in
    v1/spec_decode/dynamic/utils.py:7). vLLM clips each row to num_speculative_tokens,
    so that is set to the largest k in the schedule unless given.
    """
    name = method["method"]
    if name == "baseline":
        return None
    cfg: dict[str, Any] = {"method": name, "model": method["model"]}
    schedule = method.get("schedule")
    if schedule is not None:
        rows = [[int(a), int(b), int(c)] for a, b, c in schedule]
        if not rows or rows[0][0] != 1:
            raise ValueError("a schedule must start at batch size 1")
        cfg["num_speculative_tokens_per_batch_size"] = rows
        k = int(k) if k is not None else max(r[2] for r in rows)
    if k is not None:
        cfg["num_speculative_tokens"] = int(k)
    cfg.update(method.get("extra", {}))
    return cfg


def serve_command(
    model: str,
    *,
    port: int,
    spec: dict[str, Any] | None,
    gpu_memory_utilization: float,
    max_model_len: int,
    max_num_seqs: int,
    seed: int,
    revision: str | None = None,
    extra_args: list[str] | None = None,
) -> list[str]:
    cmd = [
        "vllm",
        "serve",
        model,
        "--port",
        str(port),
        "--seed",
        str(seed),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        str(max_num_seqs),
        "--no-enable-prefix-caching",  # repeats must not get cheaper prompts than run 1
    ]
    if revision and revision != "main":
        cmd += ["--revision", revision]
    if spec is not None:
        cmd += ["--speculative-config", json.dumps(spec, sort_keys=True)]
    return cmd + list(extra_args or [])


def bench_command(
    model: str,
    *,
    port: int,
    dataset_path: str,
    num_prompts: int,
    output_len: int,
    concurrency: int,
    warmups: int,
    seed: int,
    result_dir: str,
    result_filename: str,
    label: str,
) -> list[str]:
    return [
        "vllm",
        "bench",
        "serve",
        "--backend",
        "vllm",
        "--model",
        model,
        "--port",
        str(port),
        "--endpoint",
        "/v1/completions",
        "--dataset-name",
        "custom",
        "--dataset-path",
        dataset_path,
        "--skip-chat-template",
        "--custom-output-len",
        str(output_len),
        "--num-prompts",
        str(num_prompts),
        "--max-concurrency",
        str(concurrency),
        "--request-rate",
        "inf",
        "--num-warmups",
        str(warmups),
        "--temperature",
        "0",
        "--extra-body",
        json.dumps(REQUEST_EXTRA_BODY),
        "--seed",
        str(seed),
        "--percentile-metrics",
        "ttft,tpot,itl,e2el",
        "--metric-percentiles",
        "50,99",
        "--label",
        label,
        "--save-result",
        "--save-detailed",  # per-request outputs, for equality on the served path
        "--result-dir",
        result_dir,
        "--result-filename",
        result_filename,
    ]


def normalize_result(raw: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    rec = dict(context)
    for ours, theirs in RESULT_FIELDS.items():
        rec[ours] = raw.get(theirs)
    for ours, theirs in LIST_FIELDS.items():
        if raw.get(theirs) is not None:
            rec[ours] = list(raw[theirs])
    if rec.get("completed") is not None and context.get("num_prompts") is not None:
        rec["all_completed"] = rec["completed"] == context["num_prompts"]
    return rec


def aggregate_repeats(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Median of repeated runs for every numeric metric, with min and max kept alongside."""
    if not records:
        raise ValueError("no records")
    out = dict(records[0])
    out["repeats"] = len(records)
    for key in RESULT_FIELDS:
        vals = [r[key] for r in records if isinstance(r.get(key), int | float)]
        if not vals:
            continue
        out[key] = statistics.median(vals)
        out[f"{key}_min"] = min(vals)
        out[f"{key}_max"] = max(vals)
    for key in LIST_FIELDS:
        lists = [r[key] for r in records if isinstance(r.get(key), list) and r[key]]
        if lists and len({len(v) for v in lists}) == 1:
            out[key] = [statistics.median(col) for col in zip(*lists, strict=True)]
    if any(r.get("all_completed") is False for r in records):
        out["all_completed"] = False
    return out


def check_record(rec: dict[str, Any], speculative: bool) -> None:
    """Refuse results that would make a table wrong instead of silently logging them."""
    if rec.get("all_completed") is False:
        raise RuntimeError(
            f"only {rec.get('completed')} of {rec.get('num_prompts')} requests completed "
            f"({rec.get('raw_file')})"
        )
    if speculative and not rec.get("num_drafts"):
        raise RuntimeError(f"speculative run produced no drafts ({rec.get('raw_file')})")
