"""Wall-time estimates for a benchmark matrix, before any GPU time is spent.

Decode on the DGX Spark is bandwidth bound: a BF16 target step reads ~66 GB of weights at
273 GB/s, about 0.24 s, so batch-1 decode tops out near 4 tok/s whatever the speculation
does to it. (The 57 tok/s in docs/results/spark-smoke-001.md is aggregate throughput with
up to 128 sequences in flight, not batch 1.) The numbers in a config's `estimate:` block
are therefore per-batch-size throughputs; replace them with measured ones once the sanity
run has produced its first records (`run_matrix.py --dry-run --results ...`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DEFAULT_ESTIMATE = {
    # Output tok/s of the BF16 target alone, by client concurrency [estimate].
    "baseline_tok_s": {1: 3.5, 4: 13.0, 16: 42.0},
    # Speculative speedup over the baseline at the same concurrency [estimate].
    "spec_speedup": {1: 1.9, 4: 1.7, 16: 1.3},
    # Fraction of max_tokens a request actually generates (thinking mode mostly hits it).
    "output_fraction": 0.95,
    # vllm serve start to healthy: weight load (62 GB), compile, CUDA graphs.
    "server_start_s": 300,
}


@dataclass
class Item:
    label: str
    dataset: str
    batch_size: int
    num_prompts: int
    output_len: int
    repeats: int
    seconds: float


def _lookup(table: dict[Any, float], b: int) -> float:
    table = {int(k): float(v) for k, v in table.items()}
    if b in table:
        return table[b]
    # Nearest configured batch size at or below b, else the smallest.
    lower = [k for k in table if k <= b]
    return table[max(lower)] if lower else table[min(table)]


def tok_s(est: dict[str, Any], batch_size: int, speculative: bool) -> float:
    base = _lookup(est["baseline_tok_s"], batch_size)
    return base * (_lookup(est["spec_speedup"], batch_size) if speculative else 1.0)


def bench_seconds(
    est: dict[str, Any], *, num_prompts: int, output_len: int, batch_size: int, speculative: bool
) -> float:
    tokens = num_prompts * output_len * float(est.get("output_fraction", 1.0))
    return tokens / tok_s(est, batch_size, speculative)


def estimate_plan(
    plan: list[dict[str, Any]], est: dict[str, Any] | None = None, warmup: dict | None = None
) -> tuple[list[Item], float]:
    """`plan` rows: label, speculative, dataset, batch_size, num_prompts, output_len, repeats.

    Adds one server start per distinct label and, if `warmup` ({requests, output_len,
    batch_size}) is given, one warmup pass per server.
    """
    est = {**DEFAULT_ESTIMATE, **(est or {})}
    items = []
    servers: dict[str, bool] = {}
    for row in plan:
        servers.setdefault(row["label"], bool(row["speculative"]))
        s = bench_seconds(
            est,
            num_prompts=row["num_prompts"],
            output_len=row["output_len"],
            batch_size=row["batch_size"],
            speculative=row["speculative"],
        )
        items.append(
            Item(
                row["label"],
                row["dataset"],
                row["batch_size"],
                row["num_prompts"],
                row["output_len"],
                row["repeats"],
                s * row["repeats"],
            )
        )
    total = sum(i.seconds for i in items)
    for spec in servers.values():
        total += float(est["server_start_s"])
        if warmup and warmup.get("requests"):
            total += bench_seconds(
                est,
                num_prompts=warmup["requests"],
                output_len=warmup["output_len"],
                batch_size=warmup["batch_size"],
                speculative=spec,
            )
    return items, total


def fmt_hours(seconds: float) -> str:
    return f"{seconds / 3600:.1f} h"
