"""Pick the draft length k (M3) from benchmark records.

For each batch size, every eagle3 single-k run is scored by the geometric mean over
datasets of its output tok/s divided by the matching baseline's. The best k per batch size
gives a per-batch-size schedule for vLLM's num_speculative_tokens_per_batch_size, where
batch sizes between two measured ones take the k of the next measured size up
(rows [prev+1, b, k_b]). The best single k maximizes the geometric mean over all cells.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any


def _geomean(xs: list[float]) -> float:
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def speedup_table(records: list[dict[str, Any]]) -> dict[int, dict[int, dict[str, float]]]:
    """{batch_size: {k: {dataset: speedup}}} for single-k eagle3 runs with a baseline."""
    base = {
        (r["dataset"], r["batch_size"]): r["output_tok_s"]
        for r in records
        if r.get("method") == "baseline" and r.get("output_tok_s")
    }
    table: dict[int, dict[int, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for r in records:
        if r.get("method") != "eagle3" or r.get("spec_schedule") or not r.get("output_tok_s"):
            continue
        b0 = base.get((r["dataset"], r["batch_size"]))
        if b0:
            k = int(r["num_speculative_tokens"])
            table[int(r["batch_size"])][k][r["dataset"]] = r["output_tok_s"] / b0
    return {b: dict(ks) for b, ks in table.items()}


def pick_k(records: list[dict[str, Any]]) -> dict[str, Any]:
    table = speedup_table(records)
    if not table:
        raise ValueError("no eagle3 runs with a matching baseline")
    # Every dataset with a baseline must be covered, so a k missing a dataset cannot win.
    datasets = {r["dataset"] for r in records if r.get("method") == "baseline"}
    per_batch = {}
    for b, ks in sorted(table.items()):
        complete = {k: v for k, v in ks.items() if set(v) == datasets}
        if not complete:
            raise ValueError(f"batch {b}: no k has results for every dataset {sorted(datasets)}")
        scores = {k: _geomean(list(v.values())) for k, v in complete.items()}
        best = max(scores, key=lambda k: (scores[k], -k))  # ties go to the smaller k
        per_batch[b] = {"k": best, "speedup": scores[best], "scores": scores}
    all_ks = set.intersection(*(set(v["scores"]) for v in per_batch.values()))
    overall = {k: _geomean([v for b in per_batch for v in table[b][k].values()]) for k in all_ks}
    best_single = max(overall, key=lambda k: (overall[k], -k))
    schedule, prev = [], 0
    for b in sorted(per_batch):
        schedule.append([prev + 1, b, per_batch[b]["k"]])
        prev = b
    acc = {}
    for r in records:
        if r.get("method") == "eagle3" and r.get("acceptance_length") is not None:
            acc.setdefault(int(r["num_speculative_tokens"]), []).append(r["acceptance_length"])
    return {
        "best_single_k": best_single,
        "best_single_k_speedup": overall[best_single],
        "single_k_scores": overall,
        "per_batch": per_batch,
        "schedule": schedule,
        "mean_acceptance_length_by_k": {k: sum(v) / len(v) for k, v in sorted(acc.items())},
    }
