"""Results tables generated from benchmark logs.

Every row in a published table comes from a JSONL record written by a benchmark run.
Speedup is computed against the baseline (no speculation) record that matches on every
setting that changes the work done: hardware, dataset, batch size, precision, served
model and revision, output length, prompt count, prompt-file hash and vLLM version. A row without a
matching baseline is reported with no speedup rather than silently dropped.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

MATCH_KEYS = (
    "hardware",
    "dataset",
    "batch_size",
    "precision",
    "model",
    "revision",
    "output_len",
    "num_prompts",
    "prompt_set_sha",
    "vllm_version",
)


def _key(r: dict[str, Any]) -> tuple:
    return tuple(r.get(k) for k in MATCH_KEYS)


def add_speedups(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    baselines: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r.get("method") == "baseline":
            baselines[_key(r)].append(r)
    for k, rows in baselines.items():
        if len(rows) > 1:
            where = dict(zip(MATCH_KEYS, k, strict=True))
            raise ValueError(f"multiple baseline records for {where}")

    out = []
    for r in records:
        row = dict(r)
        base = baselines.get(_key(r))
        if base and row.get("output_tok_s") and base[0].get("output_tok_s"):
            row["speedup"] = row["output_tok_s"] / base[0]["output_tok_s"]
            if row.get("mean_tpot_ms") and base[0].get("mean_tpot_ms"):
                row["tpot_speedup"] = base[0]["mean_tpot_ms"] / row["mean_tpot_ms"]
        else:
            row["speedup"] = None
        out.append(row)
    return out


def _fmt(v: Any, digits: int = 2) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


COLUMNS = [
    ("hardware", "Hardware", 0),
    ("dataset", "Dataset", 0),
    ("batch_size", "Batch", 0),
    ("method", "Method", 0),
    ("num_speculative_tokens", "k", 0),
    ("acceptance_length", "Accept len", 2),
    ("output_tok_s", "Output tok/s", 1),
    ("mean_tpot_ms", "TPOT ms", 2),
    ("mean_e2el_ms", "E2E ms", 0),
    ("speedup", "Speedup", 2),
    ("equality_exact_rate", "Greedy match", 3),
]


def markdown_table(records: list[dict[str, Any]], columns=COLUMNS) -> str:
    rows = sorted(
        add_speedups(records),
        key=lambda r: (
            str(r.get("hardware")),
            str(r.get("dataset")),
            int(r.get("batch_size") or 0),
            r.get("method") != "baseline",
            int(r.get("num_speculative_tokens") or 0),
        ),
    )
    header = "| " + " | ".join(c[1] for c in columns) + " |"
    sep = "|" + "|".join("---" for _ in columns) + "|"
    lines = [header, sep]
    for r in rows:
        cells = [_fmt(r.get(k), d) if d else _fmt(r.get(k)) for k, _, d in columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
