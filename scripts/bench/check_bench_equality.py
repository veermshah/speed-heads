"""Served-path greedy check: compare every speculative benchmark run's generated texts with
the baseline run of the same cell (CPU only, reads run_matrix.py's raw dir).

    python scripts/bench/check_bench_equality.py --raw-dir runs/bench_raw/spark-m4 \
        --out runs/bench/spark-m4-text-equality.jsonl

Writes one JSONL row per (method, dataset, batch, prompts, repeat) with `exact_rate`, for
`sh-make-tables --equality`. These runs are not batch-invariant; the token-level,
batch-invariant check (scripts/spark/m3m4/m4_equality.sh) is the headline result.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from speed_heads.eval.equality import compare_bench_texts

NAME = re.compile(
    r"^(?P<hw>[^-]+)-(?P<label>.+)-(?P<ds>[^-]+)-b(?P<b>\d+)-n(?P<n>\d+)-r(?P<r>\d+)\.json$"
)


def parse_name(name: str) -> dict | None:
    m = NAME.match(name)
    if not m:
        return None
    return {
        "hardware": m["hw"],
        "method_label": m["label"],
        "dataset": m["ds"],
        "batch_size": int(m["b"]),
        "num_prompts": int(m["n"]),
        "repeat": int(m["r"]),
    }


def pair_runs(names: list[str]) -> list[tuple[dict, str, str]]:
    """(cell, baseline file, candidate file) for every non-baseline run with a baseline."""
    parsed = {n: parse_name(n) for n in names}
    index = {
        (c["hardware"], c["dataset"], c["batch_size"], c["num_prompts"], c["repeat"]): n
        for n, c in parsed.items()
        if c and c["method_label"] == "baseline"
    }
    pairs = []
    for n, c in sorted(parsed.items()):
        if not c or c["method_label"] == "baseline":
            continue
        base = index.get(
            (c["hardware"], c["dataset"], c["batch_size"], c["num_prompts"], c["repeat"])
        )
        if base:
            pairs.append((c, base, n))
    return pairs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    raw = Path(args.raw_dir)
    pairs = pair_runs([f.name for f in raw.glob("*.json")])
    if not pairs:
        raise SystemExit(f"no speculative runs with a matching baseline in {raw}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    worst = 1.0
    with Path(args.out).open("w") as f:
        for cell, base, cand in pairs:
            rep = compare_bench_texts(
                json.loads((raw / base).read_text()), json.loads((raw / cand).read_text())
            )
            row = {**cell, **rep.to_dict(), "baseline_file": base, "candidate_file": cand}
            f.write(json.dumps(row) + "\n")
            worst = min(worst, rep.exact_rate)
            print(f"{cand}: {rep.exact}/{rep.total} identical texts, {rep.errors} errors")
    print(f"lowest exact rate {worst:.4f} over {len(pairs)} runs")


if __name__ == "__main__":
    main()
