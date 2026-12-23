"""How often does one method's served text agree with itself across batch sizes? (CPU only)

    python scripts/bench/self_agreement.py --raw-dir runs/bench_raw/spark-m4 --label baseline

Served runs are not batch-invariant, so the baseline's own disagreement is the noise floor
for the text-match rates in check_bench_equality.py. Smaller cells use the first prompts of
larger ones; the input lengths are compared to confirm that before counting matches.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path


def agreement(a: dict, b: dict) -> tuple[int, int]:
    """(identical texts, prompts compared) over the prompts both runs share."""
    n = min(len(a["generated_texts"]), len(b["generated_texts"]))
    if a["input_lens"][:n] != b["input_lens"][:n]:
        raise ValueError("runs do not share a prompt prefix")
    pairs = zip(a["generated_texts"][:n], b["generated_texts"][:n], strict=True)
    return sum(x == y for x, y in pairs), n


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", required=True)
    p.add_argument("--hardware", default="spark")
    p.add_argument("--label", default="baseline")
    p.add_argument("--datasets", nargs="+", default=["mtbench", "humaneval", "gsm8k"])
    args = p.parse_args()
    for ds in args.datasets:
        runs = {}
        for f in Path(args.raw_dir).glob(f"{args.hardware}-{args.label}-{ds}-b*-r0.json"):
            runs[int(f.name.split("-b")[-1].split("-")[0])] = json.loads(f.read_text())
        for x, y in combinations(sorted(runs), 2):
            same, n = agreement(runs[x], runs[y])
            print(f"{args.label} {ds} batch {x} vs {y}: {same}/{n} identical")


if __name__ == "__main__":
    main()
