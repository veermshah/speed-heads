"""Turn regenerated conversations into speculators token-level rows (input_ids, loss_mask).

    python scripts/data/to_speculators.py --gen data/gen/mix-v0.jsonl \
        --out data/spec/mix-v0.jsonl --seq-length 8192

Then, in the speculators venv (no render endpoint needed for token-level rows):

    speculators prepare-data --model Nanbeige/Nanbeige4.3-33B --data data/spec/mix-v0.jsonl \
        --output data/prepared --seq-length 8192 --no-skip-token-freq --seed 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from speed_heads.data.speculator_format import to_speculator_rows, within_token_budget
from speed_heads.runlog import RunMeta, read_jsonl


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gen", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seq-length", type=int, default=8192)
    p.add_argument("--min-valid-tokens", type=int, default=16)
    p.add_argument(
        "--max-total-tokens",
        type=int,
        default=None,
        help="cap total tokens (prompt included) so offline hidden states fit on disk; "
        "25M tokens is about 1.43 TB for Nanbeige4.3-33B",
    )
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rows, stats = to_speculator_rows(read_jsonl(args.gen), args.seq_length, args.min_valid_tokens)
    if args.max_total_tokens:
        rows, budget = within_token_budget(rows, args.max_total_tokens, args.seed)
        stats["budget"] = budget
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"input_ids": r["input_ids"], "loss_mask": r["loss_mask"]}) + "\n")
    with out.with_suffix(".index.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            meta = {k: r[k] for k in ("id", "source", "domain", "thinking", "truncated")}
            f.write(json.dumps(meta) + "\n")
    meta = RunMeta(kind="to_speculators", config=vars(args), seed=args.seed).to_dict()
    meta["stats"] = stats
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
