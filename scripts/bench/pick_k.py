"""Choose k and a per-batch-size schedule from the M3 sweep log (CPU only).

    python scripts/bench/pick_k.py --results runs/bench/spark-m3.jsonl \
        --out runs/bench/spark-m3-pick.json

The pick file feeds `run_matrix.py --pick` for the M4 config's `from_pick` entries.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from speed_heads.bench.pick import pick_k
from speed_heads.runlog import read_jsonl


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    pick = pick_k(read_jsonl(args.results))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(pick, indent=2, sort_keys=True))
    print(json.dumps({k: pick[k] for k in ("best_single_k", "schedule")}))
    for b, v in sorted(pick["per_batch"].items()):
        scores = ", ".join(f"k{k}={s:.2f}x" for k, s in sorted(v["scores"].items()))
        print(f"batch {b}: best k={v['k']} ({v['speedup']:.2f}x); {scores}")


if __name__ == "__main__":
    main()
