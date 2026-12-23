#!/usr/bin/env bash
# M3: k = 1..7 sweep at concurrency 1, 4, 16 (configs/bench/spark-m3.yaml, ~6 h), then the
# pick: best single k and a per-batch-size schedule -> runs/bench/spark-m3-pick.json.
# Resumable: rerun after an interruption and finished cells are skipped.
source "$(dirname "$0")/common.sh"
preflight
run_matrix spark-m3 spark-m3 "$@"
python scripts/bench/pick_k.py --results runs/bench/spark-m3.jsonl --out runs/bench/spark-m3-pick.json
sh-make-tables --results runs/bench/spark-m3.jsonl --out runs/bench/spark-m3-table.md
echo "M3 table: runs/bench/spark-m3-table.md; pick: runs/bench/spark-m3-pick.json"
