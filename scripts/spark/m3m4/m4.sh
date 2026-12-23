#!/usr/bin/env bash
# M4 speed matrix (configs/bench/spark-m4.yaml, ~48 h with 3 repeats; REPEATS=1 for ~16 h),
# then the served-path text check and the table. DFLASH=1 also runs the DFlash2 comparison
# (+~13 h). Resumable. Run m4_equality.sh afterwards (or before) for the token-level check.
source "$(dirname "$0")/common.sh"
preflight
PICK=runs/bench/spark-m3-pick.json
[ -f "$PICK" ] || { echo "no $PICK: run m3.sh first" >&2; exit 1; }
extra=(--pick "$PICK")
[ "${DFLASH:-0}" = 1 ] || extra+=(--exclude dflash)
[ -z "${REPEATS:-}" ] || extra+=(--repeats "$REPEATS")
run_matrix spark-m4 spark-m4 "${extra[@]}" "$@"
python scripts/bench/check_bench_equality.py --raw-dir runs/bench_raw/spark-m4 \
  --out runs/bench/spark-m4-text-eq.jsonl
sh-make-tables --results runs/bench/spark-m4.jsonl --equality runs/bench/spark-m4-text-eq.jsonl \
  --out runs/bench/spark-m4-table.md
echo "M4 table: runs/bench/spark-m4-table.md"
