#!/usr/bin/env bash
# M4 token-level greedy equality (ADR-003), batch-invariant mode, Spark-sized (~12 h):
#   reference  baseline, batch 16, every prompt, top-2 gaps    (one engine, three datasets)
#   noise      baseline, batch 1, 8 prompts per dataset        (vs reference: plain fp noise)
#   candidate  final eagle3 config at batch 16 (every prompt), 4 and 1 (16 and 8 per dataset)
# In batch-invariant mode the baseline does not depend on batch size, so the batch-16
# reference serves every candidate batch size; the noise run checks exactly that.
# Each step is skipped if its outputs exist, so the script resumes. Reports: runs/eq/m4/*.json
source "$(dirname "$0")/common.sh"
preflight
PICK=runs/bench/spark-m3-pick.json
[ -f "$PICK" ] || { echo "no $PICK: run m3.sh first" >&2; exit 1; }
SPEC=$(final_spec_json "$PICK")
echo "candidate speculative config: $SPEC"
EQ=runs/eq/m4
SETS=("$PROMPTS/mtbench.jsonl" "$PROMPTS/humaneval.jsonl" "$PROMPTS/gsm8k.jsonl")
dump() {  # dump <out-dir> <batch> [args]
  local dir=$1 b=$2; shift 2
  if [ -f "$dir/gsm8k.jsonl" ]; then echo "skip $dir (done)"; return; fi
  python scripts/bench/dump_greedy.py --model "$MODEL" --revision "$REVISION" \
    --prompts "${SETS[@]}" --batch-size "$b" --batch-invariant --out-dir "$dir" "$@"
}
dump "$EQ/base-b16" 16 --top2
dump "$EQ/base-b1-s8" 1 --sample 8
dump "$EQ/eagle3-b16" 16 --speculative-config "$SPEC"
dump "$EQ/eagle3-b4-s16" 4 --sample 16 --speculative-config "$SPEC"
dump "$EQ/eagle3-b1-s8" 1 --sample 8 --speculative-config "$SPEC"
status=0
: > "$EQ/summary.txt"
for ds in mtbench humaneval gsm8k; do
  for cand in base-b1-s8 eagle3-b16 eagle3-b4-s16 eagle3-b1-s8; do
    subset=(); [[ $cand == *-s* ]] && subset=(--subset)
    line=$(sh-check-equality "${subset[@]}" --baseline "$EQ/base-b16/$ds.jsonl" \
      --candidate "$EQ/$cand/$ds.jsonl" --out "$EQ/$cand-$ds.report.json") || status=1
    printf '%-14s %-10s %s\n' "$cand" "$ds" "$line" | tee -a "$EQ/summary.txt"
  done
done
echo "full reports (mismatch positions and top-2 gaps): $EQ/*.report.json"
exit $status
