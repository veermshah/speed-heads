#!/usr/bin/env bash
# Sanity check before M3 (~25 min, GPU, exclusive). Stops at the first failure.
#  1. served path (configs/bench/spark-sanity.yaml): baseline and eagle3 k=3 servers, 4 GSM8K
#     prompts x 128 tokens at concurrency 1 and 4. run_matrix checks that the server tokenizes
#     prompts to the chat template's ids and refuses a speculative run with zero drafts.
#  2. greedy texts of the eagle3 runs vs the baseline runs (served path, not batch-invariant).
#  3. token-level, batch-invariant (VLLM_BATCH_INVARIANT=1) check on the same 4 prompts at
#     batch 4 with top-2 gaps: the M4 equality path, including that batch-invariant mode
#     works with EAGLE-3 on GB10. SKIP_BI=1 skips it.
source "$(dirname "$0")/common.sh"
preflight
OUT=runs/bench/spark-sanity.jsonl RAW=runs/bench_raw/spark-sanity
rm -f "$OUT"; rm -rf "$RAW"
run_matrix spark-sanity spark-sanity
python - "$OUT" <<'PY'
import json, sys
for r in map(json.loads, open(sys.argv[1])):
    print(f"{r['method_label']:12s} b={r['batch_size']} {r['output_tok_s']:.2f} tok/s "
          f"TPOT {r['mean_tpot_ms']:.0f} ms accept_len={r.get('acceptance_length')} "
          f"per_pos={[round(x, 2) for x in (r.get('acceptance_per_pos') or [])]}")
PY
python scripts/bench/check_bench_equality.py --raw-dir "$RAW" --out runs/bench/spark-sanity-text-eq.jsonl

if [ "${SKIP_BI:-0}" != 1 ]; then
  EQ=runs/eq/sanity
  rm -rf "$EQ"
  common=(--model "$MODEL" --revision "$REVISION" --prompts "$PROMPTS/gsm8k.jsonl" --sample 4
          --max-tokens 128 --batch-size 4 --batch-invariant)
  python scripts/bench/dump_greedy.py "${common[@]}" --top2 --out "$EQ/base.jsonl"
  python scripts/bench/dump_greedy.py "${common[@]}" --out "$EQ/eagle3-k3.jsonl" \
    --speculative-config "{\"method\": \"eagle3\", \"model\": \"$(realpath "$HEAD_DIR")\", \"num_speculative_tokens\": 3}"
  sh-check-equality --baseline "$EQ/base.jsonl" --candidate "$EQ/eagle3-k3.jsonl" \
    --out "$EQ/report.json" || echo "TOKEN-LEVEL MISMATCH: read $EQ/report.json (near-tie gaps) before M3"
fi
echo "sanity done; serve logs in $RAW/*.serve.log (look for 'Using Eagle3 auxiliary layers from config: (2, 26, 49)')"
grep -h "auxiliary layers" "$RAW"/*.serve.log || echo "WARNING: aux-layer log line not found"
