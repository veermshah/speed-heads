#!/usr/bin/env bash
# Hidden-state server for Speed Heads M2 (vLLM 0.34.0, BF16, pinned revision, localhost only).
cd ~/projects/veer/speed-heads
source env/spark.env.sh
. .venv-vllm/bin/activate
ROOT=$PWD
exec python .cache/speculators-src/v0.9.0/scripts/launch_vllm.py train Nanbeige/Nanbeige4.3-33B \
  --target-layer-ids 2 26 49 \
  --hidden-states-path "$ROOT/data/hidden_states_staging" \
  --provenance-dir "$ROOT/runs/m2-hs/provenance" --no-hash-checkpoints \
  -- --revision df919e1e2cf077a22204c78b6c826bf3db18bc08 --dtype bfloat16 \
  --host 127.0.0.1 --port 8017 --max-model-len 8320 --gpu-memory-utilization 0.65
