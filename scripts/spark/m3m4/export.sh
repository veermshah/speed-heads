#!/usr/bin/env bash
# Export the newest checkpoint of runs/train/$RUN to runs/release/$RUN without optimizer
# state, after checking it against vLLM 0.34.0's loader. CPU only, ~1 min (4.5 GB copy).
#   RUN=v0-armA bash scripts/spark/m3m4/export.sh            # newest checkpoint
#   CKPT=runs/train/v0-armA/12 bash scripts/spark/m3m4/export.sh
source "$(dirname "$0")/common.sh"
if [ -n "${CKPT:-}" ]; then SRC=(--checkpoint "$CKPT"); else SRC=(--run-dir "runs/train/$RUN"); fi
CUDA_VISIBLE_DEVICES="" python scripts/bench/export_head.py "${SRC[@]}" --out "$HEAD_DIR"
ls -la "$HEAD_DIR"
