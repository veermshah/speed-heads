#!/usr/bin/env bash
# Resumable hidden-state extraction: re-running skips hs_i.safetensors files already written.
# Usage: extract.sh [--max-samples N]
cd ~/projects/veer/speed-heads
source env/spark.env.sh
. .venv-spec/bin/activate
exec speculators generate-offline-data --model Nanbeige/Nanbeige4.3-33B \
  --endpoint http://127.0.0.1:8017/v1 --preprocessed-data data/prepared \
  --output data/hidden_states --concurrency 8 --request-timeout 900 --validate-outputs "$@"
