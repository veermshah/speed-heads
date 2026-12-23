#!/usr/bin/env bash
# Train an EAGLE-3 head with vLLM speculators (offline hidden states).
#
#   ARM=A RUN=v0 bash scripts/train/train_eagle3.sh [extra speculators.train flags]
#
# CKPT_FREQ sets --checkpoint-freq (epochs; 0.25 saves every quarter epoch). A rerun with the
# same RUN resumes from the newest checkpoint in runs/train/$RUN (speculators' default).
# NUM_WORKERS/PREFETCH default to 2/2, not speculators' 12/4: each 8K-token batch of hidden
# states is ~0.5 GB of host memory, and on the Spark that comes out of the shared 121 GB.
#
# Needs: the speculators venv (env/speculators-spark.txt), data/prepared from prepare-data,
# and hidden states from `speculators generate-offline-data` (see docs/runbook.md).
# Values mirror configs/train/eagle3_v0.yaml; the resolved command is saved with the run.
set -euo pipefail

ARM="${ARM:-A}"
RUN="${RUN:-v0-arm${ARM}}"
EPOCHS="${EPOCHS:-3}"
CKPT_FREQ="${CKPT_FREQ:-1}"
NUM_WORKERS="${NUM_WORKERS:-2}"
PREFETCH="${PREFETCH:-2}"
DATA="${DATA:-data/prepared}"
HIDDEN="${HIDDEN:-data/hidden_states}"
OUT="runs/train/${RUN}"

case "$ARM" in
  A) NORMS=(--no-norm-before-fc --no-norm-output) ;;
  B) NORMS=(--norm-before-fc --norm-output) ;;
  C) NORMS=(--no-norm-before-fc --fc-norm --norm-output) ;;
  *) echo "unknown ARM=$ARM" >&2; exit 2 ;;
esac

mkdir -p "$OUT"
CMD=(torchrun --standalone --nproc_per_node 1 -m speculators.train
  --verifier-name-or-path Nanbeige/Nanbeige4.3-33B
  --data-path "$DATA" --hidden-states-path "$HIDDEN" --on-missing raise
  --num-workers "$NUM_WORKERS" --prefetch-factor "$PREFETCH"
  --target-layer-ids 2 26 49 --draft-vocab-size 32000 --num-layers 1
  --ttt-steps 7 --ttt-step-loss-decay 0.8 --loss-fn kl_div
  --optimizer adamw --lr 1e-4 --scheduler-type cosine --scheduler-warmup-ratio 0.015
  --total-seq-len 8192 --epochs "$EPOCHS" --checkpoint-freq "$CKPT_FREQ" --seed 0 --logger wandb
  --save-path "$OUT"
  "${NORMS[@]}" "$@")

printf '%q ' "${CMD[@]}" > "$OUT/command.txt"; echo >> "$OUT/command.txt"
git rev-parse HEAD > "$OUT/git_sha.txt" 2>/dev/null || true
pip freeze > "$OUT/pip_freeze.txt"
"${CMD[@]}" 2>&1 | tee -a "$OUT/train.log"
