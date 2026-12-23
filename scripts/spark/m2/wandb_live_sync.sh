#!/usr/bin/env bash
# Live-syncs the M2 training's offline W&B run(s) to wandb.ai (project speed-heads).
# Metrics only (the trainer logs scalars; no data or weights). Run in tmux:
#   tmux new-window -t m2-train -n wandb 'bash scripts/spark/m2/wandb_live_sync.sh'
# Each supervisor attempt makes a new offline-run-* dir; sync the newest one created after the
# run started, and move on when a newer one appears.
cd ~/projects/veer/speed-heads
source env/spark.env.sh; . .venv-spec/bin/activate
SINCE="${SINCE:-20261221_162600}"
while true; do
  dir=$(ls -d logs/wandb/offline-run-* 2>/dev/null | awk -F'offline-run-' -v s="$SINCE" '$2 >= s' | sort | tail -1)
  if [ -z "$dir" ]; then sleep 60; continue; fi
  echo "$(date -Is) live-syncing $dir"
  wandb beta sync --live -p speed-heads "$dir" &
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    sleep 60
    newest=$(ls -d logs/wandb/offline-run-* | sort | tail -1)
    if [ "$newest" != "$dir" ]; then echo "$(date -Is) newer run $newest; switching"; kill $pid; fi
  done
  wait $pid; echo "$(date -Is) sync exited rc=$?"; sleep 30
done
