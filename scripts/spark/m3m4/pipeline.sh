#!/usr/bin/env bash
# Unattended M3 -> M4 chain for the Spark. Run in tmux:
#   tmux new-window -t m2-train -n bench 'bash scripts/spark/m3m4/pipeline.sh'
# Stages (each resumable; a stage that is already done is skipped by the stage itself):
#   1. M3 sweep + pick_k                      (~6 h)
#   2. M4 speed, 1 repeat (baseline, best k, schedule)   (~16 h)
#   3. M4 token-level equality                 (~12 h)
#   4. DFlash2 comparison, 1 repeat            (~13 h; failure is recorded, not fatal)
# Repeats: run_matrix aggregates repeats into one median record per cell and --skip-done treats a
# cell as done regardless of repeats, so extra repeats cannot be added later to the same file. A
# 3-repeat rerun, if wanted, goes to a separate name (see docs/m3-m4-runbook-spark.md).
# Progress and stage results go to runs/bench/pipeline.log.
cd "$(dirname "$0")/../../.."
LOG=runs/bench/pipeline.log
mkdir -p runs/bench
say() { echo "$(date -Is) $*" | tee -a "$LOG"; }
stage() {  # stage <name> <must-succeed 0|1> <command...>
  local name=$1 must=$2; shift 2
  if [ -e "runs/bench/.done-$name" ]; then say "skip $name (done)"; return 0; fi
  say "start $name: $*"
  if "$@" >> "runs/bench/$name.log" 2>&1; then
    touch "runs/bench/.done-$name"; say "done $name"
  else
    local rc=$?
    say "FAILED $name rc=$rc (see runs/bench/$name.log)"
    if [ "$must" = 1 ]; then say "stopping pipeline"; exit "$rc"; fi
  fi
}
stage m3 1 bash scripts/spark/m3m4/m3.sh --skip-done
stage m4-r1 1 env REPEATS=1 bash scripts/spark/m3m4/m4.sh --skip-done
stage m4-eq 0 bash scripts/spark/m3m4/m4_equality.sh
stage m4-dflash 0 env DFLASH=1 REPEATS=1 HF_HUB_OFFLINE=0 bash scripts/spark/m3m4/m4.sh --skip-done --only dflash
say "PIPELINE DONE"
