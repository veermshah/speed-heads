#!/usr/bin/env bash
# M2 step 7 supervisor, run inside tmux session "m2-train":
#   tmux new -d -s m2-train 'bash runs/m2-train/run_full.sh'
# Each attempt: wait until MemAvailable >= 55 GiB, start the memory guard, run training.
# speculators resumes from the newest checkpoint in runs/train/v0-armA (quarter-epoch saves),
# so a guard stop or a crash loses at most ~1.5 h. Gives up after 20 attempts.
cd ~/projects/veer/speed-heads
D=runs/m2-train; LOG=$D/supervisor.log
say() { echo "$(date -Is) $*" | tee -a "$LOG"; }
for attempt in $(seq 1 20); do
  while (( $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) < 55 )); do
    say "attempt $attempt: waiting, MemAvailable < 55 GiB"; sleep 300
  done
  say "attempt $attempt: starting"
  # Trainer in its own session so the guard can stop it without touching this supervisor.
  setsid bash -c 'source env/spark.env.sh; . .venv-spec/bin/activate; export WANDB_MODE=offline
    ARM=A RUN=v0-armA EPOCHS=3 CKPT_FREQ=0.25 exec bash scripts/train/train_eagle3.sh' \
    >> $D/full.log 2>&1 < /dev/null & tpid=$!
  echo $tpid > $D/train.pid
  sleep 2; bash $D/memguard.sh & guard=$!
  wait $tpid; rc=$?
  kill $guard 2>/dev/null; wait $guard 2>/dev/null
  if grep -q "LOW MEMORY" $D/memguard.log 2>/dev/null && [ $rc -ne 0 ]; then
    mv $D/memguard.log $D/memguard-stop-$attempt.log
  fi
  if [ $rc -eq 0 ] && [ -e runs/train/v0-armA/epoch2_end ]; then say "DONE rc=0"; exit 0; fi
  say "attempt $attempt: trainer exited rc=$rc; retrying in 10 min"; sleep 600
done
say "GAVE UP after 20 attempts"; exit 1
