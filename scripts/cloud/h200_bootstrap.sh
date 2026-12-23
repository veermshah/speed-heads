#!/usr/bin/env bash
# Speed Heads M1 on a rented H200: a RunPod pod or a plain Ubuntu VM over SSH (Nebius).
# Generates responses for a seeded 10K-prompt sample with Nanbeige4.3-33B in BF16 and
# uploads them to the private dataset repo every 20 minutes and at the end.
#
# Safe to re-run at any time, including after a preemption or on a brand-new machine:
# every step skips work already done, generation resumes from the rows on disk, and on a
# fresh disk it first pulls the rows uploaded earlier. A kill loses at most one 500-row chunk.
#
# Needs HF_TOKEN in the environment (read + write to the private repo). Staged by
# scripts/cloud/stage_inputs.py. See docs/runpod-h200.md and docs/nebius-h200.md.
set -euo pipefail

REPO="${SH_DATA_REPO:-veermshah/speed-heads-data}"
RUN="${SH_RUN:-v0}"
LIMIT="${SH_LIMIT:-10000}"
MODEL="Nanbeige/Nanbeige4.3-33B"
REVISION="df919e1e2cf077a22204c78b6c826bf3db18bc08"
if [ -n "${SH_WORKDIR:-}" ]; then W="$SH_WORKDIR"
elif [ -d /workspace ] && [ -w /workspace ]; then W=/workspace
else W="$HOME/sh-work"; fi

: "${HF_TOKEN:?Set HF_TOKEN first: export HF_TOKEN=hf_...}"
export HF_HOME="$W/.hf" XDG_CACHE_HOME="$W/.cache" UV_CACHE_DIR="$W/.cache/uv"
export VLLM_CACHE_ROOT="$W/.cache/vllm" PATH="$HOME/.local/bin:$PATH"
OUT="$W/out/$RUN"
mkdir -p "$OUT" "$W/logs"
cd "$W"
say() { printf '\n=== %s ===\n' "$*"; }

say "1/6 GPU (workdir $W)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

say "2/6 tools and code"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
# uv's own Python ships its C headers; Triton compiles a helper against Python.h at vLLM start,
# and a stock Ubuntu python3.12 without python3.12-dev fails there ("Engine core initialization failed").
[ -x "$W/.venv/bin/python" ] || uv venv "$W/.venv" --python 3.12 --python-preference only-managed
# shellcheck disable=SC1091
. "$W/.venv/bin/activate"
uv pip install -q 'huggingface_hub>=2,<3'
SHA=$(python -c "from huggingface_hub import hf_hub_download as d; print(open(d('$REPO','code/LATEST',repo_type='dataset')).read().strip())")
SRC="$W/speed-heads-$SHA"
if [ ! -d "$SRC" ]; then
  TAR=$(python -c "from huggingface_hub import hf_hub_download as d; print(d('$REPO','code/speed-heads-$SHA.tar.gz',repo_type='dataset'))")
  mkdir -p "$SRC.tmp" && tar -xzf "$TAR" -C "$SRC.tmp" && mv "$SRC.tmp" "$SRC"
fi
export SH_GIT_SHA="$SHA"
echo "code $SHA at $SRC"

say "3/6 environment (first time about 5 minutes)"
(cd "$SRC" && uv pip install -q -r env/vllm-h100.in)
python - <<'PY'
import sys, torch, vllm
ok = torch.cuda.is_available()
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu ok", ok, "vllm", vllm.__version__)
import os, sysconfig
if not os.path.exists(os.path.join(sysconfig.get_paths()["include"], "Python.h")):
    sys.exit("Python.h is missing, so Triton can't compile. Run: sudo apt-get install -y python3.12-dev")
if not ok:
    sys.exit("CUDA isn't usable with this machine's driver. Use an image with CUDA 13 drivers (see the docs).")
PY

say "4/6 prompts, model (~62 GB, 5 to 15 minutes) and earlier progress"
python - <<PY
from huggingface_hub import hf_hub_download, snapshot_download
for f in ("prompts/mix-v0.jsonl", "prompts/mix-v0.manifest.json"):
    print(hf_hub_download("$REPO", f, repo_type="dataset", local_dir="$W"))
print(snapshot_download("$MODEL", revision="$REVISION"))
PY
python "$SRC/scripts/cloud/upload_gen.py" --dir "$OUT" --repo "$REPO" --run "$RUN" --pull-if-missing

say "5/6 generation (runs in the background; closing this terminal or SSH won't stop it)"
cat > "$W/run_gen.sh" <<EOF
#!/usr/bin/env bash
set -uo pipefail
. "$W/.venv/bin/activate"
export HF_HOME="$HF_HOME" XDG_CACHE_HOME="$XDG_CACHE_HOME" VLLM_CACHE_ROOT="$VLLM_CACHE_ROOT" SH_GIT_SHA="$SHA"
cd "$SRC"
upload() { cp "$W/logs/gen.log" "$OUT/gen.log" 2>/dev/null; python scripts/cloud/upload_gen.py --dir "$OUT" --repo "$REPO" --run "$RUN" --message "\$1"; }
python scripts/data/generate_responses.py --model "$MODEL" --revision "$REVISION" \\
  --prompts "$W/prompts/mix-v0.jsonl" --out "$OUT/mix-v0-gen.jsonl" \\
  --limit $LIMIT --chunk 500 --gpu-memory-utilization 0.90 --max-num-seqs 256 &
GEN=\$!
( while sleep 1200; do kill -0 \$GEN 2>/dev/null || exit 0; upload "(in progress)"; done ) &
SAVER=\$!
wait \$GEN; STATUS=\$?
kill \$SAVER 2>/dev/null
upload "(final, exit \$STATUS)"; UP=\$?
if [ \$STATUS -eq 0 ] && [ \$UP -eq 0 ]; then
  echo "done \$(date -u)" > "$W/DONE"
  printf '\n######## SPEED HEADS GENERATION DONE: uploaded to %s gen/%s. Delete the machine now. ########\n' "$REPO" "$RUN"
else
  printf '\n######## SPEED HEADS GENERATION STOPPED (generation exit %s, upload exit %s). Re-run the start command to resume. ########\n' "\$STATUS" "\$UP"
fi
EOF
chmod +x "$W/run_gen.sh"
cat > "$W/status.sh" <<EOF
#!/usr/bin/env bash
n=\$(wc -l < "$OUT/mix-v0-gen.jsonl" 2>/dev/null || echo 0)
echo "rows done: \$n / $LIMIT"
grep -E "^chunk |uploaded " "$W/logs/gen.log" | tail -4
[ -f "$W/DONE" ] && echo "FINISHED: delete the machine." || true
EOF
chmod +x "$W/status.sh"

# Cost guards (VMs only; a RunPod container can't power itself off, so delete the pod by hand).
# 1. Hard poweroff SH_MAX_HOURS after boot, at least 30 minutes from now. A restart after a
#    preemption is a new boot, so re-running this script sets a fresh timer.
# 2. A watcher that powers off one minute after DONE, or 15 minutes after run_gen.sh stops
#    without DONE. Set SH_NO_GUARD=1 to skip both. A stopped VM still bills its disk.
if [ -z "${SH_NO_GUARD:-}" ] && sudo -n true 2>/dev/null && [ -d /run/systemd/system ]; then
  boot=$(date -d "$(uptime -s)" +%s); now=$(date +%s)
  mins=$(( (boot + ${SH_MAX_HOURS:-11} * 3600 - now) / 60 )); [ "$mins" -lt 30 ] && mins=30
  sudo shutdown -h "+$mins" "speed-heads hard stop" 2>&1 | tail -1
  cat > "$W/guard.sh" <<EOF
#!/usr/bin/env bash
seen=0
while true; do
  if [ -f "$W/DONE" ]; then echo "\$(date -u) DONE, powering off" >> "$W/logs/guard.log"; sleep 60; sudo shutdown -h now; fi
  if pgrep -f run_gen.sh >/dev/null; then seen=1
  elif [ \$seen = 1 ]; then sleep 900
    [ -f "$W/DONE" ] || pgrep -f run_gen.sh >/dev/null || { echo "\$(date -u) run_gen stopped without DONE, powering off" >> "$W/logs/guard.log"; sudo shutdown -h now; }
  fi
  sleep 60
done
EOF
  chmod +x "$W/guard.sh"
  pgrep -f "$W/guard.sh" >/dev/null || setsid nohup "$W/guard.sh" > /dev/null 2>&1 < /dev/null &
  echo "Cost guard on: hard poweroff in $mins minutes, and right after DONE."
else
  echo "No cost guard here (no passwordless sudo or not a VM): stop the machine yourself."
fi

if [ -f "$W/DONE" ]; then
  echo "Already finished and uploaded. Delete the machine."
  exit 0
fi
if pgrep -f generate_responses.py >/dev/null; then
  echo "Generation is already running."
else
  nohup "$W/run_gen.sh" >> "$W/logs/gen.log" 2>&1 < /dev/null &
fi

say "6/6 following the log (Ctrl-C only stops the view; check any time with: bash $W/status.sh)"
echo "Each 'chunk' line is 500 rows with its tok/s. Expect the first in about 10 to 25 minutes."
tail -n 20 -f "$W/logs/gen.log"
