#!/usr/bin/env bash
# Speed Heads M1 on a rented H200 (RunPod pod). Generates responses for a seeded
# 10K-prompt sample with Nanbeige4.3-33B in BF16, then uploads them to the private
# dataset repo. Safe to re-run: every step skips work already done, and generation
# resumes from the rows already written.
#
# Needs HF_TOKEN in the environment (read + write to the private repo below).
# Staged by scripts/cloud/stage_inputs.py on the Spark. See docs/runpod-h200.md.
set -euo pipefail

REPO="${SH_DATA_REPO:-veermshah/speed-heads-data}"
RUN="${SH_RUN:-v0}"
LIMIT="${SH_LIMIT:-10000}"
MODEL="Nanbeige/Nanbeige4.3-33B"
REVISION="df919e1e2cf077a22204c78b6c826bf3db18bc08"
W="${SH_WORKDIR:-/workspace}"

: "${HF_TOKEN:?Set HF_TOKEN first: export HF_TOKEN=hf_...}"
export HF_HOME="$W/.hf" PIP_CACHE_DIR="$W/.cache/pip" XDG_CACHE_HOME="$W/.cache"
export UV_CACHE_DIR="$W/.cache/uv" VLLM_CACHE_ROOT="$W/.cache/vllm"
mkdir -p "$W/out/$RUN" "$W/logs"
cd "$W"

say() { printf '\n=== %s ===\n' "$*"; }

say "1/6 GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

say "2/6 code"
command -v uv >/dev/null || pip install -q uv
SHA=$(python3 -c "from huggingface_hub import hf_hub_download as d; print(open(d('$REPO','code/LATEST',repo_type='dataset')).read().strip())" 2>/dev/null \
  || { pip install -q 'huggingface_hub>=2,<3' && python3 -c "from huggingface_hub import hf_hub_download as d; print(open(d('$REPO','code/LATEST',repo_type='dataset')).read().strip())"; })
SRC="$W/speed-heads-$SHA"
if [ ! -d "$SRC" ]; then
  TAR=$(python3 -c "from huggingface_hub import hf_hub_download as d; print(d('$REPO','code/speed-heads-$SHA.tar.gz',repo_type='dataset'))")
  mkdir -p "$SRC" && tar -xzf "$TAR" -C "$SRC"
fi
export SH_GIT_SHA="$SHA"
echo "code at $SRC ($SHA)"

say "3/6 environment (first time about 5 minutes)"
if [ ! -x "$W/.venv/bin/python" ]; then
  uv venv "$W/.venv" --python 3.12
fi
# shellcheck disable=SC1091
. "$W/.venv/bin/activate"
(cd "$SRC" && uv pip install -q -r env/vllm-h100.in)
python - <<'PY'
import sys, torch, vllm
ok = torch.cuda.is_available()
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu ok", ok, "vllm", vllm.__version__)
if not ok:
    sys.exit("CUDA is not usable with this pod's driver. Stop the pod and pick one with CUDA 13.0 (see docs/runpod-h200.md).")
PY

say "4/6 prompts and model (model is ~62 GB, about 5 to 15 minutes)"
python - <<PY
from huggingface_hub import hf_hub_download, snapshot_download
for f in ("prompts/mix-v0.jsonl", "prompts/mix-v0.manifest.json"):
    print(hf_hub_download("$REPO", f, repo_type="dataset", local_dir="$W"))
print(snapshot_download("$MODEL", revision="$REVISION"))
PY

say "5/6 generation (runs in the background; closing this terminal won't stop it)"
cat > "$W/run_gen.sh" <<EOF
#!/usr/bin/env bash
set -uo pipefail
. "$W/.venv/bin/activate"
export HF_HOME="$HF_HOME" XDG_CACHE_HOME="$XDG_CACHE_HOME" VLLM_CACHE_ROOT="$VLLM_CACHE_ROOT" SH_GIT_SHA="$SHA"
cd "$SRC"
python scripts/data/generate_responses.py --model "$MODEL" --revision "$REVISION" \\
  --prompts "$W/prompts/mix-v0.jsonl" --out "$W/out/$RUN/mix-v0-gen.jsonl" \\
  --limit $LIMIT --chunk 500 --gpu-memory-utilization 0.90 --max-num-seqs 256
STATUS=\$?
cp "$W/logs/gen.log" "$W/out/$RUN/gen.log" 2>/dev/null
python - <<PY2
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path="$W/out/$RUN", path_in_repo="gen/$RUN", repo_id="$REPO",
                      repo_type="dataset", commit_message="M1 generations ($RUN), exit \$STATUS")
PY2
UP=\$?
if [ \$STATUS -eq 0 ] && [ \$UP -eq 0 ]; then
  echo "done \$(date -u)" > "$W/DONE"
  printf '\n######## SPEED HEADS GENERATION DONE: uploaded to %s gen/%s. Stop and terminate the pod now. ########\n' "$REPO" "$RUN"
else
  printf '\n######## SPEED HEADS GENERATION STOPPED (generation exit %s, upload exit %s). Re-run the bootstrap to resume; it skips finished rows. ########\n' "\$STATUS" "\$UP"
fi
EOF
chmod +x "$W/run_gen.sh"
cat > "$W/status.sh" <<EOF
#!/usr/bin/env bash
n=\$(wc -l < "$W/out/$RUN/mix-v0-gen.jsonl" 2>/dev/null || echo 0)
echo "rows done: \$n / $LIMIT"
grep -E "^chunk " "$W/logs/gen.log" | tail -3
[ -f "$W/DONE" ] && echo "FINISHED: stop and terminate the pod." || true
EOF
chmod +x "$W/status.sh"
if [ -f "$W/DONE" ]; then
  echo "Already finished earlier; nothing to do. Stop and terminate the pod."
  exit 0
fi
if pgrep -f generate_responses.py >/dev/null; then
  echo "Generation is already running."
else
  nohup "$W/run_gen.sh" >> "$W/logs/gen.log" 2>&1 &
fi

say "6/6 following the log (Ctrl-C only stops the view; check progress any time with: bash $W/status.sh)"
echo "Each 'chunk' line is 500 rows. Expect the first one in about 10 to 25 minutes."
tail -n 20 -f "$W/logs/gen.log"
