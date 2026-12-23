#!/usr/bin/env bash
# Shared settings and preflight for the Spark M3/M4 scripts. Sourced, not run.
# Paths assume the clone at ~/projects/veer/speed-heads (see docs/m3-m4-runbook-spark.md).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
source env/spark.env.sh
. .venv-vllm/bin/activate

MODEL=Nanbeige/Nanbeige4.3-33B
REVISION=df919e1e2cf077a22204c78b6c826bf3db18bc08
RUN="${RUN:-v0-armA}"                      # training run whose newest checkpoint is released
HEAD_DIR="${HEAD_DIR:-runs/release/$RUN}"  # exported release dir (export.sh)
PROMPTS="${PROMPTS:-data/bench}"           # rendered prompt sets (prepare_prompts.py)
PORT="${PORT:-8100}"
MIN_MEM_GIB="${MIN_MEM_GIB:-95}"           # MemAvailable needed before a 33B BF16 server starts
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"  # weights and datasets are already in .hf
mkdir -p runs/bench runs/bench_raw runs/eq

preflight() {
  # Refuse to start while training or another GPU job of ours is running; never touch them.
  if pgrep -f "speculators.train" >/dev/null; then
    echo "speculators training is still running (tmux m2-train); not starting a GPU job." >&2
    exit 1
  fi
  # The desktop daemon, open-webui and comfyui always hold a few hundred MiB; a job over
  # 2 GiB is a real workload (training, another vLLM) and we wait for it.
  local big
  big=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits \
        | awk -F', ' '$3+0 > 2048' || true)
  if [ -n "$big" ] && [ "${ALLOW_GPU_SHARING:-0}" != 1 ]; then
    echo "large GPU jobs are running (pid, name, MiB):" >&2; echo "$big" >&2
    echo "Wait for them; never stop a process you did not start." >&2
    exit 1
  fi
  if ss -ltn "sport = :$PORT" | grep -q LISTEN; then
    echo "port $PORT is taken; set PORT=..." >&2; exit 1
  fi
  free -g | awk 'NR==2{print "MemAvailable " $7 " GiB (need '"$MIN_MEM_GIB"' to start a server)"}'
  [ -f "$HEAD_DIR/config.json" ] || { echo "no release dir $HEAD_DIR; run export.sh" >&2; exit 1; }
  [ -f "$PROMPTS/gsm8k.jsonl" ] || prepare_prompts
}

prepare_prompts() {
  echo "rendering benchmark prompts into $PROMPTS (CPU only)"
  HF_HUB_OFFLINE=0 CUDA_VISIBLE_DEVICES="" python scripts/bench/prepare_prompts.py \
    --model-config configs/models/nanbeige4.3-33b.yaml \
    --bench-config configs/bench/matrix.yaml --out-dir "$PROMPTS"
}

run_matrix() {  # run_matrix <config> <name> [extra args]
  local cfg=$1 name=$2; shift 2
  python scripts/bench/run_matrix.py --hardware spark --model "$MODEL" --revision "$REVISION" \
    --head "$HEAD_DIR" --config "configs/bench/$cfg.yaml" --prompts-dir "$PROMPTS" \
    --out "runs/bench/$name.jsonl" --raw-dir "runs/bench_raw/$name" --port "$PORT" \
    --min-mem-gib "$MIN_MEM_GIB" --skip-done "$@"
}

# The speculative config the M4 equality runs use: the per-batch schedule from the M3 pick
# if it uses more than one k, else the best single k.
final_spec_json() {
  python - "$1" "$(realpath "$HEAD_DIR")" <<'PY'
import json, sys
from speed_heads.bench.vllm_cli import speculative_config
pick, head = json.load(open(sys.argv[1])), sys.argv[2]
sched = pick["schedule"]
m = {"method": "eagle3", "model": head}
if len({row[2] for row in sched}) > 1:
    m["schedule"] = sched
    print(json.dumps(speculative_config(m, None)))
else:
    print(json.dumps(speculative_config(m, pick["best_single_k"])))
PY
}
