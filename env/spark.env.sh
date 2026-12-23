# Source from the repo root on the Spark: `source env/spark.env.sh`.
# Keeps every Speed Heads file inside the clone (~/projects/veer/speed-heads):
# model weights, pip/vLLM/Triton/torch caches, venvs, data, hidden states and runs.
SH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SH_ROOT
export HF_HOME="$SH_ROOT/.hf"
export XDG_CACHE_HOME="$SH_ROOT/.cache"
export PIP_CACHE_DIR="$SH_ROOT/.cache/pip"
export VLLM_CACHE_ROOT="$SH_ROOT/.cache/vllm"
export TRITON_CACHE_DIR="$SH_ROOT/.cache/triton"
export TORCH_HOME="$SH_ROOT/.cache/torch"
export TORCHINDUCTOR_CACHE_DIR="$SH_ROOT/.cache/torchinductor"
export FLASHINFER_WORKSPACE_BASE="$SH_ROOT/.cache"
export WANDB_DIR="$SH_ROOT/runs"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$SH_ROOT/data" "$SH_ROOT/runs"
