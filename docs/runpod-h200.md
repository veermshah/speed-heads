# M1 on a rented H200 (RunPod)

The H200 does **response generation only**: Nanbeige4.3-33B in BF16 writes answers for a seeded
10K-prompt sample of `mix-v0` (about 25M output tokens). The output is a ~300 MB JSONL that goes to a
private Hugging Face dataset repo, and the Spark pulls it from there. Hidden-state extraction
(~1.4 TB) and training stay on the Spark, so nothing large crosses the network.

```
Spark: stage code + prompts ──> HF private dataset ──> H200 pod: generate ──> HF private dataset ──> Spark: pull, extract, train
```

## Before renting (one time, about 5 minutes)

1. On huggingface.co, create an access token with **write** access (Settings, Access Tokens). Keep it
   out of chat, files and git. You'll paste it into two terminals yourself.
2. On the Spark, in a terminal:
   ```bash
   cd ~/projects/veer/speed-heads && git fetch && git checkout disk-budget && git pull
   source env/spark.env.sh && . .venv-vllm/bin/activate
   export HF_TOKEN=hf_...   # paste your token
   python scripts/cloud/stage_inputs.py
   ```
   This creates `veermshah/speed-heads-data` as a **private** dataset (or reuses it, and refuses if it
   is public) and uploads the code archive, the bootstrap script and `data/prompts/mix-v0.jsonl`.

## Pod settings

| Setting | Value |
|---|---|
| GPU | 1 × H200 SXM (141 GB) |
| Cloud | Community ($3.59/h; Secure is $5.29/h), on-demand, not spot |
| CUDA version filter | 13.0 (the bootstrap stops within ~5 minutes if the driver is too old) |
| Template | Runpod PyTorch (any recent one; the bootstrap builds its own env) |
| Container disk | 30 GB |
| Volume disk | 150 GB at `/workspace` (model 62 GB, env ~10 GB, output <1 GB) |
| Network volume, ports, region | none needed; any region |

Prices from runpod.io/pricing (updated 2026-11-26).

## Start (paste into the pod's web terminal)

```bash
export HF_TOKEN=hf_...   # paste your token
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"
bash "$(uv run --no-project --with 'huggingface_hub>=2,<3' python -c "from huggingface_hub import hf_hub_download as d; print(d('veermshah/speed-heads-data','code/bootstrap.sh',repo_type='dataset'))")"
```

It checks the GPU, builds the env, downloads the prompts and the pinned model, starts generation in
the background (closing the terminal doesn't stop it) and then follows the log. Each `chunk` line is
500 rows with its tok/s. Check progress any time with `bash /workspace/status.sh`.

If something stops it, run the same command again: every step skips work already done and
generation resumes from the rows already written.

## Time and cost (estimate)

| Step | Time |
|---|---|
| Env + model download | 20 to 30 min |
| Generation, ~25M tokens at an estimated 1,000 to 2,000 tok/s | 3.5 to 7 h |
| **Total** | **about 4 to 8 h, roughly $14 to $29 on Community** |

The first `chunk` line gives the real speed. Below 1,000 tok/s the run would go past ~$29; stop
there and check before continuing.

## When it finishes

The log prints `SPEED HEADS GENERATION DONE` and `/workspace/DONE` appears once the output is
uploaded to `gen/v0/` in the dataset repo. Then, in the RunPod console: **Stop** the pod, then
**Terminate** it. A stopped pod still bills its volume (about $1 a day for 150 GB); terminating deletes
the volume, which is fine because the output is already uploaded.

Back on the Spark: `python scripts/cloud/pull_outputs.py` puts the files under `data/gen/_pull/`.
Then continue with `scripts/data/to_speculators.py --max-total-tokens 25000000` (docs/runbook.md, M1).
