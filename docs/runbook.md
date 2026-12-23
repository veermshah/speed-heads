# Runbook: DGX Spark

Order of work once we can reach the Spark. Steps marked **exclusive** keep the 33B target in
memory and should not overlap with other GPU jobs (for example Agent Hijack Lab).

## Where things live

Everything for Speed Heads on the Spark stays inside the clone at `~/projects/veer/speed-heads`: venvs (`.venv-vllm`, `.venv-spec`), model weights and caches (`.hf`, `.cache`, via `source env/spark.env.sh`), prompts and generations (`data/`), the hidden-state cache (`data/hidden_states/`) and run outputs (`runs/`). Nothing goes elsewhere on the machine. All of these paths are git-ignored.

## Day 1: setup and smoke test (about half a day, mostly exclusive)

1. `df -h` and `nvidia-smi`: record free disk and driver in `env/spark.hw.txt`. Known on 2026-11-29: GB10, driver 580.178.04, CUDA 13.0, Ubuntu 24.04.5, one 3.7 TB drive with 3.0 TB free. Disk budget: hidden states ~1.43 TB (25M tokens), target BF16 weights 66 GB plus the FP8 copy, HF and pip caches, checkpoints (a few GB each), leaving ~1 TB headroom.
   Two other Python processes were using the GPU at that check. Exclusive steps below need them stopped or scheduled around; confirm with Veer first.
2. Create the two venvs from `env/vllm-spark.in` and `env/speculators-spark.in`; commit `pip freeze` output. Check that the vLLM 0.34.0 aarch64 wheel's torch build matches the CUDA 13.0 driver (`python -c "import torch; print(torch.version.cuda, torch.cuda.get_device_capability())"` should report 13.x and (12, 1)) before anything else.
3. Download the target and resolve its commit sha into `configs/models/nanbeige4.3-33b.yaml`.
4. `sh-build-prompts --config configs/data/prompt_mix.yaml --out data/prompts/mix-v0.jsonl` (CPU). First run a 100-row load per source to confirm every `VERIFY` path in the config; then write `configs/data/prompt_mix.lock.yaml` with resolved dataset shas.
5. **Exclusive:** `python scripts/data/generate_responses.py ... --limit 500` to measure real regeneration throughput (tok/s) in BF16, and again with `--quantization fp8`. This number sets the M1 schedule.
6. **Exclusive:** `python scripts/bench/prepare_prompts.py ...`, then `python scripts/bench/run_matrix.py --hardware spark --only baseline ...` for the no-speculation baseline, and the DFlash2 drafter if vLLM 0.34.0 loads it.
7. Equality noise floor: `dump_greedy.py` baseline at batch 1 and 16 with `--batch-invariant`, then `sh-check-equality`.

## M1: regeneration (exclusive; measured 57 tok/s BF16, 107 tok/s FP8)

`scripts/data/generate_responses.py --limit 10000` (a seeded sample across all sources, ~25M output tokens), resumable in chunks of 1,000: ~5 days BF16 or ~2.7 days FP8 on the Spark, or 4 to 8 hours on a rented H200 (docs/runpod-h200.md). All 50K prompts would be ~128M tokens, which doesn't fit the Spark's schedule or disk budget. Then `scripts/data/to_speculators.py --max-total-tokens 25000000` so hidden states fit on disk (about 1.43 TB).

## M2: hidden states and training

1. **Exclusive:** `speculators/scripts/launch_vllm.py` with target layers `2 26 49` (final layer appended), then `speculators prepare-data` on the token-level rows and `speculators generate-offline-data`. Estimated 18 h for 50M tokens.
2. Check the vLLM startup log line "Using Eagle3 auxiliary layers from config" matches `[2, 26, 49]`.
3. Ablation: `ARM=A|B|C EPOCHS=1` on a ~64K-sample subset. Training needs ~40 GB, so it can share the Spark with lighter jobs.
4. Full run with the winning arm: `bash scripts/train/train_eagle3.sh` (estimated 12 h per epoch at TTT 7).

## M3 and M4: tuning and benchmarks

`run_matrix.py` with k from 3 to 7 and a per-batch-size schedule, then the equality suite at batch 1, 4 and 16, then `sh-make-tables`. H100 runs only after Veer approves a rental.

On the DGX Spark, follow [m3-m4-runbook-spark.md](m3-m4-runbook-spark.md) (scripts in `scripts/spark/m3m4/`): batch-1 BF16 decode is ~3.5 tok/s there, so the full matrix would take weeks.
