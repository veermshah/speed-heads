# Runbook: DGX Spark

Order of work once we can reach the Spark. Steps marked **exclusive** keep the 33B target in
memory and should not overlap with other GPU jobs (for example Agent Hijack Lab).

## Day 1: setup and smoke test (about half a day, mostly exclusive)

1. `df -h` and `nvidia-smi`: record free disk and driver in `env/spark.hw.txt`. Offline hidden states need about 3 TB for the full 50M-token run.
2. Create the two venvs from `env/vllm-spark.in` and `env/speculators-spark.in`; commit `pip freeze` output.
3. Download the target and resolve its commit sha into `configs/models/nanbeige4.3-33b.yaml`.
4. `sh-build-prompts --config configs/data/prompt_mix.yaml --out data/prompts/mix-v0.jsonl` (CPU). First run a 100-row load per source to confirm every `VERIFY` path in the config; then write `configs/data/prompt_mix.lock.yaml` with resolved dataset shas.
5. **Exclusive:** `python scripts/data/generate_responses.py ... --limit 500` to measure real regeneration throughput (tok/s) in BF16, and again with `--quantization fp8`. This number sets the M1 schedule.
6. **Exclusive:** `python scripts/bench/prepare_prompts.py ...`, then `python scripts/bench/run_matrix.py --hardware spark --only baseline ...` for the no-speculation baseline, and the DFlash2 drafter if vLLM 0.34.0 loads it.
7. Equality noise floor: `dump_greedy.py` baseline at batch 1 and 16 with `--batch-invariant`, then `sh-check-equality`.

## M1: regeneration (exclusive, estimated 2 to 3 days in BF16)

`scripts/data/generate_responses.py` over all 50K prompts, resumable in chunks of 1,000. Then `scripts/data/to_speculators.py`.

## M2: hidden states and training

1. **Exclusive:** `speculators/scripts/launch_vllm.py` with target layers `2 26 49` (final layer appended), then `speculators prepare-data` on the token-level rows and `speculators generate-offline-data`. Estimated 18 h for 50M tokens.
2. Check the vLLM startup log line "Using Eagle3 auxiliary layers from config" matches `[2, 26, 49]`.
3. Ablation: `ARM=A|B|C EPOCHS=1` on a ~64K-sample subset. Training needs ~40 GB, so it can share the Spark with lighter jobs.
4. Full run with the winning arm: `bash scripts/train/train_eagle3.sh` (estimated 12 h per epoch at TTT 7).

## M3 and M4: tuning and benchmarks

`run_matrix.py` with k from 3 to 7 and a per-batch-size schedule, then the equality suite at batch 1, 4 and 16, then `sh-make-tables`. H100 runs only after Veer approves a rental.
