# Spark M2 helper scripts

Copies of the scripts that ran M2 on the DGX Spark (the live copies sit in git-ignored `runs/`).
Paths inside assume the clone at `~/projects/veer/speed-heads` and their `runs/m2-*` homes.

- `hs_serve.sh`: vLLM 0.34.0 hidden-state server via speculators `launch_vllm.py`, layers 2 26 49, port 8017, max-model-len 8320, gpu-memory-utilization 0.65.
- `hs_extract.sh`: resumable `speculators generate-offline-data` client (concurrency 8, timeout 900 s).
- `hs_memguard.sh`, `train_memguard.sh`: stop only our own job if MemAvailable < 15 GiB (the Spark's 121 GB is unified memory shared with other containers).
- `train_supervisor.sh`: runs in tmux (`tmux new -d -s m2-train 'bash runs/m2-train/run_full.sh'`), waits for 55 GiB free, starts the guard, runs `scripts/train/train_eagle3.sh` (arm A, 3 epochs, quarter-epoch checkpoints) in its own session, and resumes from the last checkpoint after any stop, up to 20 attempts.
