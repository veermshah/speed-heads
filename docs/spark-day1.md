# Spark day-1 smoke test

Speed Heads, Spark day-1 smoke test. This is a short test only (about 3 to 4 hours, mostly the two 200-row generation runs). Do not start the full 50K-prompt regeneration or any multi-day job.

Context: we are training an EAGLE-3 draft head for Nanbeige/Nanbeige4.3-33B. The repo is github.com/veermshah/speed-heads (private; gh on this machine is signed in as veermshah). docs/runbook.md "Day 1" is the plan; this message covers steps 1 to 5 of it.

Where things go: everything for Speed Heads lives inside the clone at ~/projects/veer/speed-heads, and nothing goes anywhere else on this machine. That includes model weights and the Hugging Face cache, pip/vLLM/Triton/torch caches, the venvs, prompts, generations, the hidden-state cache later on, and run logs. `source env/spark.env.sh` (from the repo root) sets HF_HOME, XDG_CACHE_HOME, PIP_CACHE_DIR and the other cache variables to paths inside the clone; source it in every new shell before running anything. Those paths are git-ignored.

Rules for this run:
- Two Python processes already use the GPU (PIDs 3984 and 4049). Do not kill, pause or renice them. Fit around them.
- Spend no money, upload nothing to Hugging Face, push nothing to main and open no PR. Work on a new branch called spark-day1 and push only that branch.
- Keep total new disk use under about 250 GB, all of it inside ~/projects/veer/speed-heads.
- If a step fails in a way you can't fix with a small change, stop and write down the exact error instead of working around it.

Steps:
1. `mkdir -p ~/projects/veer && cd ~/projects/veer && git clone https://github.com/veermshah/speed-heads` (if it already exists, `cd speed-heads && git fetch`). Then `cd ~/projects/veer/speed-heads && git checkout -b spark-day1 origin/disk-budget` (that branch has the disk budget, env/spark.env.sh, and a `--limit` that samples across all sources). Then `source env/spark.env.sh` and check `echo $HF_HOME` prints a path inside the clone.
2. Record hardware: write the output of `nvidia-smi`, `free -g` and `df -h ~/projects/veer/speed-heads` to `env/spark.hw.txt`.
3. vLLM env: `python3 -m venv .venv-vllm && . .venv-vllm/bin/activate && pip install -U pip && pip install -r env/vllm-spark.in`. Then run `python -c "import torch, vllm; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_capability(), vllm.__version__)"` and put the output at the top of `env/spark.hw.txt`. We expect torch 2.14.0, CUDA 13.x, True, (12, 1), vllm 0.34.0. If CUDA is unavailable or vllm won't import, stop here and report. Then `pip freeze > env/vllm-spark.lock.txt`. (Skip the speculators venv for now.)
4. Download the target: `hf download Nanbeige/Nanbeige4.3-33B` (or `huggingface-cli download` on an older hub), about 66 GB, which lands under .hf inside the clone. Write the resolved commit sha into `revision:` in `configs/models/nanbeige4.3-33b.yaml`.
5. Prompts: `sh-build-prompts --config configs/data/prompt_mix.yaml --out data/prompts/mix-v0.jsonl` (CPU only). Some column paths are marked `# VERIFY`. If a source fails because a field path or split name is wrong, look at a few rows of that dataset, fix the path in the config, and note each fix. If it can't be fixed quickly, drop nothing silently: stop and report which source failed and why.
6. Throughput test, BF16: `python scripts/data/generate_responses.py --model Nanbeige/Nanbeige4.3-33B --revision <sha> --prompts data/prompts/mix-v0.jsonl --out runs/smoke/gen-bf16.jsonl --limit 200 --chunk 200 --gpu-memory-utilization 0.80 2>&1 | tee runs/smoke/gen-bf16.log` (create runs/smoke first). If vLLM runs out of memory at startup because of the other processes, lower `--gpu-memory-utilization` in steps of 0.05 (not below 0.65) and note the value that worked.
7. Same with `--quantization fp8`, `--out runs/smoke/gen-fp8.jsonl`, log to `runs/smoke/gen-fp8.log`.
8. Write `docs/results/spark-smoke-001.md` with: the torch/vllm/CUDA line, the gpu-memory-utilization used, and for BF16 and FP8 the rows done, rows skipped, total output tokens, wall time and tok/s (from the "chunk ..." log line), plus the average output tokens per row. Also note any config fixes from step 5 and `du -sh` of .hf, .cache, .venv-vllm and data. Data, runs and caches are git-ignored; don't force-add them.
9. `git add env/ configs/ docs/results/ && git commit -m "Spark day-1 smoke test results"` and `git push -u origin spark-day1`. Then stop. Leave the downloaded model and prompts in place.

When done, reply with: the torch/vllm/CUDA line, BF16 and FP8 tok/s, average output tokens per row, gpu-memory-utilization used, any config fixes, disk used, and the pushed commit sha.

10. After you finish: Agent Hijack Lab milestone 1 runs on this machine next. Leave the downloaded model and prompts in place, but make sure no vLLM server, generation script or other GPU process of ours is still running (check `nvidia-smi`; only PIDs 3984 and 4049 should remain).
