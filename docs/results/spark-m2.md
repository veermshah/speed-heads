# Spark M2: hidden states and head v0 training (2026-11-30 to ...)

Status: **steps 1 to 6 complete; step 7 (training, arm A, 3 epochs) running.** This follows
docs/spark-m2-instruction.md on the DGX Spark (GB10). Every number below is computed from the run
logs and output files named next to it. The training section stays a placeholder until the run
finishes.

## Step 1: preflight (`env/spark.hw.txt`, "M2 preflight 2026-11-30T12:59:11-06:00")

- Branch `spark-m2` created at 12:59:11 (git reflog: "moving from disk-budget to spark-m2", at f59b886).
- `nvidia-smi`: GB10, driver 580.178.04, CUDA 13.0, 0% utilization, 11 W. Compute processes:
  only the pre-existing PIDs 3984 (`python3`, 170 MiB) and 4049 (`/usr/local/bin/python3`, 311 MiB),
  plus Xorg, gnome-shell and gnome-remote-desktop. No Speed Heads process.
- `free -g`: 121 total, 11 used, 109 available.
- `df -h .`: 3.7T size, 790G used, **2.8T available** (more than the 1.7 TB needed before step 6).

## Step 3: generated data (`data/gen/_pull/gen/v0/mix-v0-gen.jsonl`)

Pulled from `veermshah/speed-heads-data` `gen/v0/` at 13:04 on 2026-11-30. `runs/m2-pull.log` has one
line, the download path (`path=.../data/gen/_pull`). The generation run's meta file
(`mix-v0-gen.meta.b119e440cdcb.json`) records an H200, vLLM 0.34.0, the pinned revision `df919e1e`,
`max_tokens` 6144, `max_model_len` 16384, seed 1234.

| Check | Result |
|---|---|
| Lines | **10,000** (expected 10,000) |
| Lines that parse as JSON | 10,000 (0 failures) |
| Unique `id`s | 10,000 (0 duplicates, 0 missing) |
| Total output tokens | **27,827,362** |
| Turns | 10,788 (finish `stop` 8,136, `length` 2,652) |
| Rows by domain | chat 3,960, code 3,538, math_reasoning 2,502 |

Total output tokens is the sum of `len(turn["output_token_ids"])` over every turn of every row. The
file has no token-count field: each row has `domain, id, license, skipped, source, thinking, turns`,
and each turn has `finish_reason, input_token_ids, output_text, output_token_ids`. That averages
2,783 output tokens per row. Five rows (all `wildchat_en_multiturn`) have `skipped` set, e.g.
`'turn 3 context 16442 tokens'`. They still carry 3 turns each.

## Step 4: token rows (`runs/m2-to_spec.log`)

The stats line, verbatim:

```
{"records": 10000, "turns": 10788, "rows": 10253, "truncated": 383, "trainable_tokens": 25733060, "budget": {"kept_rows": 7858, "dropped_rows": 2395, "total_tokens": 24999722, "tokens_by_domain": {"chat": 8386382, "code": 8926041, "math_reasoning": 7687299}, "est_hidden_state_bytes": 1433584058368}}
```

So: **7,858 rows kept, 2,395 dropped, 24,999,722 tokens** (chat 8.39M, code 8.93M, math/reasoning
7.69M) against the 25,000,000 budget, with `--seq-length 8192 --seed 0`. The output is
`data/spec/mix-v0.jsonl`. Its meta file records the git sha as `f59b886…-dirty`.

## Step 5: speculators venv and prepare-data

**Install** (`runs/m2-spec-install.log`): `pip install -r env/speculators-spark.in` ended with
"Successfully installed", including `speculators-0.9.0`, `torch-2.14.1`, `transformers-5.19.0`,
`datasets-5.1.0` and `tokenizers-0.23.3`. The freeze is in `env/speculators-spark.lock.txt`.

**Tokenizer fast vs slow check: passed (rerun 2026-12-21, CPU only).** The original Nov 30 run in
`.venv-tokcheck` left no recorded result, so it was rerun with its output kept in
`runs/m2-tokcheck/tokcheck.log`: `LlamaTokenizerFast` vs `LlamaTokenizer` (`trust_remote_code=True`,
pinned revision, transformers 4.57.6) on the `output_text` of 200 random rows (seed 0) of
`mix-v0-gen.jsonl`: 218 texts, 524,861 tokens, **0 mismatches**. As a cross-check, decoding the
stored vLLM `output_token_ids` reproduces the stored `output_text` for 218/218 texts.

**prepare-data** (`runs/m2-prepare.log`, 13:07:53 to 13:08:03): "Loaded 7858 samples",
"Speculator-format rows: using their loss mask, skipping render". It wrote `data/prepared`. Computed
from that dataset and from `data/prepared/token_freq.pt`:

| | Value |
|---|---|
| Rows | 7,858 |
| Tokens (sum of `seq_len`) | 24,999,722 (matches step 4) |
| Rows at the full 8,192 tokens | 284 (shortest row 56 tokens) |
| Trainable tokens (`loss_mask` = 1) | 19,777,104 (79.1% of all tokens) |
| Distinct trainable token ids | 99,008 |
| **Draft vocab coverage, top 32,000 ids** | **97.93%** of trainable-token occurrences |
| Coverage at top 8k / 16k / 64k (for comparison) | 90.66% / 94.83% / 99.65% |

`token_freq.pt` counts only trainable tokens: its total equals the `loss_mask` sum. The log doesn't
print a coverage figure; I computed it as the sum of the 32,000 largest counts over the total. The
training run wrote the draft vocab map at its start (`d2t-32000.npy`, `t2d-32000.npy`, 2026-12-21
16:07). It selects 32,000 ids with the same 97.93% coverage: 31,789 of them are in a strict
top-32,000 ranking, and the rest differ only by tie-breaks at the cutoff count.

## Step 6: hidden states

### Server

- vLLM 0.34.0 through speculators' `scripts/launch_vllm.py` (`runs/m2-hs/serve.sh`): BF16, the
  pinned revision, `--max-model-len 8320`, 127.0.0.1 port **8017**. Port 8000 was taken
  (`serve-port8000-fail.log`: `OSError: [Errno 98] Address already in use`).
- Startup line, in both `serve-run1.log` (2026-11-30 14:05:38) and `serve.log` (2026-12-01 10:08:54):
  `Using Eagle3 auxiliary layers from config: (2, 26, 49, 52)`. The instruction says to expect
  `[2, 26, 49]`. The fourth id, 52, is the final layer that launch_vllm appends for the teacher, as
  the instruction describes. `runs/m2-hs/provenance/vllm_command.txt` shows
  `eagle_aux_hidden_state_layer_ids: [2, 26, 49, 52]`, and every output file holds 4 layers.
- `--gpu-memory-utilization`: 0.70 for run 1, then 0.65 for run 2 (see below).
- Client (`extract.sh`): `speculators generate-offline-data --concurrency 8 --request-timeout 900
  --validate-outputs`, resumable (files already written are skipped).
- File format (from the `hs_0.safetensors` header): `hidden_states` BF16 `[seq_len, 4, 7168]` plus
  `token_ids` I64 `[seq_len]`. That is 4 × 7,168 × 2 + 8 = **57,352 B per token** before the
  header.

### Runs

Each file's index and mtime places it in a run. Token counts come from `data/prepared` `seq_len`.
Wall time is the client's "Timing: … elapsed" line, or `real` from `time` where no Timing line was
printed.

| Run (log) | Start | New files | Tokens | Errors | Wall time | samples/s | tokens/s |
|---|---|---|---|---|---|---|---|
| Failed first smoke (`smoke-try2.log`) | 11-30 13:12 | 17 | 21,073 | many (`max_tokens must be at least 1, got 0`, aborted requests) | ~595 s (log timestamps) | – | 35 |
| Smoke (`smoke.log`) | 11-30 15:39:37 | 183 | 628,639 | 0 | 623.1 s | 0.29 | **1,009** |
| Full, run 1 (`full-run1.log`) | 11-30 16:39:56 | 5,310 | 17,000,183 | 127 | 17,703 s (4 h 55 min, stopped) | 0.30 | 960 |
| Full, run 2 (`full.log`) | 12-01 10:09:44 | 2,346 | 7,343,026 | 2 (samples 7095, 7096) | 6,779.4 s (1 h 53 min) | 0.35 | 1,083 |
| Retry (`full-retry.log`) | 12-01 12:03:48 | 2 | 6,801 | 0 | 6.3 s | 0.3 | 1,080 |
| **Total** | | **7,858** | **24,999,722** | | **25,707 s (7 h 08 min)** | | **972** |

- **Failed first smoke:** this is the 2026-11-30 attempt whose three failures produced the
  instruction's server and client rules (8192-token rows got `max_tokens … got 0`, then aborted
  requests). Its server log wasn't kept separately; `serve-port8000-fail.log` shows the first
  server's settings (`max_model_len` 8192, `gpu_memory_utilization` 0.8). The 17 files it completed
  were verified and reused by the smoke ("Verified 17 cached hidden-states file(s) are readable").
- **Smoke:** rows 0–199 hold 37,262,315,800 B for 649,712 tokens, which is **57,352.05 B/token**
  (expected about 57,344 for the hidden states alone; the first test measured 57,352). At 1,009
  tok/s it projected 6.9 h of extraction and 1.434 TB for 24,999,722 tokens.
- **Run 1 ended on the memory guard, not on an error.** `memguard-run1.log`:
  `2026-11-30T21:34:59-06:00 LOW MEMORY avail_kib=15438948: stopping server and extraction`, then
  `STOPPED` at 21:35:19. 15,438,948 KiB is 14.7 GiB. The current guard script (`memguard.sh`) stops
  under 15 GiB, which is stricter than the instruction's 8 GB; the run-1 version of the script wasn't
  kept. MemAvailable fell from 110 GiB to 21 GiB within 2 minutes of the 0.70 server starting
  (14:04 to 14:06). It stayed around 15–18 GiB in run 1's last 15 minutes. The client log ends with
  `Terminated` at 5,434 of 7,658 (ok=5,307, err=127). Three more files landed during shutdown, so
  run 2 found 5,510 cached. The server's only ERROR (`EngineDeadError`) is in that shutdown sequence.
- **Run 2** used `--gpu-memory-utilization 0.65` with the same guard. MemAvailable never went below
  19 GiB (`memguard.log`). Of its 2,348 samples, 2,346 succeeded. The retry wrote the other 2.
- **The 129 errors** (127 in run 1, 2 in run 2) all logged `Skipping sample N due to error:` with an
  empty message. The cause isn't in the logs, but the evidence points to the client's 10 s wait for
  the server's `.lock` file. That wait raises a `TimeoutError` with no message
  (`speculators/data_generation/vllm_client.py`). Each of the 129 leftover staging files still has
  its `.lock` file beside it. Every errored sample was redone in a later run.
- The overall rate is 24,999,722 tokens over the 25,707 s the clients ran, about **972 tok/s**
  (995 tok/s without the failed first smoke). That excludes server startup and the 12.5 h gap
  between run 1 stopping (11-30 21:35) and run 2's server starting (12-01 10:07). Calendar time from
  the first server start to the last file was about 23 h (11-30 13:09 to 12-01 12:04).

### Output and disk

| | Value |
|---|---|
| Files in `data/hidden_states` | **7,858** `hs_<i>.safetensors`, one per prepared row, none missing or extra |
| Total bytes (`du -sb`) | **1,433,785,358,528 B** (1.434 TB, 1.304 TiB) |
| Measured bytes per token | 1,433,785,358,528 / 24,999,722 = **57,352.05 B/token** (per file 57,352.02 to 57,354.86) |
| vs. to_speculators estimate | 1,433,584,058,368 B (57,344 B/token): actual is 201,300,160 B (0.014%) more, i.e. the 8 B/token `token_ids` plus headers |
| Validation | `--validate-outputs` loaded and checked every file as it was written |
| `df -h` now | 3.7T size, 2.1T used, 1.4T available (2026-12-21) |

**Leftovers:** `data/hidden_states_staging` still holds **129 `.safetensors` files (19,199,865,048 B,
about 19.2 GB / 17.9 GiB) and 136 `.lock` files**. The `.safetensors` files are the 127 failed
requests from run 1 (mtimes 11-30 16:00 to 21:59) and the 2 from run 2 (12-01 11:00). The 7 extra
`.lock` files have no data file and date from run 1. None of these are used: training reads only
`data/hidden_states`. They can be deleted once training no longer needs the disk headroom.

## Step 7: training

Started **2026-12-21 16:26:58 CST** in tmux session `m2-train` (`runs/m2-train/run_full.sh`, a
supervisor that waits for MemAvailable ≥ 55 GiB, starts the memory guard, and retries up to 20
times). The trainer resumes from the newest checkpoint in `runs/train/v0-armA`. Log:
`runs/train/v0-armA/train.log` (also `runs/m2-train/full.log`).

Settings (`runs/train/v0-armA/run.yaml`):

| | |
|---|---|
| Verifier | `Nanbeige/Nanbeige4.3-33B` |
| Draft | 1 layer, target layers `[2, 26, 49]`, draft vocab 32,000, `norm_before_fc: false`, `norm_output: false` |
| Data | `data/prepared` + `data/hidden_states`, `total_seq_len` 8192, `num_workers` 2, `prefetch_factor` 2, `on_missing: raise` |
| Loss | `kl_div`, 7 TTT steps, step loss decay 0.8 |
| Optimizer | AdamW, lr 1e-4, cosine schedule, warmup ratio 0.015 |
| Trainer | 3 epochs, `checkpoint_freq` 0.25 (a checkpoint every quarter epoch), seed 0 |
| Logging | wandb, `WANDB_MODE=offline` |
| `git_sha.txt` | `f59b886…`, plus uncommitted changes at launch. They were committed 4 minutes later as `b9d4272`. |

How it got here:
- The first 40-step smoke launch used speculators' default 12 data-loader workers and prefetch 4.
  The memory guard stopped it after about 1.5 min: shared memory reached 33 GB and MemAvailable fell
  to 11 GB (`runs/m2-train/memguard-try1.log`: `shmem_m=33785` at 16:08:38, then
  `LOW MEMORY avail_kib=11371544` at 16:08:58). Fixed with 2 workers and prefetch 2.
- The 40-step smoke after the fix (`runs/m2-train/smoke.log`) ran at about 5.7–5.8 s per step and
  about 1,100–1,400 tok/s in steady state, with about 65–69 GB of GPU (unified) memory
  (`profile/memory_mb/fwd=6.47e+04`). MemAvailable held steady around 30 GB. One checkpoint is
  4.47 GB of model plus 3.24 GB of optimizer state (`runs/train/smoke-armA/0`: 4,474,231,400 B and
  3,244,421,017 B).
- An epoch is 3,553 training steps (the smoke's progress bar showed `39/3,553`). The smoke's
  5.8 s/step suggested about 5.8 h per epoch, but the full run measured **6.58 s/step** over steps
  20–73 (16:27:38 to 16:36:36), so about **6.5 h of training per epoch plus a ~385-batch validation
  pass, ~20–21 h for 3 epochs** (finish around 13:00–14:00 CST on 2026-12-22).

Caveats on that projection, from the same smoke log:
- Not every step was at the 5.7–5.8 s rate. Over its 40 steps the median was 5.9 s. Leaving out the
  roughly 60 s checkpoint steps (`CKPT_FREQ=0.002` saved every few steps), the mean was 8.4 s,
  because several steps took 12–21 s. If that holds, an epoch is closer to 8.3 h.
- The smoke then ran a validation pass of 385 batches after its epoch. The SIGTERM at 16:26:20 came
  24 batches into that pass (`24/385`). The 5.8 h/epoch figure doesn't include validation.

The smoke's `Exit status: 1` is the SIGTERM, not a training failure. It came after
`Checkpoint saved to runs/train/smoke-armA/0` (16:22:37).

Training ran 2026-12-21 16:27:03 to 2026-12-22 13:23:09 CST (**20 h 56 min**), one supervisor
attempt, no memory-guard stops (`runs/m2-train/supervisor.log`: `attempt 1: starting`, then
`DONE rc=0`). Quarter-epoch checkpoints were saved as planned. Final checkpoint:
`runs/train/v0-armA/2` (`checkpoint_best -> 2`, 7.2 GB with optimizer state). After the run,
`nvidia-smi` lists no process of ours (only the desktop, open-webui and comfyui).

Validation (10% held-out split, end of each epoch). "Acc. step k" is speculators' `full_acc_k`:
the share of positions where the draft got steps 0..k all right, i.e. the chance a k+1-token
draft is fully accepted. Train loss is the mean of `train/loss` over the last 200 steps of the
epoch (weighted TTT loss, decay 0.8).

| Epoch | Train loss | Val loss | Acc. step 0 | 1 | 2 | 3 | 4 | 5 | 6 | Wall time (train + val) | Peak GPU memory |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 11.87 | 11.845 | 0.497 | 0.256 | 0.137 | 0.074 | 0.041 | 0.023 | 0.013 | 6 h 26 m + ~17 m | 65.2 GB |
| 1 | 8.69 | 9.148 | 0.582 | 0.345 | 0.211 | 0.132 | 0.083 | 0.054 | 0.036 | ~6 h 46 m + ~18 m | 65.2 GB |
| 2 | 6.85 | 8.747 | 0.594 | 0.359 | 0.224 | 0.143 | 0.093 | 0.061 | 0.041 | ~6 h 51 m + ~19 m | 65.2 GB |

Conditional per-step accuracy at epoch 2 (`cond_acc_k`): 0.594, 0.604, 0.624, 0.638, 0.649,
0.662, 0.675.

**Projected acceptance length** (1 + sum of `full_acc_k` for k < K, chain drafting, validation
split, before serving overheads): **2.18 at k=3**, 2.32 at k=4, 2.52 at k=7. ADR-002's
2x-at-batch-1 bar needs about 2.2 at k=3, so v0 sits right at that line; the served number from
M3 decides. Gains flattened between epochs 1 and 2 (val loss 9.15 to 8.75, step-0 accuracy
0.582 to 0.594), so another epoch on the same data is unlikely to help much; more or more varied
data, or the arm B/C ablation, is the next lever.

Peak GPU memory is speculators' `profile/memory_mb/fwd` maximum (65.2 GB of the unified 121 GB);
MemAvailable stayed near 30 GB throughout.
