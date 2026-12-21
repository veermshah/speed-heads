# M3 and M4 on the DGX Spark: runbook

Written 2026-12-21, while the v0 head (arm A, 3 epochs) trains in tmux `m2-train` (expected done
around Tue 2026-12-22 14:30 CST). Everything below uses the pinned vLLM 0.34.0 in `.venv-vllm` for
both baseline and speculative runs, BF16 target `Nanbeige/Nanbeige4.3-33B` at
`df919e1e2cf077a22204c78b6c826bf3db18bc08`.

## TL;DR: the commands

Run each GPU step in its own tmux session so it survives SSH drops. Every script runs a preflight
first. It refuses to start while `speculators.train` is running, while any GPU job over 2 GiB is
running, or while the port is taken. Each server start also waits for MemAvailable >= 95 GiB.

```bash
cd ~/projects/veer/speed-heads
bash scripts/spark/m3m4/export.sh                                  # CPU, ~1 min
tmux new -d -s m3m4-sanity 'bash scripts/spark/m3m4/sanity.sh 2>&1 | tee runs/bench/sanity.log'   # ~25 min
tmux new -d -s m3 'bash scripts/spark/m3m4/m3.sh 2>&1 | tee -a runs/bench/m3.log'                 # ~6 h
tmux new -d -s m4 'bash scripts/spark/m3m4/m4.sh 2>&1 | tee -a runs/bench/m4.log'                 # ~48 h (REPEATS=1: ~16 h)
tmux new -d -s m4-eq 'bash scripts/spark/m3m4/m4_equality.sh 2>&1 | tee -a runs/bench/m4-eq.log' # ~12 h
```

(`mkdir -p runs/bench` first.) Every step is resumable: rerun the same command and finished
cells or dumps are skipped (`run_matrix.py --skip-done`, and `m4_equality.sh` skips a dump if its
output exists). To see the plan and its estimate without touching the GPU, append `--dry-run` to
`m3.sh` or `m4.sh`.

## Wall time on the Spark

**Correction to the earlier premise.** The 57 tok/s in `docs/results/spark-smoke-001.md` is
*aggregate* throughput with up to 128 sequences in flight. At batch 1 the BF16 target reads ~66 GB
of weights per step at 273 GB/s, so decode is at most ~4.1 tok/s (~3.5 realistic). That makes
the full ADR-003 matrix (`configs/bench/matrix.yaml`: 444 prompts x 1,024 tokens x 3 repeats x
batch 1/4/16 x baseline + 5 k values) **~620 h (~26 days)** on the Spark. The Spark configs below
are sized to fit in days, not weeks.

The estimates come from `run_matrix.py --dry-run` with the `estimate:` blocks in the configs
(baseline 3.5 / 13.5 / 45 tok/s at concurrency 1 / 4 / 16; speculative speedup 1.8 / 1.6 / 1.3x;
5 min per server start). These are estimates. After the sanity run, put the measured tok/s into
the `estimate:` blocks and re-run `--dry-run`.

| Step | What | GPU | Est. wall time |
|---|---|---|---|
| export | newest checkpoint -> `runs/release/v0-armA`, checked | no | ~1 min |
| sanity | 2 servers + 2 batch-invariant dumps on 4 GSM8K prompts | yes | ~25 min |
| M3 | k = 1..7 + baseline, concurrency 1/4/16, small seeded subsets at 512 tokens | yes | ~6 h |
| M4 speed | baseline, best k, per-batch schedule; 3 repeats | yes | ~48 h (~16 h with `REPEATS=1`) |
| M4 equality | token-level, batch-invariant (see below) | yes | ~12 h (batch-invariant slowdown assumed 0.7x) |
| optional | DFlash2 comparison (`DFLASH=1 bash m4.sh`, needs `HF_HUB_OFFLINE=0` for the download) | yes | +~13 h |
| **Total** | | | **~66 h (~2.8 days); ~35 h with `REPEATS=1`** |

## What vLLM 0.34.0 needs for this checkpoint

Paths are relative to `.venv-vllm/lib/python3.12/site-packages/vllm/`.

- **Invocation:** `vllm serve Nanbeige/Nanbeige4.3-33B --revision <sha> --speculative-config
  '{"method": "eagle3", "model": "<abs path to release dir>", "num_speculative_tokens": k}'`.
  `num_speculative_tokens` must be passed. speculators configs have no `n_predict`, so
  `resolve_num_speculative_tokens` (`v1/worker/gpu/spec_decode/speculator_config.py:275`) leaves it
  unset and `:225` raises. The `speculative_tokens: 7` inside the checkpoint is used only when the
  checkpoint itself is passed as `--model` (`transformers_utils/config.py:833-905`), which we
  don't do.
- **Config accepted as is.** A config with no `model_type` but a `speculators_config` is loaded as
  `SpeculatorsConfig` (`transformers_utils/config.py:366-371`). `speculators_model_type` must be
  `eagle3` (`configs/speculators/base.py:51`) and `transformer_layer_config` must be present
  (`:88`). `architectures: ["Eagle3DraftModel"]` is replaced by `Eagle3LlamaForCausalLM` from
  `transformer_layer_config.model_type == "llama"` (`configs/speculators/algos.py:39-46`). I loaded
  the smoke checkpoint's config through vLLM's own `get_config` on the CPU: architectures
  `Eagle3LlamaForCausalLM`, aux layers `[2, 26, 49]`, draft vocab 32000, `norm_before_residual`
  True, `norm_before_fc`/`fc_norm`/`norm_output` False (arm A).
- **Tap layers:** `eagle_aux_hidden_state_layer_ids` is copied over (`algos.py:47-50`) and used by
  the target (`v1/worker/gpu/spec_decode/eagle/eagle3_utils.py:103-110`, logged at `:26` as "Using
  Eagle3 auxiliary layers from config"). The M2 extraction used the same field and code path, so
  training and serving tap the same layers. `sanity.sh` greps the serve log for that line.
- **Vocab mapping:** no separate d2t/t2d files. The draft-to-target map is the `d2t` tensor inside
  `model.safetensors`, loaded as `draft_id_to_target_id` (`model_executor/models/llama_eagle3.py:416-420`;
  `t2d` is skipped at `:416`). It holds offsets: target = arange(32000) + d2t (`:376-385`). If
  `d2t` were missing, the map would stay all zeros (`:338-345`). The server would start, but every
  draft id would map to the wrong token and acceptance would be near zero, with no error. In the
  smoke checkpoint, `d2t` is present, consistent with `t2d`, injective, maps into the target vocab
  (max id 166106) and includes EOS 166101.
- **Tensor names:** stored without a `model.` prefix. vLLM adds it itself (`llama_eagle3.py:428-429`).
  `embed_tokens.weight` (2.4 GB) is present and loaded.
- **Files:** only `config.json` and `model.safetensors` are needed. Locally the loader globs
  `*.safetensors` first and stops there (`model_executor/model_loader/default_loader.py:188,231`),
  so the `.pt` files would be ignored. Still, the release dir leaves out `optimizer_state_dict.pt`
  (3.2 GB), `scheduler_state_dict.pt`, `training_state.json` and `train_command.txt` (which has
  local paths), so they never get uploaded. `export_head.py` does this and writes
  `release_manifest.json` with sha256s.
- **Sliding window (not a bug, but worth knowing):** speculators 0.9.0 makes every draft layer
  `sliding_attention` with a 2048-token window by default, and the checkpoint says so. vLLM applies
  the same window to the draft layer (`model_executor/models/llama.py:185-204`, using
  `target_layer_count`), so training and serving match. The target has full attention, so vLLM
  runs a hybrid KV cache. Benchmark prompts are at most 479 tokens plus 1,024 output, so the
  window never binds in M3/M4. If the hybrid KV cache fails to start on GB10, report it rather
  than editing `layer_types`: that would change what the head sees past 2,048 tokens.
- **Max model len:** the draft's `max_position_embeddings` (524288) is above the target's, so the
  draft just follows the target's `--max-model-len` (`config/speculative.py:1442`). We serve 16384.
- **Per-batch-size schedule:** `num_speculative_tokens_per_batch_size: [[1,1,k1],[2,4,k4],[5,16,k16]]`
  (`config/speculative.py:570`). It must start at batch 1 (`v1/spec_decode/dynamic/utils.py:67-72`),
  and each row is clipped to `num_speculative_tokens`, which `speculative_config()` sets to the
  largest k.

`scripts/bench/export_head.py --check-only --checkpoint <dir>` runs all of these checks with no
torch and no GPU. The smoke checkpoint passes, with one warning (the sliding window).

## Fixes made in this pass (things that would have failed on the day)

1. **`prepare_prompts.py` crashed** on transformers 5.x: `apply_chat_template(tokenize=True)`
   returns a BatchEncoding, so `list()` gave `['input_ids', 'attention_mask']`. This is the same
   bug fixed earlier in `generate_responses.py`. New `as_token_ids()` helper, with a test.
2. **Double BOS in every benchmark prompt.** Nanbeige's BOS is `<|im_start|>`, which the chat
   template also writes first, and `/v1/completions` adds BOS again by default. The old
   workaround (strip the template's BOS text) does not round-trip, because sentencepiece then
   tokenizes `system` as `▁system` (id 808 instead of 8481), so it raised on all 80 MT-Bench
   prompts. Now prompts keep the template's text and are sent with `add_special_tokens: false`
   (`--extra-body`). The prompt files store `prompt_token_ids`. `dump_greedy.py` passes ids
   directly. After each server starts, `run_matrix.py` calls the server's `/tokenize` on three
   prompts per dataset and refuses to benchmark if they differ from the template ids. Verified on
   the CPU: all 444 prompts render and round-trip.
3. **Memory:** the Spark configs and `dump_greedy.py` now default to `--gpu-memory-utilization 0.70`
   (was 0.85), and `run_matrix.py` refuses more than 0.70 on `spark`. Before each server start it
   waits for MemAvailable >= 95 GiB. A guard thread stops *our own* server's process group if
   MemAvailable drops below 8 GiB. Servers start in their own session, so the EngineCore child is
   stopped with them, never orphaned holding ~70 GB.
4. **Warm-up cost:** `vllm bench serve --num-warmups 8` replays the first prompt at full length
   before *every* run, which is over 30 min at batch 1. Now there is one short warm-up pass per
   server (8 requests x 128 tokens, discarded) and the measured runs use 0.
5. **Resume and filtering:** `--skip-done`, `--only`, `--exclude`, `--repeats`, `--dry-run`, and
   per-batch prompt counts (`n_by_batch`, which are part of every record and of the baseline
   match).
6. **k selection:** `scripts/bench/pick_k.py` picks the best single k and a per-batch schedule
   from M3 (geometric mean of speedup over datasets). M4's `from_pick` entries read it. A schedule
   that uses one k everywhere is dropped as a duplicate run.
7. **Tables:** the Method column shows `eagle3-k4` or `eagle3-sched`. `sh-make-tables --equality`
   fills the "Greedy match" column from the served-path text check.

## Step details

### (a) Export the release dir (CPU)

`bash scripts/spark/m3m4/export.sh` takes the newest checkpoint under `runs/train/v0-armA/`. Use
`CKPT=runs/train/v0-armA/<n>` to choose one, and `RUN=` / `HEAD_DIR=` to change names. It
refuses if any check fails or if the output dir is not empty. Output: `runs/release/v0-armA/`
with `config.json`, `config.py`, `model.safetensors` and `release_manifest.json`.

### (b) Sanity check (~25 min; "5 minutes" is not possible)

Two 62 GB engine starts alone take ~10 min, so a 5-minute check can't compare a head against a
baseline. `sanity.sh` does the following:

1. `configs/bench/spark-sanity.yaml`: baseline and eagle3 k=3 servers, 4 GSM8K prompts x 128
   tokens at concurrency 1 and 4. This checks the `/tokenize` round trip. It fails if a
   speculative run reports zero drafts. It prints tok/s, TPOT, acceptance length and
   per-position acceptance.
2. Served-path greedy texts, eagle3 vs baseline (`check_bench_equality.py`).
3. Token-level check in batch-invariant mode (`VLLM_BATCH_INVARIANT=1`, batch 4, top-2 gaps).
   This is the M4 equality path. Batch-invariant mode is beta in 0.34.0 and untested here with
   EAGLE-3 on GB10 (sm_121). Skip it with `SKIP_BI=1`.

What to look for: the log line `Using Eagle3 auxiliary layers from config: (2, 26, 49)` (or a
list); acceptance length well above 1 (around 2 or more at k=3 for a trained head; a
near-1.0 value means the vocab map or tap layers are wrong); identical texts; batch-1 tok/s near
3.5 for the baseline. Also check whether the serve log warns "FlashInfer kernels are disabled"
(seen in a CPU-only import here). If it does on the GPU too, record it. It can change kernel
choice, so baseline and head runs must at least have it the same way.

### (c) M3: draft-length sweep (~6 h)

`m3.sh` runs `configs/bench/spark-m3.yaml`: baseline plus k = 1..7, at concurrency 1/4/16, with 4/8/32
prompts per dataset, 512 tokens and 1 repeat. Every k sees the same seeded prompts, so the
comparison is paired. It then writes `runs/bench/spark-m3-pick.json` (best single k, schedule,
mean acceptance by k) and `runs/bench/spark-m3-table.md`. M3 numbers are for choosing k, not for
publication.

### (d) M4: speed matrix (~48 h with 3 repeats)

`m4.sh` runs `configs/bench/spark-m4.yaml` with `--pick`. Methods: baseline, eagle3 at the best
single k, and eagle3 with the per-batch schedule (if it differs). Thinking mode is on, with a
1,024-token cap and 3 repeats (median, with min and max kept). Concurrency 16 runs every MT-Bench
prompt (80) and 80 each of HumanEval and GSM8K. Concurrency 4 and 1 run seeded subsets of 32 and
16 per dataset. Outputs: `runs/bench/spark-m4.jsonl`, raw files in `runs/bench_raw/spark-m4/`,
`runs/bench/spark-m4-text-eq.jsonl`, and the table `runs/bench/spark-m4-table.md`.
`REPEATS=1 bash scripts/spark/m3m4/m4.sh` gives a first look in ~16 h. Rerunning without it later
does *not* add repeats to finished cells. Delete those records first if you want 3.

### (e) M4: token-level equality (~12 h)

`m4_equality.sh` works in batch-invariant mode. In that mode the baseline's output doesn't depend
on batch size, so a single baseline dump at batch 16 (every prompt, top-2 gaps) is the reference
for all candidates. The batch-1 noise run (8 per dataset) checks that assumption. The final
eagle3 config runs at batch 16 (every prompt), batch 4 (16 per dataset) and batch 1 (8 per
dataset). Reports go to `runs/eq/m4/summary.txt` and `runs/eq/m4/*.report.json`: strict
exact-match rate, plus each mismatch with its position and top-1 vs top-2 gap (near-tie below
`tie_eps` 0.25). The script exits non-zero on any mismatch.

## Deviations from ADR-003 that need a sign-off before publishing

- Batch 1 and 4 use seeded subsets (16 and 32 per dataset for speed; 8 and 16 for token-level
  equality), not every prompt. Full sets at batch 1 would be ~35 h per method per repeat.
- Token-level equality at batch 1 and 4 compares against the batch-16 batch-invariant baseline
  (justified by batch invariance, and checked by the noise run). The served-path speed runs add
  a text-level check on every speed cell. That check is not batch-invariant, so a flip there is
  reported, not failed.
- Warm-up is one 8 x 128-token pass per server instead of 8 full-length requests before each run.
- Not changed: the H100 runs. A per-batch speedup >= 2x at batch 1 still needs acceptance
  length ~2.2 at k=3 (ADR-002).
