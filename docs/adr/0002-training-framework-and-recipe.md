# ADR-002: Train with vLLM speculators, offline hidden states, EAGLE-3 recipe v0

- Status: proposed (Research Engineer, Tech Lead), 2026-11-28
- Details and sources: [docs/research/eagle3-recipe.md](../research/eagle3-recipe.md)

## Decision

1. **Framework: vLLM speculators 0.9.0** (Apache-2.0). It extracts hidden states with the same vLLM build we benchmark, writes checkpoints vLLM loads natively with `"method": "eagle3"` (including EAGLE 3.1 fields), and its trainer is pure Python, so the Spark's aarch64 CPU is not a risk. SpecForge (SGLang only, SGLang-format export, Mooncake), TorchSpec (Ray, Mooncake, multi-GPU) and the original EAGLE repo (unmaintained) were rejected.
2. **Engine pin: vLLM 0.34.0** (aarch64 wheel, CUDA arch list covers GB10). speculators and vLLM pin different torch versions, so they get separate venvs (`env/`).
3. **Recipe v0:** one decoder layer at width 7168 (~1.04B trainable params), taps at vLLM layers `[2, 26, 49]` plus the final layer for the teacher, 32K draft vocab by frequency on our regenerated tokens, TTT 7 with 0.8 decay, KL loss, AdamW at 1e-4 with cosine decay, 8192-token packing, 3 epochs. speculators' defaults differ (TTT 3, Muon, lr 1e-3, extra norms), so every flag is explicit in `scripts/train/train_eagle3.sh`.
4. **Data path:** our own regeneration script stores exact token ids, converted to speculators' token-level rows (`input_ids`, `loss_mask`), so `prepare-data` skips chat-template re-rendering.
5. **Offline hidden states, sized to the disk.** The Spark has one 3.7 TB drive with 3.0 TB free (checked 2026-11-29), so the full 50M tokens (2.9 TB at 57 KB per token) does not fit next to weights, caches and checkpoints. v0 caps hidden states at about **25M tokens (1.43 TB)** with `to_speculators.py --max-total-tokens`, a seeded prefix of the regenerated rows, so a later, larger run is a superset. Measured on 2026-11-29 (docs/results/spark-smoke-001.md), responses average ~2,560 output tokens, so all 50K prompts would be ~128M tokens: about 26 days in BF16 or 14 in FP8 on the Spark. So v0 regenerates only what the budget can hold: a seeded sample of ~10K prompts across all sources (`generate_responses.py --limit 10000`, about 25M output tokens), then `--max-total-tokens` trims to fit. If 25M tokens underfits, options are a second 25M shard trained after deleting the first, or online mode.

   *Online mode considered and rejected for the Spark (2026-11-29).* Online skips the disk cache by re-running the 33B target inside every training epoch. For 25M tokens, 3 epochs at TTT 7 plus the A/B/C ablation: offline is about 31 Spark-hours (9 h extraction once, ~6 h per epoch, ~4 h ablation) and 1.43 TB of disk; online is about 54 Spark-hours (the ~9 h of target prefill repeats each epoch and each ablation arm) and needs the BF16 target and trainer resident together, an estimated 107 to 148 GB of 128 GB unified memory, where an OOM takes down the whole machine and the Spark can't be shared with other jobs. An FP8 target would fit but trains the head on FP8 hidden states while it is served next to a BF16 target. Offline also lets training share the Spark (trainer ~40 GB). Online stays the option for a rented 141 GB GPU if we ever want all 50M tokens without the disk cap.

   *Where rented GPUs help most.* The long pole is response regeneration, not training. Measured on the Spark: 57 tok/s in BF16 and 107 tok/s in FP8 (200 rows, `--gpu-memory-utilization 0.80`), so ~25M output tokens take about 5 days in BF16 or 2.7 days in FP8. One H200 (141 GB, ~17x the Spark's memory bandwidth, twice the KV room) should do it in BF16 at an estimated 1,000 to 2,000 tok/s: 3.5 to 7 hours plus ~1 hour of setup, about $16 to $29 at RunPod Community ($3.59/h; Secure $5.29/h; runpod.io/pricing, updated 2026-11-26). FP8 on the Spark is the free fallback, at the cost of training on FP8-generated text for a BF16-served target. Any rental needs Veer's yes, inside his $100 total cap.
6. **EAGLE 3.1 ablation:** three arms (paper EAGLE-3, speculators default, EAGLE 3.1) on a ~64K-sample subset, one epoch each, before the full run.

## Consequences

- **No tree drafting.** vLLM removed EAGLE tree drafting after v0.20 and now verifies one chain per request. "Tree settings" in the original plan become: draft length k (1 to 7) and a per-batch-size schedule via `num_speculative_tokens_per_batch_size`. Tree verification in vLLM is an open area (PR #64844) and a possible later upstream contribution.
- **Layer numbering trap.** SpecForge/SGLang count layers one lower than vLLM. We always write vLLM numbering, and the runbook checks vLLM's startup line "Using Eagle3 auxiliary layers from config" against the training config.
- **Equality is not bit-guaranteed** on current vLLM (RFC #54506). ADR-003's protocol (batch-invariant mode, noise floor, near-tie analysis) applies.
- **Spark time is dominated by response regeneration**, not training: measured 57 tok/s (BF16) and 107 tok/s (FP8), so ~25M output tokens take ~5 or ~2.7 days, versus ~9 h for hidden-state extraction and ~6 h per training epoch on 25M tokens (training figures are still estimates at ~50 TFLOPS effective BF16 on GB10).
- **Calibration:** a public EAGLE-3 head for Qwen3-32B in vLLM accepts 2.15 to 2.49 tokens per step at k=3. Our 2x bar at batch 1 on the Spark needs about 2.2 at k=3 (bandwidth estimate), and an H100 with an FP8 target needs about 2.5 to 2.9.

## Open

- speculators has no gradient-clipping flag in its CLI docs; the paper uses 0.5. Check the trainer code before the full run.
- Whether vLLM uses the target's embedding if we drop speculators' saved copy (2.4 GB). Keep it until verified.
