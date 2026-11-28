# EAGLE-3 training recipe and framework choice for Nanbeige4.3-33B

Owner: Research Engineer. Date: 2026-11-28. Status: draft for ADR-002 (framework) and ADR-003 (EAGLE-3 vs 3.1).

Everything below was read from source code, docs or papers on 2026-11-28 (commits and URLs in "Sources"). Items marked **[unverified]** could not be confirmed from a primary source and need a smoke test on the Spark. Numbers marked **[estimate]** are my arithmetic, not measurements.

## 0. TL;DR

- **Framework: vLLM `speculators` (Apache-2.0, v0.9.0, active daily).** It extracts hidden states with the same vLLM build we benchmark with, writes a checkpoint vLLM loads natively with `"method": "eagle3"`, supports EAGLE 3.1 flags, is pure Python (no aarch64 build risk on the trainer side), and keeps us inside the vLLM ecosystem we want to contribute to.
- **Mode: offline** (extract hidden states once, then train several epochs from disk) if the Spark has about 3 TB free; online only as a fallback. Online needs the 66 GB target and the trainer resident together in 128 GB unified memory and re-runs the target every epoch.
- **Recipe v0:** one Llama decoder layer, hidden 7168, taps at vLLM layer ids `[2, 26, 49]` (+ final layer 52 for the teacher), draft vocab 32,000 built from token frequencies, TTT 7 with 0.8 per-step decay, KL to the target distribution, AdamW lr 1e-4 cosine, clip 0.5, sequence length 8192, about 50M target-regenerated tokens, 3 to 5 epochs.
- **vLLM:** pin **v0.34.0** (released 2026-11-16, aarch64 wheel). EAGLE-3 in vLLM is **chain-only**: tree drafting was removed after v0.20.0 and main "verifies drafts as one chain per request". So "tree settings" tuning becomes K (`num_speculative_tokens`) tuning plus the per-batch-size K schedule.
- **Greedy equality:** exact token equality is not guaranteed by vLLM today (open RFC #54506: the verify pass computes K+1 rows where plain decode computes 1 row, and kernels are not bitwise invariant across that). Use `VLLM_BATCH_INVARIANT=1`, report exact-match rate, and prove "identical up to floating-point ties" with a teacher-forced re-scoring check.
- **EAGLE 3.1 ablation: yes**, it costs one extra training run on the same data and loads with the same method.

## 1. Training frameworks

### 1.1 Comparison

| | **speculators** (vllm-project) | **SpecForge** (sgl-project) | **TorchSpec** (lightseekorg) | **EAGLE** (SafeAILab, original) |
|---|---|---|---|---|
| License | Apache-2.0 | MIT | MIT | Apache-2.0 |
| Activity (as of 2026-11-28) | last commit 2026-11-27 | last commit 2026-11-27 | last commit 2026-11-21 | last commit 2026-02-19 (README/community-model PRs) |
| Latest release | git tag and PyPI **v0.9.0** (PyPI upload 2026-10-16) | no git tags; PyPI **0.2.0** (upload 2026-08-10); README mentions "SpecForge v0.3.0" in Aug 2026 [unverified mismatch] | no git tags; `version.txt` 0.1.0; PyPI `torchspec` 0.0.1 from 2026-01-22 [unverified that it is the same project] | no tags; PyPI `eagle-llm` 1.2.1 (2024) |
| Llama target, 167K vocab | Yes. Vocab-agnostic; draft vocab built from `token_freq.pt` | Yes. `generate_vocab_mapping_file` works for any target vocab | Yes | Yes, but hard-coded Llama modeling file and Llama-3 config |
| Hidden-state engine | **vLLM** (`extract_hidden_states` spec method + KV connector; `scripts/launch_vllm.py`) | **SGLang only** (`target_backend: Literal["sglang"]`), pinned SGLang commit `c19e9c7` + capture plugin + Mooncake | vLLM (first-class), TRT-LLM, SGLang, HF transformers (best effort), via Mooncake + Ray | HF transformers in-process (target loaded inside the trainer) |
| Online / offline | Both. Online streams from a live vLLM server; offline writes `hs_*.safetensors` | Both (online "disaggregated", offline from captured `.ckpt` files), both need the SGLang capture server | Both (disaggregated streaming; "offline replay" from disk, recommended for 1 GPU) | Online only (target forward inside `dataprepare`) |
| Output format | speculators format (`speculators_model_type: eagle3`), which vLLM translates in `transformers_utils/configs/speculators/algos.py` | canonical SpecForge format; `specforge export --converter sglang` gives `LlamaForCausalLMEagle3` (SGLang format). No vLLM-specific exporter | HF format via `tools/convert_to_hf.py` (`LlamaForCausalLMEagle3`), optional vLLM fixups | EAGLE config (`LlamaForCausalLM` + `draft_vocab_size`) |
| Loads in vLLM with `method: eagle3` | **Yes, natively** (top-level `eagle_aux_hidden_state_layer_ids`, `draft_vocab_size`, `target_hidden_size`, `fc_norm`, `norm_output`, `d2t`/`t2d`) | Yes (vLLM registry maps `LlamaForCausalLMEagle3` to `Eagle3LlamaForCausalLM`), **with a layer-id trap**, see 1.3 | Yes (same arch name), same layer-id caveat | Yes (vLLM wraps it as `Eagle3LlamaForCausalLM`; the vLLM docs use `yuhuili/EAGLE3-LLaMA3.1-Instruct-8B`) |
| EAGLE 3.1 | Yes: `--fc-norm`, `--norm-output` | Yes: preset `qwen3-30B-A3B-eagle3.1.yaml` (`normalize_features: true`, `norm_output: true`) | Yes: `fc_norm`, `norm_output` (EAGLE 3.1 was co-developed with TorchSpec) | No |
| aarch64 / sm_121 (Spark) | Trainer is a pure-Python wheel (`py3-none-any`), torch `>=2.9,<=2.14.1`. Needs vLLM on the Spark, which has an aarch64 wheel and builds `12.0f/12.1a` kernels. Low risk | Highest risk: needs SGLang built **from source** at a pinned commit ("requires Rust 1.92, C++ and CUDA development tools") plus Mooncake (aarch64 cuda13 wheels exist). sm_121 SGLang kernels [unverified] | Medium-high: Ray + Mooncake + Rust 1.98 toolchain for source builds; designed for 2+ GPUs (inference and training on separate GPUs) | DeepSpeed ZeRO-2 + **fp16** training on a bf16 model; DeepSpeed on aarch64 [unverified]; fp16 overflow risk on Nanbeige activations [unverified] |

### 1.2 Recommendation: speculators

1. **One engine end to end.** Hidden states come from vLLM's own forward (`extract_hidden_states`), the same code path that later produces aux hidden states at inference. No cross-engine numerical mismatch between training features and serving features.
2. **Native vLLM checkpoint.** vLLM's `update_eagle3` reads exactly the fields speculators writes, including the EAGLE 3.1 fields. Nothing to convert.
3. **Least platform risk on the Spark.** The only native dependency is vLLM, which ships an aarch64 wheel (`vllm-0.34.0-cp38-abi3-manylinux_2_28_aarch64.whl`). SpecForge would need an SGLang source build on GB10.
4. **Upstream fit.** speculators lives in the vllm-project org; any fix we need (for example a Nanbeige tokenizer quirk) is a natural first vLLM-ecosystem PR.
5. **Tooling we need anyway:** W&B logger (`--logger wandb`), `--seed`, resumable offline generation with `--validate-outputs`, layer-id selection guide and `scripts/sample_layer_candidates.py`.

Keep SpecForge as an optional cross-check only if we later want an SGLang tree-decoding comparison (vLLM cannot do trees, see 5.2).

Caveats with speculators:
- Its **defaults are not the paper recipe**: `ttt_steps 3`, `ttt_step_loss_decay 1.0`, `optimizer muon`, `lr 1e-3`, `epochs 20`, and for eagle3 `norm_before_fc=True` and `norm_output=True` by default (`TrainConfig._resolve_derived_defaults`). Every flag below must be set explicitly.
- The draft `hidden_size` must equal the verifier's (docs: "mismatch is not yet supported"), so the draft is 7168 wide.
- It saves `embed_tokens.weight` in the checkpoint (only the verifier lm_head and norm are dropped), so the head ships with a 2.4 GB frozen copy of the target embedding. Whether we can strip it and let vLLM share the target's embedding is [unverified]; test with a load and greedy check before publishing a slimmer checkpoint.
- speculators pins `torch<=2.14.1`, vLLM 0.34.0 pins `torch==2.14.0`. Use two venvs, as the speculators tutorial itself recommends.

### 1.3 Layer-id semantics (a silent-failure trap)

Two conventions name the same tensors:

| Convention | Meaning of id `i` | Defaults for 52 layers | Used by |
|---|---|---|---|
| vLLM / HF `hidden_states[i]` | residual stream **after i decoder layers** (0 = embeddings) | `(2, 26, 49)` = `(2, L//2, L-3)` | vLLM `get_eagle3_default_aux_hidden_state_layers`, speculators `[2, n//2, n-3]`, original EAGLE (`idx==2 or L//2 or L-3`, captured before layer idx) |
| SGLang / SpecForge / TorchSpec | output of 0-based decoder layer `i` | `(1, 25, 48)` = `(1, L//2-1, L-4)` | SpecForge presets (e.g. Llama-3-70B `[1, 39, 76]`), TorchSpec `get_default_eagle3_aux_layer_ids` |

Both name the same physical layers by default. The trap: vLLM picks layers from the **top-level** `eagle_aux_hidden_state_layer_ids` key (or `eagle_config.layer_ids`) in `eagle3_utils.get_eagle3_aux_layers_from_config`. SpecForge's SGLang export writes them under `eagle_config.eagle_aux_hidden_state_layer_ids`, which vLLM uses only to count layers, so vLLM silently falls back to its defaults. With default layers that is harmless. With custom layers it taps the wrong ones: output stays correct (verification is lossless) but acceptance collapses. TorchSpec's exporter adds +1 only for `kimi_k2`. With speculators the ids are already in vLLM convention and top-level. **Rule for this repo: always write layer ids in vLLM convention, and assert in CI that the vLLM startup log line "Using Eagle3 auxiliary layers from config: ..." matches the training config.**

## 2. Official EAGLE-3 recipe defaults and what the frameworks use

| Setting | EAGLE-3 paper / original code | SpecForge examples | speculators default | **Our v0** |
|---|---|---|---|---|
| Tapped layers (52-layer target) | low/mid/high; code taps `idx in {2, L//2, L-3}` → `(2, 26, 49)` | `[1, L//2-1, L-4]` → same tensors | `[2, 26, 49]` (+52 final for teacher) | `[2, 26, 49]`, sweep later per speculators guide |
| Draft depth | 1 decoder layer | 1 | 1 | 1 |
| Draft vocab | 32,000 (`config.json` in `traineagle3`) | 32,000 | 32,000 in examples | 32,000; check coverage, ablate 64,000 if top-32K token mass is low |
| How draft vocab is chosen | top-N most frequent tokens | count tokens under `loss_mask==1`, keep top N, `d2t = used - arange(N)` (offset), `t2d` bool mask | from `token_freq.pt` written by `prepare-data --no-skip-token-freq` | frequency on **our regenerated assistant tokens** |
| TTT steps | 7 (`self.length = 7` in `cnets.py`) | `ttt_length: 7` | `--ttt-steps 3` | **7** (must be ≥ the largest K we serve) |
| Per-step loss weight | `0.8 ** i` | `depth_decay: 0.8` (geometric) | `--ttt-step-loss-decay 1.0` | **0.8** |
| Loss | soft labels vs target logits | `soft_ce` | `kl_div` | KL to target distribution (`kl_div`) |
| Optimizer / LR | AdamW β=(0.9, 0.95), lr 5e-5, clip 0.5 (paper); code: WarmupDecayLR 12K warmup steps, fp16, grad accum 2 | AdamW lr 1e-4, clip 0.5; SpecBundle: lr 1e-4 cosine, 2 epochs | Muon, lr 1e-3, linear schedule | **AdamW lr 1e-4, cosine, ~1.5% warmup, clip 0.5**; Muon as a later ablation |
| Batch | micro-batch 1 per GPU, grad accum 2 | `batch_size: 1` | packed to `--total-seq-len` | pack to 8192 tokens, accumulate to ~64K tokens/update [estimate, tune] |
| Max sequence length | 2048 (code) | 4096 | 8192 | **8192** (Nanbeige thinks by default; responses are long) |
| Epochs | 40 (code) | 10 (ShareGPT examples); 2 for SpecBundle on 1.4M convs | 20 (5 in tutorial) | 3 to 5, stop on held-out acceptance |
| Data | ShareGPT (~68K) + UltraChat-200K (~464K), responses regenerated by the target; + OpenThoughts-114k-math for R1-distill | SpecBundle: Open-PerfectBlend 1.4M convs regenerated at T=0.8 | regenerated data (tutorial: 5K UltraChat regen as a smoke test) | ~50M regenerated tokens, chat/code/math mix (ML Engineer owns sources) |

Data finding worth keeping: SpecForge reproduced EAGLE-3 for Llama-3.1-8B; ShareGPT+UltraChat gave acceptance length 2.82 on Math500, Perfect-Blend (1.4M, more math/code) gave 3.48. Domain mix matters as much as volume.

Nanbeige-specific data notes (model card):
- Thinking is on by default (`enable_thinking`), with `preserve_thinking` for multi-turn. Regenerate mostly in thinking mode (that is what users will decode) plus a non-thinking slice.
- Recommended sampling: T=0.6, top_p 0.95 for reasoning/chat; T=1.0 for agentic. Regenerate at T≈0.6 to 0.8.
- Bilingual en/zh model. If the prompt mix is English-only, the 32K draft vocab will be English-biased; include a small Chinese slice if Chinese use matters.
- The card loads the tokenizer with `use_fast=False, trust_remote_code=True`, while the repo also ships `tokenizer.json`. Verify that fast and slow tokenization agree on our data before `prepare-data` [unverified].

### Expected acceptance (for calibration, not a promise)

- EAGLE-3 paper, temperature 0, **tree** decoding (depth 8): LLaMA-3.3-70B τ 5.63 (MT-Bench), 6.52 (HumanEval), 6.15 (GSM8K); DeepSeek-R1-Distill-LLaMA-8B τ 5.58 / 6.38 / 6.93. Not comparable to vLLM chains: the paper's own vLLM runs used chain length 2.
- Chains in vLLM, ~30B dense: RedHat `Qwen3-32B-speculator.eagle3` (speculators, ShareGPT+UltraChat), T=0.6: τ at k=3 = 2.29 coding, 2.49 math, 2.15 summarization; at k=5: 2.47 / 2.80 / 2.27.
- SpecBundle Llama-3.3-70B in SGLang, 16 concurrent, H200, best of several configs: 2.3 to 2.7x throughput on MT-Bench, HumanEval, Math500; 1.6x on GSM8K.
- **Our target for head v0: τ ≥ 2.5 at K=3 under greedy decoding.**

Roofline check for "2x at batch 1" [estimate]: on the Spark a target step reads ~66.2 GB at 273 GB/s ≈ 243 ms; one draft step reads ~2.1 GB (1.04B trainable params in bf16) ≈ 7.6 ms. Speedup ≈ τ · 243 / (243 + K · 7.6), so 2x needs τ ≥ 2.19 at K=3 or τ ≥ 2.31 at K=5. On an H100 with an FP8 target the draft is relatively more expensive (and launch overhead matters), so expect to need τ ≈ 2.5 to 2.9 for 2x at batch 1.

## 3. EAGLE 3.1

What it is (vLLM blog, 2026-05-26): FC normalization after each target hidden state, before the FC layer; and feeding post-norm hidden states into the next draft step. It is config-driven and loads with `"method": "eagle3"` (vLLM PR #42764, in vLLM since v0.22.0 per the blog). Reported gain: "up to 2× longer acceptance length" on **long-context** workloads; the one throughput number is Kimi K2.6 on GB200 (2.03x at concurrency 1). No short-prompt numbers.

In the code:
- vLLM `llama_eagle3.py`: `fc_norm` = one RMSNorm per tapped layer, applied chunk-wise before `fc`; `norm_output` = return post-norm hidden as the next-step input. `norm_before_fc` (one RMSNorm over the concatenation, "gpt-oss style") is a different, older option. All present in v0.34.0.
- speculators: `--fc-norm`, `--norm-output / --no-norm-output`, `--norm-before-fc / --no-norm-before-fc` (mutually exclusive with `--fc-norm`).
- SpecForge: `normalize_features` (written as `fc_norm` on export) and `norm_output`. TorchSpec: `fc_norm`, `norm_output`.

**Is it worth an ablation? Yes.** Same data, same cache, one flag set, no serving change. Note that speculators' *default* EAGLE-3 is already a hybrid (`norm_before_fc` + `norm_output`), so run three arms on the same medium-size subset (e.g. ~64K samples, 1 epoch, following the speculators layer-selection guidance on run sizes):

| Arm | Flags |
|---|---|
| A. Paper EAGLE-3 | `--no-norm-before-fc --no-norm-output` |
| B. speculators default | `--norm-before-fc --norm-output` |
| C. EAGLE 3.1 | `--no-norm-before-fc --fc-norm --norm-output` |

Pick by mean acceptance length at K=3 and K=5 on held-out MT-Bench/HumanEval/GSM8K-style prompts, then train the winner on full data. Expect C ≥ A, with the gap growing with K and context length (the blog says attention drift grows with depth) [unverified for short prompts]. This ablation is also a good write-up figure.

## 4. Memory and time budget on the DGX Spark

Inputs: target BF16 safetensors 66.24 GB (sum of the 14 shards). KV cache 212,992 B/token (52 layers × 8 KV heads × 128 × K,V × 2 B). Draft: fc 154M + attention 184M + MLP 473M + lm_head (32K) 229M = **1.04B trainable params**; frozen embedding 1.20B; teacher needs the target lm_head (166,912 × 7168 = 1.20B) and final norm.

### (a) Online (target resident)

| Item | GB [estimate] |
|---|---|
| Target weights (vLLM) | 66 |
| Target KV cache for prefill-only extraction (e.g. 16 × 8K tokens in flight) | ~5 to 28, set by `--gpu-memory-utilization` |
| Trainer: fp32 master + grads + optimizer states for 1.04B params | ~13 to 17 |
| Frozen embedding + verifier lm_head (bf16) | ~5 |
| Activations at 8192 tokens, TTT 7 (draft logits are 8192 × 32K × 4 B ≈ 1 GB per step) | ~10 to 20 |
| CUDA contexts (two processes), OS, page cache | ~8 to 12 |
| **Total** | **~107 to 148 of 128 GB** |

It can be squeezed to fit (small KV pool, 4K sequences), but OOM on unified memory takes down the whole machine, the target and trainer time-share one GPU, and the target prefill is repeated every epoch.

### (b) Offline (extract once, train from disk)

Bytes per token, bf16, hidden 7168:
- 3 tapped layers: 3 × 7168 × 2 = **43,008 B** (42 KiB)
- 3 tapped + final layer (what speculators stores by default, `--include-last-layer`; needed for the teacher logits): 4 × 7168 × 2 = **57,344 B** (56 KiB)

Disk for 50M tokens: **2.15 TB** (1.96 TiB) with 3 layers, **2.87 TB** (2.61 TiB) with 4 layers, plus negligible token ids and masks. Trainer memory alone ~35 to 45 GB, so plenty of headroom. Check free NVMe first (`df -h`); Spark storage size per unit is [unverified].

### Time [estimate, assumes ~50 TFLOPS effective BF16 on GB10; measure on day 1]

| Stage | Cost model | 50M tokens |
|---|---|---|
| Hidden-state extraction (prefill) | 2 × 33B = 66 GFLOP/token → ~760 tok/s | ~18 h |
| Training, TTT 7 | ~42 GFLOP/token (6 × ~0.9B × 7 steps + teacher head) → ~1,200 tok/s | ~12 h per epoch |
| Training, TTT 3 | ~19 GFLOP/token → ~2,600 tok/s | ~5 h per epoch |
| Response regeneration (decode, bandwidth-bound) | at ~48 concurrent 4K-token sequences a step reads ~66 GB weights + ~40 GB KV → ~0.39 s for 48 tokens → ~120 tok/s | ~30M generated tokens ≈ **~70 h** |

Offline, 3 epochs at TTT 7: ~18 h + 3 × 12 h ≈ 54 h of Spark time (after regeneration). Online: 3 × (18 + 12) ≈ 90 h, with memory risk.

**Recommendation:** offline mode if ≥ ~3 TB is free; otherwise offline on a 25 to 30M token v0 (1.4 to 1.7 TB), or online as a last resort. Regeneration, not training, dominates. Options to cut it (decision for the Tech Lead and Veer): FP8 KV cache on the Spark, or regenerate on a rented H100 (an H100 has ~12x the bandwidth; FP8 weights would be needed for a useful KV pool, which slightly shifts the data distribution away from BF16). Any rental needs Veer's approval.

## 5. vLLM specifics

### 5.1 Version and loading

- **Pin vLLM v0.34.0** (2026-11-16; torch 2.14.0; aarch64 wheel; CUDA arch list includes `12.0f`/`12.1a`). Verified present in v0.34.0: `llama_eagle3.py` with `fc_norm`/`norm_output`, speculators eagle3 config translation with `fc_norm`, default aux layers `(2, L//2, L-3)`, `num_speculative_tokens_per_batch_size`, `VLLM_BATCH_INVARIANT`, and Model Runner V2 only (V1 was removed in PR #63373).
- The target `LlamaForCausalLM` implements `SupportsEagle3` and exposes aux hidden states; no model-code change is needed for Nanbeige.
- How vLLM reads the draft config: `draft_vocab_size` (defaults to vocab size if absent), `d2t` loaded as `draft_id_to_target_id` and used as an **offset** (`targets = arange(draft_vocab) + d2t`), `t2d` is ignored at load; `target_hidden_size` sets the FC input width (× number of aux layers); `eagle_aux_hidden_state_layer_ids` (top level) picks the target layers; `norm_before_residual` defaults to True for speculators-format configs; `embed_tokens` is loaded if present.

Serve command:

```bash
vllm serve Nanbeige/Nanbeige4.3-33B \
  --speculative-config '{"method": "eagle3", "model": "<our-head>", "num_speculative_tokens": 3}'
```

### 5.2 Draft-length and tree settings

- **Tree drafting is not available for EAGLE-3 in current vLLM.** `speculative_token_tree` existed through v0.20.0 and is gone from v0.21.0 onward (checked `vllm/config/speculative.py` at each tag). Open PR #64844 states that vLLM on main "verifies drafts as one chain per request" and "ships no tree kernel"; it proposes a plugin contract for tree verification. Treat trees as out of scope in vLLM (and a possible upstream contribution area).
- Knobs that remain:
  - `num_speculative_tokens` (K): sweep 1 to 7 (the reason TTT should be 7).
  - `num_speculative_tokens_per_batch_size`: list of `(range_start, range_end, K)`, e.g. `[[1,1,5],[2,4,4],[5,16,3]]`, to pick K per batch size (1, 4, 16).
  - `draft_sample_method`: `greedy` (default) or `probabilistic`.
  - `rejection_sample_method`: keep `standard`. **Never use `fly`** (deliberately lossy) or `synthetic` (benchmark-only) in any equality or published run.
  - `draft_tensor_parallel_size`: 1 on both machines.

### 5.3 Verifying greedy output equality

What vLLM promises: its docs test "Greedy Sampling Equality" in CI but also say outputs can vary with batch size and floating-point precision, and logprobs are not guaranteed stable.

Known sources of mismatch:
1. **Verify vs decode arithmetic (M=k+1 vs M=1).** Open RFC #54506 (2026-08-31): split-K GEMMs, M-dependent reduction configs, torch.compile fusion per shape, and spec-vs-non-spec execution paths make the verify pass differ by ULPs from plain decode; a near-tie top-2 margin then flips a token and the sequences diverge. It reports this is not covered by `VLLM_BATCH_INVARIANT`.
2. **Batch composition.** Covered by `VLLM_BATCH_INVARIANT=1` (beta; NVIDIA compute capability ≥ 8.0, so the Spark and H100 qualify; Llama 3.x is on the tested list). It disables some optimizations and costs throughput, so use it for equality runs, not speed runs.
3. **Spec-decode sampling invariance.** Open PR #52522 (batch-invariant support for speculative decoding, sampling-layer scope).

Protocol for the Eval Engineer:
1. Same vLLM build, dtype, `max_model_len`, attention backend and compile settings for baseline and spec runs; temperature 0; fixed prompts; record build SHA and env.
2. Run both with `VLLM_BATCH_INVARIANT=1` at batch 1, 4 and 16. Report exact sequence match rate and first-divergence index per prompt.
3. For every divergence, re-score the spec output with the baseline engine (`prompt_logprobs`, teacher-forced) and check that each emitted token is the baseline argmax or within a small top-2 logit margin (a floating-point tie). Report "identical except at near-ties" with the margin threshold.
4. Optional: an fp32 HF transformers reference on a small subset to show which side of each tie is "right".
5. Also run baseline vs baseline at batch 1 vs 16 to show the noise floor without speculation.

Publish the tie analysis with the numbers; claiming "byte-identical always" would be false on current vLLM.

## 6. Recipe v0 (speculators commands, to be finalized by the ML Engineer)

```bash
# vLLM venv (v0.34.0): hidden-state server, layers [2, 26, 49] + final 52
python scripts/launch_vllm.py Nanbeige/Nanbeige4.3-33B --target-layer-ids 2 26 49 -- --port 8000

# speculators venv
speculators prepare-data --model Nanbeige/Nanbeige4.3-33B --data <regenerated.jsonl> \
  --output ./data --seq-length 8192 --no-skip-token-freq
speculators generate-offline-data --preprocessed-data ./data \
  --endpoint http://localhost:8000/v1 --output ./data/hidden_states --concurrency 32 --validate-outputs

torchrun --standalone --nproc_per_node 1 -m speculators.train \
  --verifier-name-or-path Nanbeige/Nanbeige4.3-33B \
  --data-path ./data --hidden-states-path ./data/hidden_states --on-missing raise \
  --target-layer-ids 2 26 49 --draft-vocab-size 32000 --num-layers 1 \
  --ttt-steps 7 --ttt-step-loss-decay 0.8 --loss-fn kl_div \
  --optimizer adamw --lr 1e-4 --scheduler-type cosine --scheduler-warmup-ratio 0.015 \
  --total-seq-len 8192 --epochs 3 --seed 0 --logger wandb \
  --no-norm-before-fc --no-norm-output    # arm A; see section 3 for B and C
```

Flags I could not confirm in the CLI docs: a gradient-clipping flag (paper and SpecForge use 0.5) [unverified], and whether `--target-layer-ids` must include 52 explicitly when `launch_vllm.py` appends it (`--include-last-layer` default True) [unverified]. Log the resolved `run.yaml` with every run.

Pin: model revision SHA, tokenizer SHA, vLLM 0.34.0, speculators 0.9.0, torch, CUDA driver, prompt-set hashes, d2t file hash.

## 7. Open items

- Day-1 smoke test on the Spark: vLLM 0.34.0 loads Nanbeige BF16; `extract_hidden_states` works; measure prefill tok/s, decode tok/s at batch 1/16/48, and free disk. Replace every [estimate] above.
- Fast vs slow tokenizer agreement for Nanbeige.
- Whether vLLM shares the target embedding if `embed_tokens` is stripped from our checkpoint (memory saving on the Spark).
- Draft vocab coverage at 32K on our mix; ablate 64K if low.
- Layer sweep (speculators guide: short runs on ~4K samples, medium on ~64K) once v0 works.
- Whether a BF16-trained head keeps its acceptance on the FP8 target used for H100 batch 16.

## Sources (read 2026-11-28)

Code (commit / tag):
- vLLM `main` and `v0.34.0`: `vllm/model_executor/models/llama_eagle3.py`, `vllm/model_executor/models/interfaces.py` (`get_eagle3_default_aux_hidden_state_layers`, `_maybe_add_hidden_state`), `vllm/model_executor/models/llama.py`, `vllm/v1/worker/gpu/spec_decode/eagle/eagle3_utils.py`, `vllm/transformers_utils/configs/speculators/algos.py`, `vllm/transformers_utils/configs/eagle.py`, `vllm/model_executor/models/registry.py`, `vllm/config/speculative.py` (also at v0.11.0, v0.20.0 to v0.34.0 for tree removal), `CMakeLists.txt`, `requirements/cuda.txt`.
- vLLM docs: `docs/features/speculative_decoding/{README,eagle,extract_hidden_states}.md`, `docs/features/batch_invariance.md`.
- vLLM PRs/issues: #64844 (tree verify plugin contract, open), #54506 (RFC verify-vs-decode invariance, open), #52522 (batch-invariant spec decode, open), #63373 (remove Model Runner V1, merged 2026-11-07), #67236 (NVFP4 draft lm_head default on SM121, MTP only), #42764 (EAGLE 3.1, cited by the blog).
- speculators @ `db305f1` (2026-11-27): `src/speculators/train/config/schema.py`, `src/speculators/models/eagle3/{config,core}.py`, `scripts/launch_vllm.py`, `docs/user_guide/tutorials/train.md`, `docs/user_guide/hyperparameter_selection/hidden_state_layer_id_selection.md`, `docs/cli/train.md`, `examples/train/eagle3_qwen3_8b_ultrachat_online_5k.sh`.
- SpecForge @ `5426ef6` (2026-11-27): `README.md`, `pyproject.toml`, `docs/sections/get_started/installation.md`, `docs/sections/basic_usage/offline_capture.md`, `docs/draft_export.md`, `docs/sections/concepts/EAGLE3.md`, `specforge/checkpoint/formats/sglang/converters.py`, `specforge/data/preprocessing.py`, `specforge/algorithms/objectives/protocols/eagle3.py`, `specforge/config/schema.py`, presets `llama3-70B-ealge3.yaml`, `qwen3-32b-eagle3.yaml`, `qwen3-30B-A3B-eagle3.1.yaml`, recipes under `examples/configs/`.
- TorchSpec @ `f4ec25d` (2026-11-21): `README.md`, `pyproject.toml`, `configs/vllm_qwen3_8b.yaml`, `configs/draft_models/qwen3_8b_eagle3.json`, `torchspec/utils/misc.py`, `tools/convert_to_hf.py`, `torchspec/models/draft/llama3_eagle.py`.
- SafeAILab/EAGLE @ `cb7e084` (2026-02-19): `eagle/traineagle3/{main.py,cnets.py,modeling_llama_kv.py,ds_config.json,config.json}`.
- PyPI JSON for vllm, sglang, speculators, specforge, torchspec, mooncake-transfer-engine(-cuda13), torch (versions, upload dates, aarch64 wheels).

Papers and posts:
- [EAGLE-3 (arXiv 2503.01840v3)](https://arxiv.org/html/2503.01840v3): data, optimizer, results tables, tree settings.
- SpecForge (arXiv 2603.18567), read via the Hugging Face papers mirror: data finding (2.82 vs 3.48), SpecBundle recipe and Tables 2 and 3.
- [EAGLE 3.1 vLLM blog (2026-05-26)](https://vllm.ai/blog/2026-05-26-eagle-3-1).

Hugging Face:
- `Nanbeige/Nanbeige4.3-33B` `config.json`, `generation_config.json`, `README.md` (thinking mode, sampling settings, tokenizer loading).
- `RedHatAI/Qwen3-32B-speculator.eagle3` `config.json` and model card (acceptance lengths).
