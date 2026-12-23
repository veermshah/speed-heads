---
license: apache-2.0
base_model: Nanbeige/Nanbeige4.3-33B
base_model_relation: drafter
library_name: speculators
pipeline_tag: text-generation
tags:
- eagle3
- speculative-decoding
- speculators
- vllm
- draft-model
datasets:
- allenai/WildChat-4.8M
- lmarena-ai/arena-human-preference-140k
- OpenAssistant/oasst2
- nvidia/OpenCodeInstruct
- nvidia/Nemotron-SFT-OpenCode-v1
- nvidia/Nemotron-SFT-Agentic-v2
- nvidia/OpenCodeReasoning
- AI-MO/NuminaMath-CoT
- nvidia/Nemotron-SFT-Math-v4
---

# Nanbeige4.3-33B-EAGLE3

An EAGLE-3 draft head for [Nanbeige/Nanbeige4.3-33B](https://huggingface.co/Nanbeige/Nanbeige4.3-33B)
(revision `df919e1e2cf077a22204c78b6c826bf3db18bc08`), trained with
[vLLM speculators](https://github.com/vllm-project/speculators) 0.9.0 and served with vLLM 0.34.0.

**Status:** v0. Benchmarked on one DGX Spark: 1.54x to 2.21x faster than plain decoding, with
token-identical output in vLLM's batch-invariant mode. Code, logs and write-up:
[github.com/veermshah/speed-heads](https://github.com/veermshah/speed-heads).

## What it is

**In plain terms.** A 33B model writes one token per forward pass, and each pass has to read all
~66 GB of its weights. This head is a small extra network (one transformer layer) that reads the big
model's internal state and guesses the next few tokens cheaply. The big model then checks all the
guesses in a single pass and keeps the ones that match what it would have written itself. When the
guesses are good, you get several tokens for the cost of about one pass. With greedy decoding the
accepted text is meant to be the same as the base model's own output; see "Correctness" for how
that is checked and where it can differ.

**Technically.** EAGLE-3 ([arXiv 2503.01840](https://arxiv.org/abs/2503.01840)): one Llama decoder
layer (hidden size 7168, 56 heads, 8 KV heads, MLP 22016) that takes the target's hidden states from
layers `[2, 26, 49]` (vLLM numbering: residual stream after *i* decoder layers), fused by an FC
layer, and predicts over a 32,000-token draft vocabulary that maps back to the target's 166,912-token
vocabulary through a `d2t` offset table stored in `model.safetensors`. It was trained with
training-time test (7 unrolled draft steps). Chain drafting only: vLLM 0.34.0 has no EAGLE tree
drafting.

| | |
|---|---|
| Architecture | `Eagle3DraftModel` (speculators format, `speculators_model_type: eagle3`), loaded by vLLM as `Eagle3LlamaForCausalLM` |
| Trainable parameters | ~1.04B (plus a frozen 1.2B copy of the target's input embedding) |
| File size | `model.safetensors` 4,474,231,400 bytes, BF16 |
| Draft vocab | 32,000 ids; covers 97.93% of trainable-token occurrences in the training data |
| Norm variant | Paper EAGLE-3 (arm A): `norm_before_fc: false`, `norm_output: false`, `fc_norm` off |
| Draft attention | sliding window, 2,048 tokens (speculators 0.9.0 default) |
| Files | `config.json`, `config.py`, `model.safetensors`, `release_manifest.json` (sha256 of each file) |

## Quick start (vLLM 0.34.0)

```bash
vllm serve Nanbeige/Nanbeige4.3-33B \
  --revision df919e1e2cf077a22204c78b6c826bf3db18bc08 \
  --speculative-config '{"method": "eagle3", "model": "veermshah/Nanbeige4.3-33B-EAGLE3", "num_speculative_tokens": 3}'
```

Notes:

- **`num_speculative_tokens` is required.** speculators configs have no `n_predict`, so vLLM 0.34.0
  raises "A speculative model was provided, but `num_speculative_tokens` was not provided" if it is
  missing. The `speculative_tokens: 7` inside `config.json` is not used in this invocation. The head
  was trained for up to 7 steps, so any value from 1 to 7 is valid. Best k from the sweep:
  k=3 as a single value; per batch size, k=4 at batch 1, k=3 at batch 4 and k=4 at batch 16.
- **Hub repo id as `model`.** vLLM 0.34.0 builds the draft `ModelConfig` from the `model` string the
  same way as for a target, so a Hub repo id works. Our own runs used a local path to the same
  files. Leave `HF_HUB_OFFLINE` unset or `0` for the first download. Add `"revision": "<commit>"` to the speculative config to pin the
  head.
- **Per-batch-size k (optional):** `"num_speculative_tokens_per_batch_size": [[1,1,4],[2,4,3],[5,16,4]]`,
  with `num_speculative_tokens` set to the largest k (4). It must start at batch 1.
- **Check the log.** On startup vLLM should print
  `Using Eagle3 auxiliary layers from config: (2, 26, 49)`. If acceptance length comes out near 1.0,
  the tap layers or the vocab map are wrong.
- **Prompts.** Nanbeige's BOS is `<|im_start|>`, which the chat template already writes. With
  `/v1/chat/completions` this is handled. With `/v1/completions` on a pre-rendered template, send
  `"add_special_tokens": false` or the prompt gets a second BOS.

## Results

### Sanity run (2026-12-22, DGX Spark)

BF16 target, vLLM 0.34.0, k=3, thinking mode on, greedy (temperature 0), 4 GSM8K test prompts,
**128 output tokens per prompt**, 1 repeat. This run checks that the head loads and works. It is too
small to be a benchmark.

| Concurrency | Baseline tok/s | With head tok/s | Speedup |
|---|---:|---:|---:|
| 1 | 3.73 | 7.43 | 1.99x |
| 4 | 14.27 | 23.48 | 1.65x |

- Mean acceptance length 2.28 (tokens emitted per target step, including the target's own token).
- Per-position acceptance: 0.66, 0.39, 0.23.
- Token-level equality in batch-invariant mode (`VLLM_BATCH_INVARIANT=1`, batch 4): 4 of 4 outputs
  token-identical to the baseline, 0 mismatches.
- Served-path text check in the default (not batch-invariant) mode, from the same speed runs: 3 of 4
  outputs identical at concurrency 1, 2 of 4 at concurrency 4. Floating-point differences between
  the verify pass and plain decode can flip near-tied tokens in this mode (see "Correctness"). The
  full M4 run reports the top-2 logit gap at every mismatch.
 The baseline itself shows the same effect: its own batch-1 and batch-4 outputs differ on 3 of 4
  prompts, at exactly the positions where the head's runs differ ("We need compute" / "Need
  compute", "price" / "Price", "on unicycle" / "on a unicycle"), while the head's outputs are
  identical at both batch sizes and each matches one of the baseline's two variants.

### Validation accuracy during training

From speculators' validation pass on a 10% held-out split after the last epoch. `full_acc_k` is
the share of positions where draft steps 0..k were all correct.

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| full_acc_k | 0.594 | 0.359 | 0.224 | 0.143 | 0.093 | 0.061 | 0.041 |

### Full benchmark (DGX Spark, M4)

vLLM 0.34.0, BF16, greedy, thinking on, up to 1,024 output tokens, 1 repeat per cell. "Schedule" is k=4 at batch 1, k=3 at batches 2 to 4 and k=4 at batches 5 to 16.

| Dataset | Batch | Prompts | Baseline tok/s | k=3 tok/s | Speedup | Schedule tok/s | Speedup | Accept len (schedule) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GSM8K | 1 | 16 | 3.6 | 7.8 | 2.14x | 8.0 | 2.21x | 2.59 |
| GSM8K | 4 | 32 | 12.9 | 24.0 | 1.86x | 24.1 | 1.87x | 2.37 |
| GSM8K | 16 | 80 | 39.5 | 74.6 | 1.89x | 75.6 | 1.91x | 2.48 |
| HumanEval | 1 | 16 | 3.7 | 7.3 | 1.98x | 7.4 | 2.03x | 2.37 |
| HumanEval | 4 | 32 | 13.6 | 27.5 | 2.03x | 27.7 | 2.04x | 2.30 |
| HumanEval | 16 | 80 | 47.1 | 87.9 | 1.87x | 91.0 | 1.93x | 2.42 |
| MT-Bench | 1 | 16 | 3.6 | 5.8 | 1.60x | 5.8 | 1.61x | 1.86 |
| MT-Bench | 4 | 32 | 13.1 | 21.1 | 1.61x | 21.1 | 1.61x | 1.81 |
| MT-Bench | 16 | 80 | 45.3 | 69.5 | 1.54x | 69.6 | 1.54x | 1.89 |

#### Compared with DFlash2

This head was faster in all nine cells, by 3% (GSM8K, batch 4) to 22% (HumanEval, batch 4). Speedups are over the same baseline, with the same prompts and vLLM build:

| Dataset | Batch | This head | DFlash2 | Accept len (head) | Accept len (DFlash2) |
|---|---:|---:|---:|---:|---:|
| GSM8K | 1 | 2.21x | 1.93x | 2.59 | 2.17 |
| GSM8K | 4 | 1.87x | 1.81x | 2.37 | 2.08 |
| GSM8K | 16 | 1.91x | 1.63x | 2.48 | 2.07 |
| HumanEval | 1 | 2.03x | 1.82x | 2.37 | 2.04 |
| HumanEval | 4 | 2.04x | 1.68x | 2.30 | 2.02 |
| HumanEval | 16 | 1.93x | 1.69x | 2.42 | 2.07 |
| MT-Bench | 1 | 1.61x | 1.43x | 1.86 | 1.59 |
| MT-Bench | 4 | 1.61x | 1.36x | 1.81 | 1.60 |
| MT-Bench | 16 | 1.54x | 1.37x | 1.89 | 1.64 |

Read this with care:

- One run per cell, so the 3% gap on GSM8K at batch 4 may be noise.
- Our draft lengths were tuned on the Spark (k=4, 3 and 4). [DFlash2](https://huggingface.co/ProCreations/Nanbeige4.3-33B-DFlash2) ran only at k=7, the length it was trained for; shorter lengths were not tried.
- DFlash2's card documents SGLang and exllamav3, not vLLM. It reports 1.76x overall at batch 1 in SGLang on an RTX PRO 6000, on different prompts. This compares the two in vLLM on a DGX Spark only.

### Greedy output equality (M4)

Token-level, batch-invariant mode, compared with the baseline at batch 16. Every output was token-identical, with 0 mismatches:

| Head at batch | MT-Bench | HumanEval | GSM8K |
|---:|---:|---:|---:|
| 16 | 80/80 | 164/164 | 200/200 |
| 4 | 16/16 | 16/16 | 16/16 |
| 1 | 8/8 | 8/8 | 8/8 |

The baseline at batch 1 also matched itself at batch 16 on 24 of 24 prompts in this mode.

The speed runs use vLLM's default mode, which is not batch-invariant. There, 6% to 44% of the head's texts were identical to the baseline's. The baseline is no more consistent with itself: across batch sizes, its own texts were identical on 0 to 6 of 16 prompts (batch 1 vs 4 or 16) and 2 to 11 of 32 (batch 4 vs 16). Do not expect byte-identical text in default mode, with or without the head.

## How it was trained

### Data

10,000 prompts, a seeded sample of a 50,000-prompt mix (40% chat, 35% code, 25% math and
reasoning) drawn from the public datasets below. Only the prompts (user turns, system prompts and
tool definitions) were kept. Every assistant turn was regenerated by Nanbeige4.3-33B itself (BF16,
vLLM 0.34.0, pinned revision, `max_tokens` 6144), so the head learns the target's own output
distribution. Thinking mode was on for code and math prompts and 50/50 on/off for chat.

- Regenerated: 10,000 rows, 10,788 turns, 27,827,362 output tokens.
- Used for training: 7,858 packed rows of up to 8,192 tokens, **24,999,722 tokens** (chat 8.39M,
  code 8.93M, math/reasoning 7.69M), of which 19,777,104 are trainable (assistant) tokens.
- Benchmark prompts (MT-Bench, HumanEval, GSM8K test) were removed before generation by exact,
  substring and 13-gram matching, plus a rule dropping any prompt that defines a HumanEval entry-point
  function. GSM8K train was also left out. 30 prompts were removed from the 50,000-prompt mix.

| Source | Repo | License | Domain |
|---|---|---|---|
| WildChat (en first turn, en multi-turn, zh) | `allenai/WildChat-4.8M` | ODC-BY | chat |
| LMArena prompts (chat, code, reasoning) | `lmarena-ai/arena-human-preference-140k` | CC-BY-4.0 (user prompts) | chat, code, reasoning |
| OASST2 root prompts | `OpenAssistant/oasst2` | Apache-2.0 | chat |
| OpenCodeInstruct | `nvidia/OpenCodeInstruct` | CC-BY-4.0 | code |
| Nemotron OpenCode agent prompts (general, bash) | `nvidia/Nemotron-SFT-OpenCode-v1` | CC-BY-4.0 | agentic code |
| Nemotron tool calling | `nvidia/Nemotron-SFT-Agentic-v2` | CC-BY-4.0 / Apache-2.0 / MIT | tool use |
| OpenCodeReasoning (rows licensed CC-BY-4.0, MIT or Apache-2.0) | `nvidia/OpenCodeReasoning` | CC-BY-4.0 | competitive code |
| NuminaMath-CoT (human-written subsets only) | `AI-MO/NuminaMath-CoT` | Apache-2.0 | math |
| Nemotron Math v4 (AoPS rows only) | `nvidia/Nemotron-SFT-Math-v4` | CC-BY-4.0 | math |

The original responses in these datasets were never used. Sources whose prompts were written by
OpenAI or Llama models, and share-alike sources, were left out. Full details and the decontamination
procedure: `docs/data/prompt-mix.md` and `docs/licenses.md` in the project repo.

### Recipe

Hidden states were extracted offline once (vLLM 0.34.0, layers 2, 26, 49 plus the final layer for
the teacher; 1.434 TB on disk), then the head was trained from disk.

| Setting | Value |
|---|---|
| Framework | speculators 0.9.0, torch 2.14.1 |
| Draft layers | 1 |
| Target layers tapped | `[2, 26, 49]` (+ final layer 52 for teacher logits) |
| Draft vocab | 32,000 most frequent trainable tokens |
| Training-time test steps | 7, per-step loss decay 0.8 |
| Loss | KL divergence to the target's distribution |
| Optimizer | AdamW, lr 1e-4, cosine schedule, warmup ratio 0.015 |
| Sequence packing | 8,192 tokens |
| Epochs | 3 (3,553 steps each; the release is the end-of-epoch-3 checkpoint, global step 10,720) |
| Seed | 0 |
| Validation | 10% held-out split |

### Hardware and time

One NVIDIA DGX Spark (GB10, 128 GB unified memory, 273 GB/s). Training took 20 h 56 min for 3
epochs (peak 65.2 GB). Hidden-state extraction took about 7 h of client time. Response
regeneration ran on a rented H200.

## Correctness

Speculative decoding with greedy acceptance is lossless in exact arithmetic. Real kernels are not
exact: vLLM's verify pass scores k+1 tokens at once with different matrix shapes than single-token
decode, and batching changes reduction order, so a token whose top-2 logits are nearly tied can
flip (vLLM RFC #54506). The method:

1. Dump token ids from the baseline and from the head with temperature 0, the same seed, max tokens
   and precision, with `VLLM_BATCH_INVARIANT=1`.
2. Report the strict exact-match rate. List every mismatch with its position and the baseline's
   top-1 vs top-2 logprob gap; gaps under 0.25 are labeled near-ties.
3. Run baseline vs baseline (batch 1 vs batch 16) for the noise floor.
4. A mismatch that is not a near-tie blocks the release.

Prompts are rendered once with the chat template and checked against the server's `/tokenize`
output, so no prompt gets a second BOS.

## Limitations

- **Benchmark size.** Spark-sized: batch 1 and 4 use seeded subsets (16 and 32 prompts per
  dataset), batch 16 uses 80 per dataset; 1 repeat, not 3; one short warm-up per server (8 requests
  x 128 tokens) instead of 8 full-length warm-ups per run. The sanity numbers above are 4 prompts x
  128 tokens.
- **Hardware.** Measured on one DGX Spark only. No H100 numbers yet. Speedups depend heavily on
  memory bandwidth and will be lower on faster GPUs and at larger batch sizes.
- **Precision.** Trained on and tested against the BF16 target. Not tested with the official FP8
  checkpoint or other quantizations.
- **Thinking mode.** Benchmarks run with thinking on and a 1,024-token cap, so they mostly measure
  reasoning text. Acceptance in thinking-off mode is not measured yet.
- **Context length.** The draft layer uses a 2,048-token sliding window (same in training and
  serving). Training rows were at most 8,192 tokens. Acceptance on long contexts (agent sessions,
  long documents) is untested and likely lower.
- **Data.** 25M training tokens from 10,000 prompts. Validation accuracy flattened between epochs 2
  and 3, so more data is the likely next gain. Math training data (NuminaMath, AoPS) is close in
  style to GSM8K, which may favor GSM8K acceptance.
- **Equality.** Exact equality is not guaranteed on current vLLM outside batch-invariant mode; see
  "Correctness".
- **Embedding copy.** The checkpoint carries a frozen 2.4 GB copy of the target's embedding, which
  vLLM loads. Whether it can be dropped has not been tested.

## License and attribution

Apache-2.0, the same as the base model. The base model is
[Nanbeige/Nanbeige4.3-33B](https://huggingface.co/Nanbeige/Nanbeige4.3-33B) (Apache-2.0). Training
prompts come from the datasets listed above. The CC-BY-4.0 and ODC-BY sources require attribution,
given in the table. All training responses were generated by Nanbeige4.3-33B.

## Citation

```bibtex
@article{li2025eagle3,
  title   = {{EAGLE-3}: Scaling up Inference Acceleration of Large Language Models via Training-Time Test},
  author  = {Li, Yuhui and Wei, Fangyun and Zhang, Chao and Zhang, Hongyang},
  journal = {arXiv preprint arXiv:2503.01840},
  year    = {2025}
}

@software{speculators,
  title  = {speculators: a library for building and training speculative decoding models for vLLM},
  author = {{vLLM project}},
  url    = {https://github.com/vllm-project/speculators},
  note   = {version 0.9.0}
}
```
