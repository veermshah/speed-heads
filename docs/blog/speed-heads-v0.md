# An EAGLE-3 draft head for Nanbeige4.3-33B on a DGX Spark

*2026-12-23*

## The problem: one token per trip through memory

Nanbeige4.3-33B is a dense 33B model (Llama architecture, 52 layers, Apache-2.0, released
2026-10-25). In BF16 its weights are about 66 GB. A DGX Spark has 128 GB of unified memory and
273 GB/s of memory bandwidth. At batch size 1, generating each token means reading every weight
once, so the ceiling is roughly 273 / 66 ≈ 4.1 tokens per second. We measured 3.73 tok/s with
vLLM 0.34.0. The GPU's arithmetic units are mostly idle; the memory bus is the bottleneck.

That makes the Spark a good place for speculative decoding: if a cheap model can propose several
tokens and the big model can check them in one pass, each 66 GB read buys more than one token.

## What EAGLE-3 does

EAGLE-3 (Li et al., arXiv 2503.01840) adds a small draft network next to the target model. Ours
is a single transformer layer. Instead of reading raw text, it reads the target's own hidden
states from three depths (after layers 2, 26 and 49), so it starts from what the big model
already "knows" about the context. It proposes k tokens one after another, using a small 32,000
token vocabulary to keep its output layer cheap.

The target then scores all k proposals in one forward pass. Under greedy decoding it keeps the
longest prefix that matches its own top choice, plus one token of its own. If the first guess is
wrong, you still get one token, so the worst case is the normal speed minus the draft's small
cost. In exact arithmetic the output is the target's output; the draft only changes how fast
you get it. Real GPU kernels are not exact: the verify pass computes k+1 positions at once with
different matrix shapes than one-token decode, so a token whose top two candidates are nearly tied
can flip. That is why we check equality token by token instead of assuming it.

"Training-time test" is the part that makes EAGLE-3 work: during training, the draft is unrolled
for several steps on its own predictions (we use 7), so it learns to keep going after its own
mistakes rather than only after perfect inputs.

## What we built

- **Data.** 50,000 prompts from permissively licensed public sets (WildChat, LMArena,
  OpenAssistant, NVIDIA's OpenCode and Nemotron sets, NuminaMath), decontaminated against
  MT-Bench, HumanEval and GSM8K test. We kept only the prompts and had Nanbeige4.3-33B write every
  response itself, so the draft learns the target's own style, including its long `<think>`
  traces. v0 used a seeded 10,000-prompt sample: 27.8M generated tokens, trimmed to a 25M-token
  training budget (7,858 packed rows of up to 8,192 tokens).
- **Training.** vLLM speculators 0.9.0 in offline mode: extract the target's hidden states once
  with the same vLLM build we serve with, then train from disk. Paper recipe, with every flag set
  explicitly because speculators' defaults differ: 7 TTT steps with 0.8 loss decay, KL loss,
  AdamW at 1e-4 with cosine decay, 3 epochs. 20 h 56 min on the Spark.
- **Evaluation.** A token-level greedy equality check (batch-invariant mode, with the top-1 vs
  top-2 logit gap logged for every mismatch) and a benchmark harness that builds every table from
  run logs.

## Engineering lessons

**Unified memory has no OOM safety net.** On the Spark, CPU and GPU share the same 128 GB. When
memory runs out, the whole machine stalls, not just the process. The first training smoke test
used speculators' default 12 data-loader workers with prefetch 4. Within about 1.5 minutes,
shared memory reached 33 GB and available memory fell to 11 GB. The fix was 2 workers and
prefetch 2, which held available memory near 30 GB for the full 21-hour run.

**Memory guards, everywhere.** Every long job ran under a small watchdog that stops our own
processes when available memory drops below a threshold. It did its job once: the first
hidden-state extraction, with vLLM at 70% memory utilization, was stopped cleanly at 14.7 GiB
available after 4 h 55 min. The run resumed at 65% and finished. Because the extraction client
skips files that already exist, the stop cost time but no data.

**1.43 TB of hidden states.** Offline training stores four 7,168-wide BF16 vectors per token:
57,352 bytes per token, 1.434 TB for 25M tokens, extracted in 7 h 08 min at about 972 tok/s.
That disk budget, not GPU time, is what capped v0 at 25M tokens. The alternative, re-running the
33B target inside every training epoch, would have needed the target and trainer resident
together in unified memory, with an estimated 107 to 148 GB peak.

**The double-BOS bug.** Nanbeige's beginning-of-sequence token is `<|im_start|>`, which its chat
template also writes as the first token. vLLM's `/v1/completions` adds a BOS by default, so every
benchmark prompt started with two. Stripping the template's copy from the text didn't work: the
tokenizer then reads `system` as `▁system` (id 808 instead of 8481). The fix was to keep the
template text, send `add_special_tokens: false`, and have the harness call the server's
`/tokenize` on sample prompts after each start and refuse to run if the ids differ from the
template's.

**Aggregate versus batch-1 throughput.** Early planning used 57 tok/s for the Spark, measured
during data generation. That was aggregate throughput with up to 128 sequences in flight. At
batch 1 the number is 3.73. With the right number, the original benchmark matrix (444 prompts,
3 repeats, batch 1/4/16, baseline plus 5 draft lengths) came to about 620 hours. We resized it
to seeded subsets at batch 1 and 4 so it runs in days.

**Check the tokenizer before trusting it.** The model card loads the slow tokenizer, while the
repo also ships a fast one. Before training on 25M tokens we compared them on 218 texts
(524,861 tokens): 0 mismatches, and decoding vLLM's stored token ids reproduced the stored text
218 of 218 times.

## Results

**Training.** Validation accuracy after the third epoch, as the share of positions where draft
steps 0..k are all correct: 0.594, 0.359, 0.224, 0.143 for k = 0 to 3. Gains between the second
and third epoch were small (step-0 accuracy 0.582 to 0.594).

![Share of positions where 1 to 7 draft tokens in a row are all correct, after each training epoch](img/training.png)

**Sanity run.** 4 GSM8K prompts, 128 output tokens, k=3, thinking on, 1 repeat:

| Batch size | Baseline tok/s | With head tok/s | Speedup |
|---|---:|---:|---:|
| 1 | 3.73 | 7.43 | 1.99x |
| 4 | 14.27 | 23.48 | 1.65x |

Acceptance length was 2.28 tokens per target pass, slightly above the 2.18 projected from
validation accuracy. Per-position acceptance was 0.66, 0.39 and 0.23. In batch-invariant mode all
4 outputs were token-identical to the baseline. In the default serving mode, which is not
batch-invariant, the texts differed on 1 of 4 prompts at batch 1 and 2 of 4 at batch 4. The baseline disagrees with itself
between batch 1 and batch 4 on 3 of the 4 prompts, at exactly the same spots ("price" vs "Price",
"on unicycle" vs "on a unicycle"), and the head's outputs are identical at both batch sizes.

![Acceptance rate at draft positions 1 to 4 for math, code and chat, at batch 1 with k=4](img/acceptance.png)

**Full benchmark.** MT-Bench (first turns), HumanEval and GSM8K, thinking on, 1,024-token cap. To fit in days on the Spark, batch 1 and 4 use seeded subsets (16 and 32 prompts per dataset), each cell runs once instead of three times, and each server gets one short warm-up. Best draft length from the sweep: k=3 as a single value, or k=4, 3 and 4 at batch 1, 4 and 16.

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

The 2x goal for batch 1 to 4 is met on HumanEval at both sizes and on GSM8K at batch 1. It is missed on GSM8K at batch 4 (1.87x) and on MT-Bench (1.61x).

![Speedup over plain decoding for this head and DFlash2, by dataset and batch size](img/speedup.png)

**Equality.** Token-level, batch-invariant mode, compared with the baseline at batch 16. Every output was token-identical, with 0 mismatches:

| Head at batch | MT-Bench | HumanEval | GSM8K |
|---:|---:|---:|---:|
| 16 | 80/80 | 164/164 | 200/200 |
| 4 | 16/16 | 16/16 | 16/16 |
| 1 | 8/8 | 8/8 | 8/8 |

The baseline at batch 1 also matched itself at batch 16 on 24 of 24 prompts in this mode.

The speed runs use vLLM's default mode, which is not batch-invariant. There, 6% to 44% of the head's texts were identical to the baseline's. The baseline is no more consistent with itself: across batch sizes, its own texts were identical on 0 to 6 of 16 prompts (batch 1 vs 4 or 16) and 2 to 11 of 32 (batch 4 vs 16). Do not expect byte-identical text in default mode, with or without the head.

**Against DFlash2.** This head was faster in all nine cells, by 3% (GSM8K, batch 4) to 22% (HumanEval, batch 4). Speedups are over the same baseline, with the same prompts and vLLM build:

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

## What's next

- **H100 numbers.** A datacenter GPU has far more bandwidth per parameter, so the draft's cost
  matters more and the bar for 2x is higher (we estimate an acceptance length of about 2.5 to 2.9
  at batch 1 with an FP8 target).
- **A better head.** The EAGLE 3.1 and speculators-default ablation arms, more varied data, and
  longer contexts. Epoch 3 suggests more of the same data won't help much.
- **Upstream.** A vLLM recipe entry for Nanbeige4.3-33B with the head.
