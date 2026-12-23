# Spark M3 and M4: draft length, speed and equality (2026-12-22 to 2026-12-23)

Head v0 (`runs/release/v0-armA`) on the DGX Spark. Sources: `runs/bench/spark-m3-pick.json`,
`runs/bench/spark-m4.jsonl`, `runs/eq/m4/` and `runs/bench_raw/spark-m4/`.

## Summary

- **Speed:** 1.54x to 2.21x over plain decoding with the per-batch schedule.
- **The 2x goal at batch 1 to 4 is partly met:** HumanEval at batch 1 and 4, and GSM8K at batch 1.
  GSM8K at batch 4 (1.87x) and MT-Bench at both sizes (1.61x) miss it.
- **Equality:** 0 mismatches in 516 token-level comparisons in batch-invariant mode.
- **DFlash2 comparison:** this head was faster in all nine cells, by 3% to 22%.

## M3: draft length

Speedup by k, averaged over the three datasets as `pick_k.py` does (small subsets, 512 output
tokens, 1 repeat). The best k per batch size is in bold.

| Batch | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 | k=7 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.50x | 1.74x | 1.85x | **1.89x** | 1.87x | 1.87x | 1.81x |
| 4 | 1.48x | 1.69x | **1.80x** | 1.75x | 1.70x | 1.68x | 1.60x |
| 16 | 1.37x | 1.54x | 1.60x | **1.60x** | 1.58x | 1.58x | 1.55x |

Mean acceptance length for k=1 to 7: 1.62, 1.95, 2.14, 2.23, 2.29, 2.33, 2.32. The best single k is 3.
The k=3 and k=4 averages differ by 3% or less at every batch size, with 1 repeat.

## M4: speed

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

At batch 4 both configurations use k=3, so they are repeat measurements of the same setting. They agree
within 1%.

## M4: greedy equality

Token-level, batch-invariant mode, compared with the baseline at batch 16. Every output was token-identical, with 0 mismatches:

| Head at batch | MT-Bench | HumanEval | GSM8K |
|---:|---:|---:|---:|
| 16 | 80/80 | 164/164 | 200/200 |
| 4 | 16/16 | 16/16 | 16/16 |
| 1 | 8/8 | 8/8 | 8/8 |

The baseline at batch 1 also matched itself at batch 16 on 24 of 24 prompts in this mode.

The speed runs use vLLM's default mode, which is not batch-invariant. There, 6% to 44% of the head's texts were identical to the baseline's. The baseline is no more consistent with itself: across batch sizes, its own texts were identical on 0 to 6 of 16 prompts (batch 1 vs 4 or 16) and 2 to 11 of 32 (batch 4 vs 16). Do not expect byte-identical text in default mode, with or without the head.

Reproduce the baseline's self-comparison with
`python scripts/bench/self_agreement.py --raw-dir runs/bench_raw/spark-m4`.

## DFlash2 comparison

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

## Limits

- One repeat per cell, not the three in ADR-003.
- Batch 1 and 4 use seeded subsets of 16 and 32 prompts per dataset.
- DGX Spark only. There are no H100 numbers.
