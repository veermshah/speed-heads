# Speed Heads

EAGLE-3 speculative decoding draft heads for new open models, trained, benchmarked and verified in vLLM.

**Status (2026-12-23):** v0 is released. The first target is [Nanbeige4.3-33B](https://huggingface.co/Nanbeige/Nanbeige4.3-33B) (Apache-2.0, released 2026-10-25). The head was trained for 3 epochs (20 h 56 min) on one DGX Spark and is on Hugging Face as [`veermshah/Nanbeige4.3-33B-EAGLE3`](https://huggingface.co/veermshah/Nanbeige4.3-33B-EAGLE3). It has only been benchmarked on the Spark.

**Goal:** 2x or better decode speed at small batch sizes with greedy output identical to the base model, on a DGX Spark and an H100. On the Spark, the 2x goal at batch 1 to 4 is met on HumanEval and on GSM8K at batch 1. GSM8K at batch 4 (1.87x) and MT-Bench (1.61x) miss it.

## Results so far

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

![Speedup over plain decoding for this head and DFlash2](docs/blog/img/speedup.png)

The head was faster than the existing DFlash2 drafter in all nine cells, by 3% to 22%, with one run each and DFlash2 only at its trained draft length ([details and caveats](docs/results/spark-m3-m4.md#dflash2-comparison)).

In batch-invariant mode, all 516 token-level comparisons with the head matched the baseline exactly. Default-mode texts are not reproducible across batch sizes, with or without the head. Details: [M3 and M4 results](docs/results/spark-m3-m4.md), [training](docs/results/spark-m2.md).

## Use the head

The head is on the Hub as `veermshah/Nanbeige4.3-33B-EAGLE3`. With vLLM 0.34.0:

```bash
vllm serve Nanbeige/Nanbeige4.3-33B \
  --revision df919e1e2cf077a22204c78b6c826bf3db18bc08 \
  --speculative-config '{"method": "eagle3", "model": "veermshah/Nanbeige4.3-33B-EAGLE3", "num_speculative_tokens": 3}'
```

`num_speculative_tokens` must be set (1 to 7). The model card source is [hf/model-card/README.md](hf/model-card/README.md), and dataset and model licenses are in [docs/licenses.md](docs/licenses.md).

## Layout

```
configs/      model, data mix and benchmark matrix configs
docs/adr/     architecture decision records
docs/results/ run reports written from logs
hf/           Hugging Face model card
src/speed_heads/
  data/       prompt sampling and decontamination
  eval/       greedy output equality
  bench/      vLLM spec-decode metrics and benchmark helpers
  report/     results tables generated from logs
scripts/      GPU-side entry points (data generation, training, benchmarks)
tests/        CPU unit tests run in CI
```

## Development

```bash
uv sync --extra dev
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
```

GPU dependencies are pinned per machine in `env/` (the Spark is aarch64 Blackwell, the H100 box is x86_64 Hopper).

## Methodology

See [ADR-003](docs/adr/0003-correctness-and-benchmark-methodology.md). In short: one pinned vLLM build for every method, fixed concurrency 1, 4 and 16, speedups computed from logs against the matching baseline, and a token-by-token equality check on every prompt with every mismatch reported. ADR-003 calls for three repeats; the results above are from one, to fit the Spark.

The write-up is in [docs/blog/speed-heads-v0.md](docs/blog/speed-heads-v0.md).

## License

[Apache-2.0](LICENSE).
