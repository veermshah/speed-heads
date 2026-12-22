# Speed Heads

EAGLE-3 speculative decoding draft heads for new open models, trained, benchmarked and verified in vLLM.

**Status (2026-12-22):** private, work in progress. First target: [Nanbeige4.3-33B](https://huggingface.co/Nanbeige/Nanbeige4.3-33B) (Apache-2.0, released 2026-10-25), which had no public EAGLE-3 head as of 2026-11-28. Head v0 is trained (3 epochs, 20 h 56 min on a DGX Spark) and uploaded to the private Hugging Face repo `veermshah/Nanbeige4.3-33B-EAGLE3`. The M3 draft-length sweep and M4 benchmarks are running on the Spark (started 2026-12-22 13:57 CST, expected to finish around 2026-12-24).

**Goal:** 2x or better decode speed at small batch sizes with greedy output identical to the base model, on a DGX Spark and an H100.

## Results so far

Sanity run on the DGX Spark, 2026-12-22: vLLM 0.34.0, BF16 target, thinking on, 4 GSM8K prompts, 128 output tokens, k=3, 1 repeat. Too small to be a benchmark; full M4 tables follow.

| Batch size | Baseline tok/s | With head tok/s | Speedup |
|---|---:|---:|---:|
| 1 | 3.73 | 7.43 | 1.99x |
| 4 | 14.27 | 23.48 | 1.65x |

Acceptance length 2.28 (per-position acceptance 0.66, 0.39, 0.23). Token-level greedy check in batch-invariant mode: 4/4 outputs identical to the baseline. In the default serving mode (not batch-invariant) the output texts differed from the baseline on 1 of 4 prompts at batch 1 and 2 of 4 at batch 4; the baseline itself differs between batch 1 and batch 4 on 3 of 4 prompts at exactly those positions (e.g. "price" vs "Price"), while the head's outputs are identical at both batch sizes, so these are floating-point near-ties in the target, not changes made by the head. The M4 equality run measures the logit gap at every such flip. Training details and per-epoch validation accuracy are in [docs/results/spark-m2.md](docs/results/spark-m2.md).

## Use the head

The head is on the Hub as `veermshah/Nanbeige4.3-33B-EAGLE3` (private for now, so the server needs a Hugging Face token with read access). With vLLM 0.34.0:

```bash
vllm serve Nanbeige/Nanbeige4.3-33B \
  --revision df919e1e2cf077a22204c78b6c826bf3db18bc08 \
  --speculative-config '{"method": "eagle3", "model": "veermshah/Nanbeige4.3-33B-EAGLE3", "num_speculative_tokens": 3}'
```

`num_speculative_tokens` must be set (1 to 7). The model card draft is [hf/model-card/README.md](hf/model-card/README.md), and dataset and model licenses are in [docs/licenses.md](docs/licenses.md).

## Layout

```
configs/      model, data mix and benchmark matrix configs
docs/adr/     architecture decision records
docs/results/ run reports written from logs
hf/           Hugging Face model card
docs/roles/   who owns what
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

See [ADR-003](docs/adr/0003-correctness-and-benchmark-methodology.md). In short: one pinned vLLM build for every method, fixed concurrency 1, 4 and 16, three repeats, speedups computed from logs against the matching baseline, and a token-by-token equality check on every prompt with every mismatch reported.
