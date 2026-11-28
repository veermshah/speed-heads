# Speed Heads

EAGLE-3 speculative decoding draft heads for new open models, trained, benchmarked and verified in vLLM.

**Status:** private, work in progress. First target: [Nanbeige4.3-33B](https://huggingface.co/Nanbeige/Nanbeige4.3-33B) (Apache-2.0, released 2026-10-25), which had no public EAGLE-3 head as of 2026-11-28.

**Goal:** 2x or better decode speed at small batch sizes with greedy output identical to the base model, on a DGX Spark and an H100.

## Layout

```
configs/      model, data mix and benchmark matrix configs
docs/adr/     architecture decision records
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
