# ADR-001: Target model is Nanbeige4.3-33B

- Status: accepted (Veer, 2026-11-28)
- Owner: Tech Lead

## Context

We need a recently released open model with no public EAGLE-3 head that fits a DGX Spark (128 GB unified memory) for data generation and training, and that vLLM can serve with an EAGLE-3 head. The survey on 2026-11-28 covered Hugging Face (model search, `base_model:` tags, `eagle3` and `speculator` searches, RedHatAI and lmsys orgs), GitHub PRs and issues in vLLM, SGLang, speculators, SpecForge and EAGLE, and vLLM's model code on `main`.

## Options

| | Nanbeige4.3-33B | Recursive Flint 40B-A2.5B | Granite-4.2-8B |
|---|---|---|---|
| License | Apache-2.0 | Apache-2.0 | Apache-2.0 |
| Shape | Dense 33B, Llama arch | MoE, 2.5B active | Dense 8B |
| vLLM EAGLE-3 target support | yes (`llama.py` implements `SupportsEagle3`) | no (`FlintForCausalLM` lacks it) | yes |
| Existing drafters | DFlash2 (two), community MTP heads | DFlash2 | none |
| Odds of 2x at batch 1 | high | medium | high |

Rejected early: Qwen3.8-27B (EAGLE4, DFlash2, DSpark and MTP heads already exist), Inkling-2-Mini (native MTP, custom looped architecture), TwIL-8B (non-commercial license), Raon-1 (custom architecture, vendor DFlash2), and large MoEs that do not fit the Spark.

## Decision

Nanbeige4.3-33B. Dense and memory-bandwidth bound, so speculative decoding pays off most; already on vLLM's native Llama path; strong agentic-coding model released 2026-10-25; and an existing DFlash2 drafter gives a direct, same-engine comparison.

## Consequences

- BF16 weights are about 66 GB: fine on the Spark, too tight for batch 16 on one H100 80GB, so H100 runs use the official FP8 checkpoint and equality is checked FP8 vs FP8 there.
- Thinking mode is on by default and long, so data generation is capped per response and the budget is measured in a smoke test before the full run.
- Flint stays a stretch goal: it needs a vLLM PR adding `SupportsEagle3` to `FlintForCausalLM`.
- Novelty must be re-checked right before publishing.
