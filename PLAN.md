# Speed Heads: plan v0 (2026-11-28)

**Goal:** an EAGLE-3 draft head for a new open model with no public head, giving 2x or better decode speed at batch 1 to 4 in vLLM with byte-identical greedy output, published on Hugging Face with reproducible scripts, benchmarks and a write-up, plus any vLLM change it needs.

## 1. Model candidates (survey done 2026-11-28)

Checked: Hugging Face (model search, `base_model:` tags, `eagle3`/`speculator` searches, RedHatAI, lmsys), GitHub PRs and issues in vLLM, SGLang, speculators, SpecForge and EAGLE, and vLLM's own model code on `main`.

| | Nanbeige4.3-33B (pick) | Recursive Flint 40B-A2.5B | Granite-4.2-8B |
|---|---|---|---|
| Released | Oct 25, 2026 | Oct 21, 2026 | Aug 25, 2026 |
| License | Apache-2.0 | Apache-2.0 | Apache-2.0 |
| Shape | Dense 33B, `LlamaForCausalLM`, 52 layers, hidden 7168, vocab 167K | MoE 40B total / 2.5B active, sliding + full attention, vocab 150K | Dense 8B, `GraniteForCausalLM` |
| Fits Spark (128 GB) in BF16 | Yes (~66 GB) | Yes (~80 GB, tight with KV cache) | Yes (~16 GB) |
| Fits one H100 80GB | FP8 for batch 16 (official FP8 exists) | No in BF16; needs H200 or NVFP4/INT4 | Yes |
| EAGLE-3 head anywhere | None found | None found | None found |
| Other drafters that exist | DFlash2 (ProCreations, 1.76x batch 1 BF16 in SGLang), two community MTP heads | DFlash2 (incoai) | None found |
| vLLM EAGLE-3 support for the target | Yes, Llama path already exposes aux hidden states | **No.** vLLM's `FlintForCausalLM` lacks `SupportsEagle3`, so a head needs a vLLM PR first | Yes |
| Odds of 2x at batch 1 | High (dense, bandwidth bound) | Medium (2.5B active is already cheap per token) | High |
| Why it stands out | Top agentic-coding open model in its class; we can beat or match DFlash2 head to head in the same engine | Real vLLM model-code contribution; first EAGLE-3 for Flint | Fastest to iterate; least impressive and IBM could ship its own |

**Recommendation: Nanbeige4.3-33B**, with Flint as a stretch second head once the pipeline works (the vLLM `SupportsEagle3` PR for Flint is the most concrete upstream contribution available).

## 2. Prior work and how this stands out

Training an EAGLE-3 head is not new: the EAGLE-3 paper (arXiv 2503.01840), SpecForge (arXiv 2603.18567), vLLM speculators, TorchSpec and EAGLE 3.1 (vLLM blog, May 2026) all exist, and community heads appear weekly on Hugging Face. "One more head" alone is not a portfolio piece. What makes this one stand out:

1. **First EAGLE-3 head for the model**, verified absent across HF, vLLM, SGLang, speculators, SpecForge and EAGLE as of today. Re-check the day we publish.
2. **Head-to-head in one engine:** EAGLE-3 vs EAGLE 3.1 vs the existing DFlash2 drafter, same vLLM build, same prompts, same hardware.
3. **Correctness as a first-class result:** a token-by-token greedy equality harness across all prompts and batch sizes, published with the numbers.
4. **Edge plus datacenter:** DGX Spark (273 GB/s, where speculative decoding should pay off most) and H100, one methodology.
5. **A "head factory":** one config takes a model id to a trained head, benchmark report and model card. This is the business path (draft heads as a service for inference hosts).
6. **Upstream:** vLLM recipe or docs entry for the model with the head; for Flint, the model-code PR.

## 3. Milestones

| # | Milestone | Done when | Spark use |
|---|---|---|---|
| M0 | Model pick + repo | Veer picks; private repo `speed-heads` with CI, pinned deps, ADR-001 (model), roles docs | none |
| M1 | Data | ~50K prompts (chat, code, math) with target-regenerated responses and licenses logged; dataset card | **Exclusive.** Measured 57 tok/s BF16, 107 tok/s FP8 on the Spark; ~10K prompts (~25M output tokens) take ~5 days BF16 or ~2.7 days FP8, or ~4 to 8 hours on a rented H200 (~$16 to $29, needs Veer's yes) |
| M2 | Head v0 | EAGLE-3 head trained with the official recipe via vLLM speculators; acceptance length logged to W&B | **Exclusive ~18 h** (hidden-state extraction), then training ~12 h per epoch (~40 GB, can share) |
| M3 | Tuning | Sweep draft length (1 to 7) and a per-batch-size schedule (vLLM no longer supports EAGLE tree drafting, ADR-002); EAGLE 3.1 ablation | Shared, short runs |
| M4 | Benchmarks | MT-Bench, HumanEval, GSM8K at batch 1, 4, 16 on Spark and H100; greedy equality 100%; tables generated from logs | Spark: ~1 day. H100: one rental of a few hours (ask first, est. under $25) |
| M5 | Upstream | vLLM recipe/docs PR (and Flint model PR if we do Flint), reviewed and shown to Veer before opening | none |
| M6 | Write-up | README, HF model card, blog post with charts; publish when Veer says | none |

**Spark scheduling with Agent Hijack Lab:** M1 and M2 are the only long exclusive jobs (both keep a 33B target in memory). Everything else in this project runs in short windows, so Agent Hijack Lab can take the Spark between M1 and M2 or during M3 to M6.

**Budget:** GPU rental under $100 total; ask before any rental or any spend over $25; instances shut down right after use. Optional: renting one H200 on RunPod Community ($3.59/h) for M1 generation would cut 2.7 to 5 Spark days to 4 to 8 hours for roughly $16 to $29; only if Veer approves. That leaves ~$70 for the H100 benchmarks in M4.

## 4. Roles (subagents, outputs kept in the repo)

- **Tech Lead:** plan, milestones, ADRs in `docs/adr/`.
- **Research Engineer:** reads EAGLE-3 and 3.1 papers and code, owns `recipes/` and ADR on EAGLE-3 vs 3.1.
- **ML Engineer:** data generation and training runs, `scripts/data/`, `scripts/train/`.
- **Performance Engineer:** vLLM integration and benchmark harness, `bench/`.
- **Eval Engineer:** greedy equality checks and benchmark fairness review, `eval/`, signs off every results table.
- **Code Reviewer:** reviews every PR in the repo and any upstream PR before Veer sees it.
- **Writer:** README, model card, blog post, `docs/`.

## 5. Practices

Private repo until Veer says publish. Small PRs with tests and CI. Pinned Python deps, CUDA and vLLM versions per machine (Spark is aarch64 Blackwell, H100 is x86 Hopper). Seed, config and git SHA logged with every run. W&B for tracking. Results tables generated from run logs, never typed. Benchmark data kept out of training data (GSM8K test, HumanEval and MT-Bench questions excluded). Dataset and model licenses recorded in `docs/licenses.md`. vLLM contributing guide followed.

## 6. Week 1 tasks (after the pick)

1. Veer creates the private repo `veermshah/speed-heads` and tells me how to reach the Spark.
2. Scaffold: `uv` lockfile, CI (lint, unit tests, a tiny-model end-to-end smoke test on CPU), ADR-001, roles docs.
3. Research Engineer: recipe notes for EAGLE-3 vs 3.1 and training framework choice (SpecForge vs speculators vs TorchSpec), ADR-002.
4. Baseline on Spark: vLLM serves Nanbeige4.3-33B; record batch 1, 4, 16 tokens/s and latency without speculation; run the DFlash2 drafter if vLLM loads it.
5. Data: pick prompt sources with clear licenses, 500-prompt generation smoke test to measure Spark throughput, then schedule the full M1 run.
6. Eval: greedy equality harness working against the baseline.
