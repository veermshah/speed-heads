# ADR-003: Correctness and benchmark methodology

- Status: proposed
- Owner: Eval Engineer (sign-off), Performance Engineer

## Output equality

Claim to verify: with greedy decoding, the EAGLE-3 run produces exactly the tokens the base model produces alone.

- Exact arithmetic guarantees this. Real kernels do not: the verification pass scores k+1 tokens at once with different GEMM shapes and attention splits than single-token decode, and batching changes reduction order. A position where the top two tokens are almost tied can flip, and every later token then differs.
- Method: for every benchmark prompt at every batch size, dump token ids from the baseline and from each speculative config with temperature 0, same seed, same max_tokens, same precision. Compare with `sh-check-equality`.
- Headline number is the strict exact-match rate. Every mismatch is listed with its position and the baseline's top-1 vs top-2 logprob gap; gaps under `tie_eps` are labeled near-tie. bf16 logits around 16 to 32 are spaced 0.125 apart, so `tie_eps` starts at 0.25 and is calibrated from the noise-floor run below; the full gap list is published. We do not hide or round them.
- Run the equality suite with `VLLM_BATCH_INVARIANT=1` (vLLM 0.34.0, beta), which removes batch-composition effects but not verify-vs-decode differences (open RFC #54506). Speed runs stay in the default mode.
- Noise floor: also compare baseline at batch 1 against baseline at batch 16, with no speculation. Divergence there shows how much is plain floating-point behavior.
- A mismatch that is not a near-tie blocks publishing.
- Never use the lossy `fly` or benchmark-only `synthetic` rejection samplers in any published run.

## Throughput and latency

- Engine: one pinned vLLM version for every method, served with the OpenAI-compatible server, the same flags apart from `--speculative-config`.
- Load: fixed client concurrency of 1, 4 and 16 (one request in flight per slot), 8 warm-up requests discarded, 3 repeats, median reported with min and max kept in the raw log.
- Metrics: output tokens per second, TPOT, ITL, TTFT, end-to-end latency, and acceptance length from vLLM's spec-decode counters (difference of before and after snapshots).
- Datasets: MT-Bench (80 first turns), HumanEval (164), GSM8K test (200 sampled with a fixed seed). All three are excluded from training data by exact and 13-gram decontamination.
- Thinking mode on, matching how the model is served; max_tokens fixed per dataset so long reasoning traces do not dominate.
- Speedup is always against the baseline with the same hardware, dataset, batch size, precision, served model and revision, output length, prompt count, prompt-file hash and vLLM version, computed by `sh-make-tables` from the logs.
- A run with failed requests, or a speculative run with zero drafts, raises instead of logging a number.
- Prompts are rendered once with the chat template and checked to tokenize to the template's own ids, so the server never adds a second BOS token. Nothing in a results table is typed by hand.
- Each run log stores the seed, full config, config hash, git sha, package versions, GPU and CUDA version.

## Secondary tables

The headline runs use thinking mode with a 1,024-token cap, so they mostly measure reasoning text, and MT-Bench uses first turns only. For comparison with the EAGLE-3 paper we add thinking-off runs and two-turn MT-Bench as secondary tables.

## Fairness checks before publishing

- Same prompts, same chat template, same max_tokens for every method.
- The DFlash2 comparison uses its published checkpoint and the config its card recommends, noted in the table.
- Report where EAGLE-3 loses (for example batch 16 on the H100), not only where it wins.
