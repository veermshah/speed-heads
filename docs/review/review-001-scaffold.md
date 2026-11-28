# Review 001: scaffold (7 commits, through f4e42a9)

Baseline: 44 tests pass, ruff clean. Untracked `speculator_format.py` not reviewed. (V) = verified by snippet or vLLM `main` source.

## Bugs

1. **matrix.yaml:13, run_matrix.py:59,101** (V). vLLM has no `dflash2` method (built-in is `dflash`; the validator raises), and `optional: true` is never read, so the server fails and the whole run aborts. Fix: `method: dflash`; catch startup failure for optional methods and log a skip.
2. **generate_responses.py:178-187** (V, vLLM source). One prompt over `max_model_len` raises in `generate` and kills the chunk; resume retries the same chunk forever. `max_chars` caps only user turns (prompts.py:374), not system prompts or tools. Fix: pre-tokenize, skip and log oversize rows, length-filter system+tools at sampling.
3. **prompts.py:291-292** (V). A wrong `system_field`/`tools_field` (both marked VERIFY) silently yields `None`; agentic prompts lose system and tools with no stat. Fix: count missing per source; fail above a threshold.
4. **tables.py:241** (V). `MATCH_KEYS` ignores max_tokens, num_prompts, vLLM version, model revision, thinking. A 256-token baseline vs a 1024-token EAGLE run gave speedup 2.0. Fix: add these keys or match on a matrix config hash.
5. **prompt_mix.yaml:57 vs 171-174** (V). A problem_solving Arena row passes both `lmarena_chat` and `lmarena_reasoning`; the doc says disjoint. Fix: add `criteria_v0.1.problem_solving: false` to lmarena_chat.
6. **prompts.py:395** (V). Cross-source dedup keys on joined turns, so one WildChat conversation can land in both `wildchat_en` and `wildchat_en_multiturn`. Fix: also add each first turn's normalized text to `seen`.

## Methodology

7. **equality.py:83, cli.py:46, ADR-003:12**. Logprob gap equals logit gap; bf16 logits near 16-32 are 0.125 apart, so kernel-induced flips show gaps of one or two ulps, never under 1e-3. `near_tie` will almost never fire and every flip "blocks publishing". Fix: set eps from the batch-1 vs batch-16 noise floor (or in bf16 ulps of the top logit) and log the gap histogram.
8. **Tokenization (unverified, needs tokenizer).** All paths send text (`LLM.generate`, `/v1/completions`), which tokenizes with special tokens; if the template emits BOS you get double BOS, unlike chat serving. generate_responses stores `input_text`, not `prompt_token_ids`, and training will re-tokenize with the slow tokenizer while vLLM uses the fast one. Fix: store `o.prompt_token_ids`; assert in prepare_prompts that `tok(prompt).input_ids == apply_chat_template(tokenize=True)`.
9. **generate_responses.py:190 (unverified).** `c.text` uses `skip_special_tokens=True`; if `<think>` tags are special tokens, turn-1 reasoning enters history untagged and `preserve_thinking=False` cannot strip it. Fix: decode history with `skip_special_tokens=False`; add a smoke assertion.
10. **Equality is checked offline, speed on the server.** Add `--save-detailed` to `bench_command` and also compare served baseline vs spec texts.
11. **run_matrix.py.** `precision` is only a label (H100 "fp8" serves whatever `--model` is); `failed`/`all_completed` are not enforced; nothing asserts `num_drafts > 0` for EAGLE runs.
12. **Scope of numbers.** Thinking on with 1024 max tokens measures almost only reasoning text, and MT-Bench is first turn only, so results are not comparable to EAGLE-3's 2-turn MT-Bench. Add thinking-off and 2-turn as secondary tables.

## Test gaps

- No schema-shaped fixture row per configured source to check paths, filters and quota fields resolve.
- No tests for `expand_methods`, gap extraction, mismatched-setup tables, or prefix-length equality.

## Nits

- select.py:105 takes `step` from the last object: mixed schemas give `[{'b': 2}, 1]` (V). `[k=v]` coerces to int, so `[turn=1]` misses `"1"` (V).
- prompts.py docstring "whatever order rows stream in" is false (keys use row index); `dedup_on` keeps first-seen.
- prompt-mix.md is stale: gsm8k_train row 14, NuminaMath 6,000 vs 8,000, tool_calling replay vs first_user, MinHash and 8-gram HumanEval rules not implemented. The code's `def name(` rule is broader (`def add(`).
- `.meta.json` is overwritten on resume.

Verified correct: `vllm serve`/`vllm bench serve` flags, result keys, spec-decode counter names, acceptance-length formula, bounded-heap selection, quota bucketing.

## Resolution (Tech Lead, 2026-11-28)

Fixed: bugs 1 to 6; methodology 7 (default eps 0.25, calibrated from the noise floor, gap list published), 8 (prompts sent as token ids in generation; benchmark text checked to tokenize to the template's ids, duplicate BOS stripped), 9 (`skip_special_tokens=False` for history), 10 (`--save-detailed`), 11 (model id and revision are part of every record and of baseline matching; failed requests and zero-draft speculative runs raise); selector nits; stale prompt-mix doc; per-run meta files. Tests added for each.
Deferred: 12 (thinking-off and two-turn MT-Bench secondary tables, now in ADR-003), served-path equality comparison script, schema-shaped fixture rows per source (replaced by the day-1 100-row smoke load), MinHash dedup.
