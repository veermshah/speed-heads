# Prompt mix for training-data generation

Owner: ML Engineer. Status: draft v0, 2026-11-28. Config: `configs/data/prompt_mix.yaml`.

We keep only the prompts (user turns, system prompts and tool definitions) from public datasets and regenerate every assistant turn with Nanbeige4.3-33B, so the EAGLE-3 head learns the target's own distribution. Target: 50,000 prompts, 40% chat, 35% code, 25% math and reasoning. Seed 1234.

Selection rule: commercial-friendly license on the dataset **and** prompts written by humans or by open-weight models with permissive licenses. Sources whose prompts were written by OpenAI models (terms bar using output to develop competing models) or Llama 3.x (license requires "Llama" in the name of any model trained on its output) are left out, even though we discard their responses. Share-alike (CC-BY-SA) sources are left out so the generated dataset can be published under a permissive license.

## Chosen sources

All verified on the Hugging Face Hub on 2026-11-28 (card metadata and card text). Revision is `main` for every source: commit SHAs could not be read (see "Unverified"), so the sampler resolves and writes `configs/data/prompt_mix.lock.yaml` on its first run and every later run loads from the lock.

| # | Name | Repo id | Rev | License (metadata / card text) | Draw | Domain | Prompt field | Rows available | Who wrote the prompts | Notes |
|---|---|---|---|---|---:|---|---|---|---|---|
| 1 | wildchat_en | `allenai/WildChat-4.8M` | main | odc-by / ODC-BY | 6,000 | chat | `conversation[role=user][0].content` | 3,199,860 (non-toxic) | Real users of a ChatGPT front end | English, first user turn. Responses (GPT-4o, 4.1-mini, o1 etc.) discarded. PII redacted by Presidio, secrets removed with TruffleHog. Not gated (the `-Full` version is). |
| 2 | wildchat_en_multiturn | `allenai/WildChat-4.8M` | main | as above | 2,500 | chat | all user turns | as above | Real users | 2 to 4 turns, replay mode: original user turns kept, each assistant turn regenerated in order. Mirrors MT-Bench's 2-turn shape. |
| 3 | wildchat_zh | `allenai/WildChat-4.8M` | main | as above | 1,500 | chat | first user turn | as above | Real users | Chinese; Nanbeige is bilingual, so the head should see zh text. |
| 4 | lmarena_chat | `lmarena-ai/arena-human-preference-140k` | main | cc-by-4.0 / "User prompts are licensed under CC-BY-4.0, and model outputs are governed by the terms of use set by the respective model providers" | 6,000 | chat | `conversation_a[role=user][0].content[type=text].text` | 135,634 | Real Arena users | `evaluation_order == 1`, text only, not code, not math. Outputs discarded. |
| 5 | oasst2_roots | `OpenAssistant/oasst2` | main | apache-2.0 / Apache-2.0 | 4,000 | chat | `text` (root prompter messages) | 128,575 messages (train) | Human volunteers | `parent_id == null`, not deleted, review passed. Quota en 3,000 / zh 400 / other 600. 35 languages. |
| 6 | opencodeinstruct | `nvidia/OpenCodeInstruct` | main | cc-by-4.0 / CC BY 4.0, "ready for commercial/non-commercial use" | 6,500 | code | `input` | 5,000,000 | Synthetic (self-instruct / evol-instruct) | Card does not name the generator; the paper (arXiv 2504.04030) reports Qwen2.5-Coder-32B-Instruct (Apache-2.0). Unverified from card. Quota generic 4,000 / algorithmic 2,500. |
| 7 | opencode_agentic_general | `nvidia/Nemotron-SFT-OpenCode-v1` | main | cc-by-4.0 / CC BY 4.0, commercial use OK | 2,500 | code (agentic) | `messages[role=user][0].content` plus system prompt and tools | ~90K in split (459K total) | GPT-OSS-120B (Apache-2.0); traces by Qwen3-Coder-480B (Apache-2.0) | OpenCode CLI agent prompts with tool specs. JSONL, 5.5 GB for this split: stream. Closest match to Nanbeige's agentic-coding use. |
| 8 | opencode_agentic_bash | `nvidia/Nemotron-SFT-OpenCode-v1` | main | as above | 1,500 | code (agentic) | as above | ~97K | as above | Bash-only tool variant with long AGENTS.md system prompts (long-context agent prompts). |
| 9 | nemotron_tool_calling | `nvidia/Nemotron-SFT-Agentic-v2` | main | cc-by-4.0, apache-2.0, mit / CC BY 4.0, "ready for commercial use" | 2,500 | code (tool use, multi-turn) | `messages` user turns, system, tools | 707,052 (tool_calling) | DeepSeek-V3.2 and GLM-4.6 (both MIT) simulated user, agent and tools | First user turn with system prompt and tools (changed from replay in review). Single 15 GB JSONL: stream with a seeded shuffle buffer. |
| 10 | opencodereasoning | `nvidia/OpenCodeReasoning` | main | cc-by-4.0 / CC BY 4.0, commercial use OK | 3,000 | code (competitive) | `input` | 567,850 rows in split_0 (28,319 unique questions overall) | Human problem setters (Codeforces, AtCoder, CodeChef, LeetCode etc. via TACO, APPS, CodeContests, open-r1/codeforces) | split_0 only (split_1 needs TACO/APPS lookups). One row per unique question; keep rows whose per-row `license` is cc-by-4.0, mit or apache-2.0. R1 responses discarded. |
| 11 | lmarena_code | `lmarena-ai/arena-human-preference-140k` | main | cc-by-4.0 (prompts) | 1,500 | code | as row 4 | as row 4 | Real Arena users | `is_code == true`. Real-world code questions to balance the synthetic code sets. |
| 12 | numinamath_cot | `AI-MO/NuminaMath-CoT` | main | apache-2.0 / Apache 2.0 | 8,000 | math | `problem` | 859,494 train | Human (exam PDFs, AoPS, olympiads), OCR + translation | Keep sources cn_k12, olympiads, aops_forum, amc_aime, math. Drop orca_math, synthetic_math, synthetic_amc (GPT-4 generated) and gsm8k (taken from row 14). The Hub reports the repo was renamed (now resolves to `project-numina/NuminaMath-CoT`); the old id still loads. |
| 13 | nemotron_math_aops | `nvidia/Nemotron-SFT-Math-v4` | main | cc-by-4.0, cc-by-sa-4.0 / per-row: AoPS CC BY 4.0, Math StackExchange CC BY-SA 4.0 | 3,500 | math | `problem` | 545,431 | AoPS community (human) | Filter `license == cc-by-4.0` (AoPS only). Card says it is decontaminated against public benchmarks. Solutions by DeepSeek-V4-Pro discarded. |
| 14 | ~~gsm8k_train~~ | `openai/gsm8k` | | MIT | 0 | | | | | Removed in Tech Lead review: GSM8K is a benchmark. |
| 15 | lmarena_reasoning | `lmarena-ai/arena-human-preference-140k` | main | cc-by-4.0 (prompts) | 1,000 | reasoning | as row 4 | as row 4 | Real Arena users | Tagged math or problem_solving; disjoint from rows used in lmarena_chat. |
| | **Total** | | | | **50,000** | chat 20,000 / code 17,500 / math+reasoning 12,500 | | | | |

Generation notes for the pipeline: thinking mode `on` for code, agentic and math prompts and `mixed` (50/50 on/off) for chat, so the head sees both the `<think>` and the direct-answer distributions Nanbeige produces in serving. Sample 15% extra per source, then trim to the target count after filtering and decontamination.

## Considered and left out

| Repo id | License | Why left out |
|---|---|---|
| `HuggingFaceH4/ultrachat_200k` | MIT | User turns and answers were both generated by ChatGPT (card: "1.4M dialogues generated by ChatGPT"). OpenAI terms. It is the EAGLE-3 recipe default, so it may be used for a private ablation only, never in the released head. |
| `ise-uiuc/Magicoder-OSS-Instruct-75K` | MIT | Card: "generated by gpt-3.5-turbo-1106 ... pay attention to OpenAI's usage policy". |
| `ise-uiuc/Magicoder-Evol-Instruct-110K` | Apache-2.0 | Decontaminated evol-codealpaca-v1, whose evolved instructions came from GPT-4. |
| `meta-math/MetaMathQA` | MIT | Queries are GPT-3.5 rewrites of GSM8K and MATH train; also skews the head heavily toward GSM8K phrasing. |
| `nvidia/OpenMathInstruct-2` | CC-BY-4.0 | Problems and solutions generated with Llama-3.1-405B-Instruct; Llama 3.1 license naming clause. Its original GSM8K/MATH train problems are covered by rows 12 and 14. |
| `allenai/tulu-3-sft-mixture` | ODC-BY overall | Card: "Some portions of the dataset are non-commercial". Mixed provenance (GPT-4o personas, WildChat, FLAN, Aya). Not worth cherry-picking. |
| `HuggingFaceTB/smoltalk` | Apache-2.0 for new subsets, others inherit | Core subset smol-magpie-ultra has prompts generated by Llama-3.1-405B-Instruct; other subsets are re-hosts of MetaMathQA, OpenHermes etc. |
| `databricks/databricks-dolly-15k` | CC-BY-SA-3.0 | Human-written and commercial-OK, but share-alike would attach to a published generated dataset. |
| `nvidia/Nemotron-SFT-Science-v2` | CC-BY-SA-4.0 | Share-alike. |
| `nvidia/Nemotron-SFT-Instruction-Following-Chat-v2` | ODC-BY | Generators are permissive, but seed-prompt provenance is not stated; the v3 card says the same pipeline draws seeds from lmsys-chat-1m, which has its own license agreement. |
| `nvidia/Nemotron-SFT-Instruction-Following-Chat-v3` | CC-BY-4.0 + ODC-BY | WildChat and lmsys seed prompts are nulled in the file; the rest overlaps rows 1 to 4. |
| `nvidia/Nemotron-SFT-Agentic-v4`, `...Instruction-Following-Chat-v4` (Oct 2026) | OpenMDW-1.1 | Newest releases and a good swap for row 9 later. Held back until the OpenMDW-1.1 text and the generator terms (Gemma4-E4B, Kimi-K2.6) are reviewed. |
| open-r1 datasets | various | Not needed: OpenR1-Math problems come from NuminaMath (row 12) and open-r1/codeforces problems are inside OpenCodeReasoning (row 10). Not separately verified. |

## Evaluation sets (must never appear in training)

| Benchmark | Repo id | Split / field | Size | License |
|---|---|---|---|---|
| MT-Bench | `HuggingFaceH4/mt_bench_prompts` (mirror of `lm-sys/FastChat` `fastchat/llm_judge/data/mt_bench/question.jsonl`) | train / `prompt` (list of 2 turns) | 80 questions, 160 turns | apache-2.0 on the Hub; FastChat repo is Apache-2.0. The related `lmsys/mt_bench_human_judgments` is CC-BY-4.0. |
| HumanEval | `openai/openai_humaneval` | test / `prompt`, `entry_point` | 164 | MIT |
| GSM8K | `openai/gsm8k` (configs `main` and `socratic`) | test / `question` | 1,319 | MIT |

## Decontamination plan

Run after sampling and before any generation; log counts per source to `data/manifests/decontam_report.json` and fail the run if any eval item still matches.

1. **What is checked.** Every user turn, system prompt and tool description of every sampled row (not only the first turn), against each MT-Bench turn, each HumanEval `prompt` and each GSM8K test question.
2. **Normalize.** NFKC, lowercase, collapse whitespace. For n-grams, also strip punctuation and split on whitespace; numbers are kept, since GSM8K items differ mostly by numbers.
3. **Exact.** Drop a row if a normalized eval item equals a turn or appears inside it as a substring (catches pasted benchmark questions in WildChat and Arena).
4. **13-gram overlap.** Drop a row if it shares any 13-word n-gram with any eval item (GPT-3 / StarCoder style). Eval items shorter than 13 words fall back to substring containment.
5. **HumanEval extra rule (implemented in a stricter form: any `def <entry_point>(` drops the row).** Originally: drop a row that defines a function whose name equals a HumanEval `entry_point` and shares any 8-gram with that problem's docstring (HumanEval problems are widely copied with small edits).
6. **Near-duplicates (not implemented yet).** MinHash (5-word shingles, 128 permutations, Jaccard 0.8 or more) against eval items, logged and dropped. MinHash dedup at Jaccard 0.9 within and across training sources.
7. **Report.** The Eval Engineer signs off the report before generation starts.

Expected hits: WildChat and LMArena very likely contain some MT-Bench and HumanEval prompts pasted by users. NuminaMath's `gsm8k` subset is train-derived but is dropped anyway. Nemotron-SFT-Math-v4 states it is decontaminated against public benchmarks. None of the chosen sources is built from the three eval sets.

**Fairness note for the Eval Engineer.** GSM8K train (row 14) and Arena prompts are in-distribution for GSM8K and MT-Bench, while the EAGLE-3 paper trained on ShareGPT + UltraChat only. This is not contamination, but acceptance length on GSM8K may run higher than for heads trained on chat-only data. Report it in the write-up, and keep the option of an ablation with row 14 removed.

## Licensing and release notes

- **Weights.** All chosen sources allow commercial use of models trained on them. Attribution is required for CC-BY-4.0 and ODC-BY sources: list every source in the model card.
- **Generated dataset.** If we publish the regenerated prompt/response set, keep each row's source and license, and ship attribution. NVIDIA chose not to redistribute WildChat seed prompts in Nemotron v3; WildChat also takes data-removal requests. Safer default: publish row ids plus the regeneration script for WildChat and LMArena rows, and publish full rows for the others.
- **Upstream text copyright.** Competitive-programming statements (row 10) and contest problems (rows 12, 13) are licensed by the dataset publishers but were originally written for the contest sites. This is standard practice for open SFT data; noted, not blocking.
- **Discarded model outputs.** Responses in WildChat (OpenAI), Arena (various), OpenCodeReasoning (DeepSeek-R1), Nemotron (DeepSeek, GLM, Qwen) are never read into training.

## Unverified (to close before M1)

1. Commit SHAs: the Hub API host was blocked from this sandbox and the Hub tools do not return SHAs. Resolve on first sampler run and commit the lock file.
2. Column names marked as paths (`conversation[...]`, `messages[...]`, `tools`) were read from card schemas or the first bytes of each JSONL file; the Dataset Viewer was rate-limited (HTTP 429) for previews. Confirm with a 100-row smoke load per source.
3. Whether `nvidia/Nemotron-SFT-Agentic-v2` and `nvidia/Nemotron-SFT-OpenCode-v1` rows carry a top-level `tools` field (seen `messages` only in the first 2.5 KB).
4. OpenCodeInstruct's generator model (from the paper, not the card).
5. OASST2 English and Chinese root-prompt counts (quota assumes at least 3,000 en and 400 zh).
6. Gating: no source showed gating in Hub metadata (Nemotron repos report `gated: false`); confirm on download, especially LMArena.
7. Decontamination has not been run yet; hit counts are unknown.

## Changes after Tech Lead review (2026-11-28)

- **GSM8K train removed** (row 14). GSM8K is one of our three benchmarks, so training on its train split would flatter our GSM8K acceptance length against heads trained on general data. Its 2,000 prompts moved to NuminaMath-CoT (now 8,000). Math and reasoning stay at 12,500.
- **Tool calling is single-turn** (row 9). Replaying recorded tool outputs after regenerating the assistant turn would pair our model's tool calls with another model's tool results. We keep the system prompt, tool definitions and first user turn instead.
- **Config schema.** `configs/data/prompt_mix.yaml` now uses only keys the sampler implements (`src/speed_heads/data/prompts.py`, unknown keys are rejected): selectors such as `conversation[role=user][*].content`, `filters` (equality, `*_in`, `any_of`, `min_chars`, `max_chars`, `turn_min`, `turn_max`, `dedup_on`), `quota`, `system_field`, `tools_field`, `turns`, `streaming`, `thinking`. LMArena rows that hit both the chat and reasoning filters are removed by the global prompt dedup instead of an `exclusive_with` key.
- **Decontamination v0** implements steps 1 to 4 (NFKC, exact and substring, 13-gram) and a stricter version of step 5 (any prompt containing `def <entry_point>(` is dropped). MinHash near-duplicate checks (step 6) are a follow-up; cross-source dedup is exact on normalized user turns for now.
