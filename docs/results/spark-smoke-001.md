# Spark smoke test 001 (2026-11-28/29)

Status: **complete**. The day-1 setup and throughput test ran on the DGX Spark (GB10). It took three
config/code fixes beyond the expected `revision:` pin, all listed below.

## Environment

- torch/vllm/CUDA: `2.14.0+cu130 13.0 True (12, 1) 0.34.0` (`env/spark.hw.txt`)
- NVIDIA GB10, driver 580.178.04, 121 GiB unified memory; Ubuntu 24.04.5 aarch64
- `env/vllm-spark.lock.txt`: pip freeze, 207 packages (transformers 5.22.2, huggingface_hub 2.5.0,
  datasets 4.1.1)
- Target: `Nanbeige/Nanbeige4.3-33B` at `df919e1e2cf077a22204c78b6c826bf3db18bc08` (62 GB, 14 shards)

## Generation (200 rows, `--chunk 200`)

Both runs used `--gpu-memory-utilization 0.80` (the default), `max_model_len` 16384,
`max_num_seqs` 128 and `max_tokens` 6144. Neither run went out of memory, so utilization was never lowered.
The first 200 rows of `mix-v0.jsonl` all come from `wildchat_en` (the file is ordered by source),
so these runs exercise single-turn English chat only.

| | BF16 | FP8 (`--quantization fp8`) |
|---|---|---|
| Rows done / skipped | 200 / 0 | 200 / 0 |
| Turns (stop / length) | 212 (170 / 42) | 212 (168 / 44) |
| Total output tokens | 513,316 | 509,577 |
| Wall time (generation) | 9,006 s (2 h 30 min) | 4,762 s (1 h 19 min) |
| Throughput | **57 tok/s** | **107 tok/s** |
| Average output tokens per row | 2,567 | 2,548 |
| KV cache | 31.3 GiB, 157,696 tokens (9.6× at 16k) | 60.1 GiB, 299,008 tokens (18.3× at 16k) |
| Engine init | 49 s | 73 s (21 s compile) |

Wall time is total tokens divided by the tok/s that `generate_responses.py` prints. That matches the log
timestamps (BF16 05:52 to 08:22, FP8 08:25 to 09:44). About 21% of turns hit the 6,144-token cap,
so the average length is a lower bound on the model's natural length.

## Fixes

1. **`env/vllm-spark.in`**: `huggingface_hub>=0.30,<2` changed to `>=2.0,<3`. `vllm 0.34.0` requires
   `huggingface_hub>=2.0.0`, so the original pin made pip fail with `ResolutionImpossible`.
2. **`configs/models/nanbeige4.3-33b.yaml`**: `revision: main` changed to the resolved sha (expected step).
3. **Prompt loader (`src/speed_heads/data/prompts.py`, `configs/data/prompt_mix.yaml`)**: three
   sources failed in the `datasets` JSON loader because pyarrow can't infer one schema:
   - `Nemotron-SFT-OpenCode-v1` general and bash_only_tool:
     `ArrowInvalid: JSON parse error: Column(/messages/[]/content) changed from string to array in row 0`
   - `Nemotron-SFT-Agentic-v2` tool_calling:
     `Column(/tools/[]/function/parameters/properties/limit/default) changed from string to number`

   I added an optional `data_files:` glob to `Source`. When it is set, the JSONL files are read line by
   line with `json.loads` through `HfFileSystem` (`hf_raw_jsonl`), at the same pinned revision. The
   three sources now use it, and the `# VERIFY` on the general split was resolved.
4. **`opencode_agentic_bash` `oversample: 8.0`** (was 2.0): the split has 96,875 rows but only
   7,977 unique first-user prompts, and about 90% of those also appear in `general`. After the
   context-length filter (45,592 rows dropped) and the cross-source dedup, 2.0 left 1,465 of 1,500. A
   dry run at 8.0 selected 1,500 of 1,500.
5. **`scripts/data/generate_responses.py`**: added `return_dict=False` to `apply_chat_template`.
   In transformers 5.x, `tokenize=True` returns a `BatchEncoding` by default, so `list(...)` gave
   `['input_ids', 'attention_mask']`. vLLM then failed with
   `TypeError: '<' not supported between instances of 'str' and 'int'` (in `validate_token_ids`). The bug
   also made the context-length check see 2 tokens for every prompt.

## Prompt build (`data/prompts/mix-v0.jsonl`)

50,000 prompts (chat 20,000, code 17,500, math/reasoning 12,500). All 14 sources reached their full
count. The manifest is `data/prompts/mix-v0.manifest.json`, with config hash `8f45c19fedd00886`.
Decontamination removed 30 prompts in total: 13 from opencodeinstruct, 7 from opencode_agentic_bash,
4 from opencodereasoning, 3 from opencode_agentic_general, and 1 each from wildchat_en,
wildchat_en_multiturn and oasst2_roots.

Operational notes, with no repo change:
- The full build scans every source and takes about 2.5 h. Output is only written at the end.
- One attempt died on a transient DNS failure (`httpx2.ConnectError: [Errno -3] Temporary failure in name
  resolution`). huggingface_hub 2.x raises httpx errors, which `datasets`' streaming retry wrapper
  doesn't catch. I reran with a local launcher (in the gitignored `runs/`) that raises
  `datasets.config.STREAMING_READ_MAX_RETRIES` and huggingface_hub's backoff limits, then calls
  `speed_heads.cli.build_prompts`. Consider adding retries to the loader itself before the full run.

## Tool format observation

The OpenCode sources store tools as `{id, description, inputSchema: {jsonSchema}}`, not the OpenAI
`{type: "function", function: {...}}` that `nemotron_tool_calling` uses. The tools pass to
`apply_chat_template(tools=...)` unconverted. On the CPU, Nanbeige's template rendered 20 of 20
prompts from each of the three tool sources without error, and the tool names appear in the
prompt text. The smoke rows contain no tool prompts, so how the model *behaves* on the OpenCode format
is still untested. Decide whether to convert them to the OpenAI format before the full regeneration.

## Disk (all inside the clone)

| Path | Size |
|---|---|
| .hf (model 62 GB + dataset caches) | 96 GB |
| .venv-vllm | 9.3 GB |
| .cache | 4.2 GB |
| data | 241 MB |
| runs (logs, smoke outputs) | 14 MB |
| **total clone** | **110 GB** |

## GPU

After the runs, `nvidia-smi` shows only the pre-existing PIDs 3984 and 4049, plus the desktop daemon.
No Speed Heads process is left running.
