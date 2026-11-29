"""Regenerate every assistant turn with the target model (M1).

    python scripts/data/generate_responses.py --model Nanbeige/Nanbeige4.3-33B \
        --prompts data/prompts/mix-v0.jsonl --out data/gen/mix-v0.jsonl --limit 500   # smoke test

Resumable: ids already in --out are skipped. Work is done in chunks so a crash loses at
most one chunk. Each output row keeps, per assistant turn, the exact rendered input text
and the generated token ids, so training does not depend on re-rendering the template.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from speed_heads.data.conversations import (
    messages_for_turn,
    request_seed,
    sampling_for,
    thinking_for,
)
from speed_heads.data.prompts import normalize_tools, seeded_sample
from speed_heads.runlog import RunMeta, append_jsonl, read_jsonl, repair_jsonl


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--revision", default=None)
    p.add_argument("--prompts", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-tokens", type=int, default=6144, help="cap per assistant turn")
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--chunk", type=int, default=1000)
    p.add_argument(
        "--limit", type=int, default=None, help="seeded sample across all sources (smoke tests)"
    )
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    p.add_argument("--max-num-seqs", type=int, default=128)
    p.add_argument("--quantization", default=None, help="e.g. fp8 for faster generation")
    args = p.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    records = read_jsonl(args.prompts)
    if args.limit:
        records = seeded_sample(records, args.limit, args.seed)
    out = Path(args.out)
    if cut := repair_jsonl(out):
        print(f"removed a partial last line ({cut} bytes) from {out}", flush=True)
    done = {r["id"] for r in read_jsonl(out)} if out.exists() else set()
    todo = [r for r in records if r["id"] not in done]
    print(f"{len(done)} done, {len(todo)} to go", flush=True)

    tok = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision, use_fast=False, trust_remote_code=True
    )
    llm = LLM(
        model=args.model,
        revision=args.revision,
        seed=args.seed,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        quantization=args.quantization,
    )
    meta = RunMeta(kind="generate_responses", config=vars(args), seed=args.seed).to_dict()
    out.with_name(f"{out.stem}.meta.{meta['run_id']}.json").write_text(
        json.dumps(meta, indent=2, default=str)
    )
    headroom = 64  # minimum generation budget for a turn to be worth running

    def render(rec: dict, assistant: list[str]) -> list[int]:
        # Token ids straight from the chat template: no second BOS, no re-tokenization drift.
        return list(
            tok.apply_chat_template(
                messages_for_turn(rec, assistant),
                tools=normalize_tools(rec.get("tools")),
                tokenize=True,
                return_dict=False,  # transformers 5.x returns a BatchEncoding by default
                add_generation_prompt=True,
                enable_thinking=thinking_for(rec),
                preserve_thinking=False,
            )
        )

    for start in range(0, len(todo), args.chunk):
        chunk = todo[start : start + args.chunk]
        state = {r["id"]: {"rec": r, "assistant": [], "turns": []} for r in chunk}
        t0, n_tokens = time.time(), 0
        max_turns = max(len(r["user_turns"]) for r in chunk)
        for turn in range(max_turns):
            active = []
            for s in state.values():
                if s.get("skipped") or turn >= len(s["rec"]["user_turns"]):
                    continue
                ids = render(s["rec"], s["assistant"])
                if len(ids) > args.max_model_len - headroom:
                    # Stop this conversation here; earlier turns are kept.
                    s["skipped"] = f"turn {turn} context {len(ids)} tokens"
                    continue
                active.append((s, ids))
            if not active:
                break
            prompts = [{"prompt_token_ids": ids} for _, ids in active]
            params = [
                SamplingParams(
                    **sampling_for(s["rec"]),
                    max_tokens=min(args.max_tokens, args.max_model_len - len(ids)),
                    seed=request_seed(args.seed, s["rec"]["id"], turn),
                    skip_special_tokens=False,  # keep <think> tags in the history text
                )
                for s, ids in active
            ]
            outs = llm.generate(prompts, params)
            for (s, ids), o in zip(active, outs, strict=True):
                c = o.outputs[0]
                s["assistant"].append(c.text)
                s["turns"].append(
                    {
                        "input_token_ids": ids,
                        "output_token_ids": list(c.token_ids),
                        "output_text": c.text,
                        "finish_reason": c.finish_reason,
                    }
                )
                n_tokens += len(c.token_ids)
        for s in state.values():
            rec = s["rec"]
            append_jsonl(
                out,
                {
                    "id": rec["id"],
                    "source": rec["source"],
                    "domain": rec["domain"],
                    "license": rec["license"],
                    "thinking": thinking_for(rec),
                    "turns": s["turns"],
                    "skipped": s.get("skipped"),  # kept so a resume does not retry it
                },
            )
        dt = time.time() - t0
        print(
            f"chunk {start // args.chunk}: {len(chunk)} rows, {n_tokens} tokens, "
            f"{n_tokens / dt:.0f} tok/s",
            flush=True,
        )


if __name__ == "__main__":
    main()
