"""Dump greedy token ids for the equality check (ADR-003).

Baseline, with top-2 logprobs so mismatches can be classified as near-ties:

    python scripts/bench/dump_greedy.py --model Nanbeige/Nanbeige4.3-33B \
        --prompts data/bench/mtbench.jsonl --batch-size 4 --top2 \
        --out runs/eq/base-mtbench-b4.jsonl

Speculative, then compare:

    python scripts/bench/dump_greedy.py ... --out runs/eq/eagle3-k5-mtbench-b4.jsonl \
        --speculative-config '{"method": "eagle3", "model": "HEAD", "num_speculative_tokens": 5}'
    sh-check-equality --baseline runs/eq/base-mtbench-b4.jsonl \
        --candidate runs/eq/eagle3-k5-mtbench-b4.jsonl

--batch-size caps vLLM's max_num_seqs so the engine batches exactly like the serving
benchmark at that concurrency.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from speed_heads.runlog import RunMeta, read_jsonl


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--revision", default=None)
    p.add_argument("--prompts", required=True)
    p.add_argument("--batch-size", type=int, required=True)
    p.add_argument("--max-tokens", type=int, default=None, help="default: per-row output_tokens")
    p.add_argument("--speculative-config", default=None)
    p.add_argument("--top2", action="store_true", help="record top-1 vs top-2 logprob gap")
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--batch-invariant",
        action="store_true",
        help="set VLLM_BATCH_INVARIANT=1 (equality runs only; slower)",
    )
    p.add_argument("--out", required=True)
    args = p.parse_args()

    if args.batch_invariant:
        os.environ["VLLM_BATCH_INVARIANT"] = "1"
    from vllm import LLM, SamplingParams

    rows = read_jsonl(args.prompts)
    spec = json.loads(args.speculative_config) if args.speculative_config else None
    llm = LLM(
        model=args.model,
        revision=args.revision,
        seed=args.seed,
        max_num_seqs=args.batch_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=False,
        speculative_config=spec,
    )
    params = [
        SamplingParams(
            temperature=0.0,
            max_tokens=args.max_tokens or int(r["output_tokens"]),
            logprobs=2 if args.top2 else None,
            seed=args.seed,
        )
        for r in rows
    ]
    outputs = llm.generate([r["prompt"] for r in rows], params)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r, o in zip(rows, outputs, strict=True):
            c = o.outputs[0]
            gaps = None
            if args.top2 and c.logprobs:
                gaps = []
                for pos in c.logprobs:
                    lps = sorted((lp.logprob for lp in pos.values()), reverse=True)
                    gaps.append(lps[0] - lps[1] if len(lps) > 1 else float("inf"))
            rec = {
                "id": r["id"],
                "token_ids": list(c.token_ids),
                "finish_reason": c.finish_reason,
                "top2_gap": gaps,
            }
            f.write(json.dumps(rec) + "\n")
    meta = RunMeta(kind="dump_greedy", config=vars(args), seed=args.seed).to_dict()
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    main()
