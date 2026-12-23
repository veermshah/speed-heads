"""Dump greedy token ids for the equality check (ADR-003).

Baseline, with top-2 logprobs so mismatches can be classified as near-ties, all three
prompt sets in one engine start:

    python scripts/bench/dump_greedy.py --model Nanbeige/Nanbeige4.3-33B --revision <sha> \
        --prompts data/bench/{mtbench,humaneval,gsm8k}.jsonl --batch-size 16 --top2 \
        --batch-invariant --out-dir runs/eq/base-b16

Speculative, then compare per dataset:

    python scripts/bench/dump_greedy.py ... --out-dir runs/eq/eagle3-b16 \
        --speculative-config '{"method": "eagle3", "model": "HEAD", "num_speculative_tokens": 5}'
    sh-check-equality --baseline runs/eq/base-b16/mtbench.jsonl \
        --candidate runs/eq/eagle3-b16/mtbench.jsonl

--batch-size caps vLLM's max_num_seqs so the engine batches exactly like the serving
benchmark at that concurrency. --sample N runs a seeded sample of N prompts per file (the
Spark cannot afford every prompt at batch 1); compare those with `sh-check-equality
--subset`. Prompts are passed as token ids (`prompt_token_ids` from prepare_prompts.py) so
the engine cannot add a second BOS token.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

from speed_heads.runlog import RunMeta, read_jsonl


def sample_rows(rows: list[dict], n: int | None, seed: int) -> list[dict]:
    """A seeded sample of n rows in file order (all rows if n is None or >= len)."""
    if n is None or n >= len(rows):
        return list(rows)
    keep = set(random.Random(seed).sample(range(len(rows)), n))
    return [r for i, r in enumerate(rows) if i in keep]


def engine_prompt(row: dict) -> dict:
    if "prompt_token_ids" in row:
        return {"prompt_token_ids": list(row["prompt_token_ids"])}
    raise ValueError(
        f"row {row.get('id')} has no prompt_token_ids; re-run scripts/bench/prepare_prompts.py"
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--revision", default=None)
    p.add_argument("--prompts", nargs="+", required=True)
    p.add_argument("--batch-size", type=int, required=True)
    p.add_argument("--max-tokens", type=int, default=None, help="default: per-row output_tokens")
    p.add_argument("--sample", type=int, default=None, help="seeded sample of N prompts per file")
    p.add_argument("--speculative-config", default=None)
    p.add_argument("--top2", action="store_true", help="record top-1 vs top-2 logprob gap")
    p.add_argument("--max-model-len", type=int, default=16384)
    # The Spark's 121 GB is unified memory shared with other containers: never above 0.70.
    p.add_argument("--gpu-memory-utilization", type=float, default=0.70)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--batch-invariant",
        action="store_true",
        help="set VLLM_BATCH_INVARIANT=1 (equality runs only; slower)",
    )
    out = p.add_mutually_exclusive_group(required=True)
    out.add_argument("--out", help="output JSONL (one --prompts file only)")
    out.add_argument("--out-dir", help="writes <out-dir>/<prompts file name> per file")
    args = p.parse_args()
    if args.out and len(args.prompts) != 1:
        p.error("--out takes one --prompts file; use --out-dir for several")

    if args.batch_invariant:
        os.environ["VLLM_BATCH_INVARIANT"] = "1"
    from vllm import LLM, SamplingParams

    sets = [(path, sample_rows(read_jsonl(path), args.sample, args.seed)) for path in args.prompts]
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
    for path, rows in sets:
        params = [
            SamplingParams(
                temperature=0.0,
                max_tokens=args.max_tokens or int(r["output_tokens"]),
                logprobs=2 if args.top2 else None,
                seed=args.seed,
            )
            for r in rows
        ]
        outputs = llm.generate([engine_prompt(r) for r in rows], params)
        dest = Path(args.out) if args.out else Path(args.out_dir) / Path(path).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w", encoding="utf-8") as f:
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
        meta = RunMeta(
            kind="dump_greedy", config={**vars(args), "prompts_file": path}, seed=args.seed
        ).to_dict()
        meta["num_prompts"] = len(rows)
        dest.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, default=str))
        print(f"wrote {dest} ({len(rows)} prompts)", flush=True)


if __name__ == "__main__":
    main()
