"""Render the benchmark prompt sets with the target's chat template.

    python scripts/bench/prepare_prompts.py --model-config configs/models/nanbeige4.3-33b.yaml \
        --bench-config configs/bench/matrix.yaml --out-dir data/bench

Writes one JSONL per dataset (rows: id, prompt, prompt_token_ids, output_tokens) plus a
manifest with the tokenizer revision and dataset fingerprints. CPU only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from speed_heads.bench.eval_prompts import (
    as_token_ids,
    checked_prompt,
    gsm8k_items,
    humaneval_items,
    mtbench_items,
    render_items,
)
from speed_heads.runlog import RunMeta


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-config", required=True)
    p.add_argument("--bench-config", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer

    mcfg = yaml.safe_load(Path(args.model_config).read_text())
    bcfg = yaml.safe_load(Path(args.bench_config).read_text())
    tok = AutoTokenizer.from_pretrained(
        mcfg["hf_id"], revision=mcfg["revision"], use_fast=False, trust_remote_code=True
    )
    thinking = bool(mcfg["chat_template_kwargs"]["enable_thinking"])

    def render(messages, enable_thinking):
        kw = dict(add_generation_prompt=True, enable_thinking=enable_thinking)
        text = tok.apply_chat_template(messages, tokenize=False, **kw)
        ids = as_token_ids(
            tok.apply_chat_template(messages, tokenize=True, return_dict=False, **kw)
        )
        # The server gets the text with add_special_tokens=false (vllm_cli.bench_command),
        # so it must encode without specials to exactly the template's ids. See the
        # eval_prompts module docstring for why stripping BOS does not work for Nanbeige.
        return checked_prompt(text, lambda s: tok(s, add_special_tokens=False).input_ids, ids)

    ds = bcfg["datasets"]
    sets = {
        "mtbench": mtbench_items(load_dataset(ds["mtbench"]["source"], split="train")),
        "humaneval": humaneval_items(load_dataset(ds["humaneval"]["source"], split="test")),
        "gsm8k": gsm8k_items(
            load_dataset(ds["gsm8k"]["source"], ds["gsm8k"]["config"], split="test"),
            n=ds["gsm8k"]["n"],
            seed=bcfg["seed"],
        ),
    }
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, items in sets.items():
        rows = render_items(items, render, thinking, ds[name]["max_tokens"])
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts[name] = len(rows)
    meta = RunMeta(
        kind="prepare_bench_prompts", config={"model": mcfg, "bench": bcfg}, seed=bcfg["seed"]
    ).to_dict()
    meta["counts"] = counts
    meta["tokenizer_revision"] = getattr(tok, "init_kwargs", {}).get("_commit_hash")
    (out / "manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True, default=str))
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
