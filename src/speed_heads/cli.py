"""Command-line entry points. GPU-free, so they run in CI."""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

from speed_heads.runlog import RunMeta, append_jsonl, read_jsonl


def build_prompts(argv: list[str] | None = None) -> int:
    from speed_heads.data.prompts import MixConfig, build_prompt_set

    p = argparse.ArgumentParser(description="Sample the training prompt set from a mix config.")
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True, help="output JSONL of prompts")
    args = p.parse_args(argv)

    cfg = MixConfig.from_yaml(args.config)
    prompts, manifest = build_prompt_set(cfg)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for rec in prompts:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with Path(args.config).open(encoding="utf-8") as f:
        import yaml

        raw = yaml.safe_load(f)
    meta = RunMeta(kind="build_prompts", config=raw, seed=cfg.seed).to_dict()
    meta["manifest"] = manifest
    out.with_suffix(".manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True))
    print(json.dumps(manifest, indent=2))
    return 0


def check_equality(argv: list[str] | None = None) -> int:
    from speed_heads.eval.equality import compare_runs

    p = argparse.ArgumentParser(description="Compare greedy outputs of two runs token by token.")
    p.add_argument("--baseline", required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument(
        "--tie-eps",
        type=float,
        default=0.25,
        help="top-2 logprob gap below which a flip counts as a near-tie; calibrate from the "
        "noise-floor run",
    )
    p.add_argument(
        "--subset",
        action="store_true",
        help="the candidate covers a sample of the baseline's prompts; compare only those",
    )
    p.add_argument("--out", help="write the full report as JSON")
    args = p.parse_args(argv)

    report = compare_runs(
        read_jsonl(args.baseline), read_jsonl(args.candidate), args.tie_eps, args.subset
    )
    d = report.to_dict()
    if args.out:
        Path(args.out).write_text(json.dumps(d, indent=2))
    print(
        f"exact {report.exact}/{report.total} ({report.exact_rate:.4f}), "
        f"mismatches {len(report.mismatches)} (near-tie {report.near_tie_mismatches}), "
        f"missing {len(report.missing_in_candidate)}, extra {len(report.extra_in_candidate)}"
    )
    return 0 if report.passed else 1


def make_tables(argv: list[str] | None = None) -> int:
    from speed_heads.report.tables import markdown_table, merge_equality

    p = argparse.ArgumentParser(description="Render results tables from benchmark JSONL logs.")
    p.add_argument("--results", nargs="+", required=True, help="JSONL files or globs")
    p.add_argument(
        "--equality",
        nargs="*",
        default=[],
        help="equality JSONL (scripts/bench/check_bench_equality.py) to fill the match column",
    )
    p.add_argument("--out", help="write markdown here instead of stdout")
    args = p.parse_args(argv)

    def load(patterns):
        rows = []
        for pattern in patterns:
            for path in sorted(glob.glob(pattern)) or [pattern]:
                rows.extend(read_jsonl(path))
        return rows

    records = load(args.results)
    if args.equality:
        records = merge_equality(records, load(args.equality))
    table = markdown_table(records)
    if args.out:
        Path(args.out).write_text(table)
    else:
        sys.stdout.write(table)
    return 0


def record_result(path: str, record: dict) -> None:
    append_jsonl(path, record)
