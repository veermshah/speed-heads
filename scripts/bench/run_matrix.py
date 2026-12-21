"""Run the benchmark matrix on one machine and append results to a JSONL log.

    python scripts/bench/run_matrix.py --hardware spark --model Nanbeige/Nanbeige4.3-33B \
        --revision <sha> --head runs/release/v0 --prompts-dir data/bench \
        --config configs/bench/spark-m4.yaml --out runs/bench/spark-m4.jsonl

For each method (baseline, eagle3 at each k or a per-batch-size schedule, optional DFlash2)
it starts one `vllm serve`, runs one short warm-up pass, then `vllm bench serve` for every
dataset and batch size, `repeats` times, and appends the median record (min and max kept)
with full run metadata. Tables are made later from the log with `sh-make-tables`.

Spark safety: before each server start it waits for MemAvailable >= --min-mem-gib, and a
guard thread stops our own server (its whole process group) if MemAvailable falls under
--mem-floor-gib. `--skip-done` resumes after an interruption without redoing finished
cells. `--dry-run` prints every command and a wall-time estimate without touching the GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import yaml

from speed_heads.bench.estimate import estimate_plan, fmt_hours
from speed_heads.bench.hostmem import MemoryGuard, stop_process_group, wait_for_memory
from speed_heads.bench.vllm_cli import (
    aggregate_repeats,
    bench_command,
    check_record,
    normalize_result,
    serve_command,
    speculative_config,
)
from speed_heads.runlog import RunMeta, append_jsonl, package_versions, read_jsonl


def wait_healthy(port: int, proc: subprocess.Popen, timeout_s: int = 1800) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm serve exited with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        time.sleep(5)
    raise TimeoutError("vllm serve did not become healthy")


def tokenize_mismatches(rows: list[dict], tokenize) -> list[str]:
    """Ids of rows whose text the server tokenizes differently from `prompt_token_ids`.

    `tokenize(text)` returns the server's ids for the text with add_special_tokens=false,
    which is how vllm_cli.bench_command sends every prompt.
    """
    bad = []
    for r in rows:
        if "prompt_token_ids" not in r:
            raise ValueError(f"{r.get('id')}: no prompt_token_ids; re-run prepare_prompts.py")
        if tokenize(r["prompt"]) != list(r["prompt_token_ids"]):
            bad.append(r["id"])
    return bad


def check_server_tokenization(port: int, model: str, prompts_dir: str, datasets, n: int = 3):
    def tokenize(text: str) -> list[int]:
        body = json.dumps({"model": model, "prompt": text, "add_special_tokens": False})
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/tokenize",
            data=body.encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())["tokens"]

    for ds_name in datasets:
        rows = read_jsonl(Path(prompts_dir) / f"{ds_name}.jsonl")[:n]
        bad = tokenize_mismatches(rows, tokenize)
        if bad:
            raise RuntimeError(
                f"server tokenizes {ds_name} prompts {bad} differently from the chat template "
                "(double BOS or tokenizer drift); fix before benchmarking"
            )


def resolve_picks(methods: list[dict], pick: dict | None) -> list[dict]:
    """Fill `from_pick` placeholders from an M3 pick file (scripts/bench/pick_k.py).

    `num_speculative_tokens: from_pick` takes the best single k; `schedule: from_pick` takes
    the per-batch-size schedule, and is dropped when it uses one k everywhere (it would
    repeat the single-k run).
    """
    out = []
    for m in methods:
        m = dict(m)
        needs = [key for key in ("num_speculative_tokens", "schedule") if m.get(key) == "from_pick"]
        if needs and pick is None:
            raise ValueError(f"method {m} needs --pick (the M3 pick file)")
        if "num_speculative_tokens" in needs:
            m["num_speculative_tokens"] = [int(pick["best_single_k"])]
        if "schedule" in needs:
            sched = [list(map(int, row)) for row in pick["schedule"]]
            if len({row[2] for row in sched}) == 1:
                print(f"[pick] schedule {sched} uses one k; skipping {m.get('label', 'sched')}")
                continue
            m["schedule"] = sched
        out.append(m)
    return out


def expand_methods(methods: list[dict], head: str | None) -> list[tuple[dict, int | None, str]]:
    """(method, k, label) for every server to start, in config order."""
    out: list[tuple[dict, int | None, str]] = []
    for m in methods:
        name = m["method"]
        if name == "baseline":
            out.append((m, None, m.get("label", "baseline")))
        elif name == "eagle3":
            if head is None:
                continue
            m = {**m, "model": head}
            if m.get("schedule") is not None:
                k = max(int(row[2]) for row in m["schedule"])
                out.append((m, k, m.get("label", "eagle3-sched")))
                continue
            for k in m["num_speculative_tokens"]:
                out.append((m, int(k), m.get("label", f"eagle3-k{k}")))
        else:
            k = m.get("num_speculative_tokens")
            label = m.get("label", name if k is None else f"{name}-k{k}")
            out.append(({**m, "model": m["hf_id"]}, k, label))
    return out


def num_prompts_for(ds: dict, batch_size: int) -> int:
    """Prompts per run: `n_by_batch[b]` if set (Spark budgets), else `n`."""
    by_batch = {int(k): int(v) for k, v in (ds.get("n_by_batch") or {}).items()}
    return by_batch.get(batch_size, int(ds["n"]))


def cell_key(
    hardware: str, label: str, dataset: str, batch_size: int, num_prompts: int, output_len: int
) -> tuple:
    return (hardware, label, dataset, int(batch_size), int(num_prompts), int(output_len))


def done_cells(records: list[dict]) -> set[tuple]:
    return {
        cell_key(
            r["hardware"],
            r.get("method_label") or r["method"],
            r["dataset"],
            r["batch_size"],
            r["num_prompts"],
            r["output_len"],
        )
        for r in records
        if r.get("all_completed", True)
    }


def plan_cells(
    cfg: dict,
    methods: list[tuple[dict, int | None, str]],
    hardware: str,
    only: list[str] | None,
    done: set[tuple],
) -> list[dict]:
    plan = []
    for method, k, label in methods:
        if only and label not in only:
            continue
        for ds_name, ds in cfg["datasets"].items():
            for b in cfg["batch_sizes"]:
                n = num_prompts_for(ds, b)
                key = cell_key(hardware, label, ds_name, b, n, ds["max_tokens"])
                if key in done:
                    continue
                plan.append(
                    dict(
                        label=label,
                        method=method,
                        k=k,
                        speculative=method["method"] != "baseline",
                        dataset=ds_name,
                        batch_size=b,
                        num_prompts=n,
                        output_len=ds["max_tokens"],
                        repeats=cfg["repeats"],
                    )
                )
    return plan


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--hardware", required=True)
    # For hardware with precision fp8, pass the FP8 checkpoint (fp8_hf_id in the model config)
    # as --model; the model id is part of the record, so mixed runs cannot be compared.
    p.add_argument("--model", required=True)
    p.add_argument("--revision", default=None)
    p.add_argument("--head", default=None, help="EAGLE-3 head dir (an exported release dir)")
    p.add_argument("--config", default="configs/bench/matrix.yaml")
    p.add_argument("--pick", default=None, help="M3 pick file for `from_pick` entries")
    p.add_argument("--prompts-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--raw-dir", default="runs/bench_raw")
    p.add_argument("--port", type=int, default=8100)
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--only", nargs="*", help="limit to these method labels")
    p.add_argument("--exclude", nargs="*", default=[], help="skip these method labels")
    p.add_argument("--repeats", type=int, default=None, help="override the config's repeats")
    p.add_argument("--skip-done", action="store_true", help="skip cells already in --out")
    p.add_argument("--dry-run", action="store_true", help="print commands and an estimate")
    p.add_argument(
        "--min-mem-gib",
        type=float,
        default=95.0,
        help="wait for this much MemAvailable before starting a server",
    )
    p.add_argument("--mem-wait-min", type=float, default=60.0)
    p.add_argument(
        "--mem-floor-gib",
        type=float,
        default=8.0,
        help="stop our server if MemAvailable drops below this",
    )
    args = p.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.repeats is not None:
        cfg["repeats"] = args.repeats
    hw = cfg["hardware"][args.hardware]
    if hw["gpu_memory_utilization"] > 0.70 and args.hardware == "spark":
        sys.exit("spark gpu_memory_utilization must be <= 0.70 (shared unified memory)")
    pick = json.loads(Path(args.pick).read_text()) if args.pick else None
    if args.head and Path(args.head).exists():
        args.head = str(Path(args.head).resolve())  # vLLM gets an absolute local path
    methods = [
        m
        for m in expand_methods(resolve_picks(cfg["methods"], pick), args.head)
        if m[2] not in args.exclude
    ]
    out_path = Path(args.out)
    done = done_cells(read_jsonl(out_path)) if args.skip_done and out_path.exists() else set()
    plan = plan_cells(cfg, methods, args.hardware, args.only, done)
    max_batch = max(cfg["batch_sizes"])
    warm = {
        "requests": cfg.get("warmup_requests", 0),
        "output_len": cfg.get("warmup_output_len", 128),
        "batch_size": max_batch,
    }
    items, total = estimate_plan(plan, cfg.get("estimate"), warm)
    print(
        f"[plan] {len(plan)} cells on {len({c['label'] for c in plan})} servers, "
        f"estimated {fmt_hours(total)} (config `estimate:` block; replace with measured "
        f"tok/s)",
        flush=True,
    )
    for it in items:
        print(
            f"  {it.label:14s} {it.dataset:9s} b={it.batch_size:<3d} n={it.num_prompts:<4d} "
            f"x{it.repeats} ~{fmt_hours(it.seconds)}"
        )
    if not plan:
        return

    Path(args.raw_dir).mkdir(parents=True, exist_ok=True)
    vllm_version = package_versions(("vllm",)).get("vllm")
    for method, k, label in methods:
        cells = [c for c in plan if c["label"] == label]
        if not cells:
            continue
        spec = speculative_config(method, k)
        cmd = serve_command(
            args.model,
            port=args.port,
            spec=spec,
            gpu_memory_utilization=hw["gpu_memory_utilization"],
            max_model_len=args.max_model_len,
            max_num_seqs=max_batch,
            seed=cfg["seed"],
            revision=args.revision,
        )
        print(f"[{label}] serve: {' '.join(cmd)}", flush=True)
        if args.dry_run:
            for c in cells:
                print(f"[{label}] bench {c['dataset']} b={c['batch_size']} n={c['num_prompts']}")
            continue
        wait_for_memory(args.min_mem_gib, timeout_s=args.mem_wait_min * 60)
        log_path = Path(args.raw_dir) / f"{args.hardware}-{label}.serve.log"
        with log_path.open("a") as log:
            proc = subprocess.Popen(
                cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                with MemoryGuard(proc, args.mem_floor_gib) as guard:
                    try:
                        wait_healthy(args.port, proc)
                    except (RuntimeError, TimeoutError) as e:
                        if method.get("optional"):
                            print(f"[{label}] skipped, server did not start: {e} (see {log_path})")
                            continue
                        raise RuntimeError(f"{e} (see {log_path})") from e
                    check_server_tokenization(
                        args.port, args.model, args.prompts_dir, cfg["datasets"]
                    )
                    warmup(args, cfg, label, max_batch)
                    run_cells(args, cfg, hw, method, k, label, cmd, vllm_version, cells, guard)
            finally:
                stop_process_group(proc)


def warmup(args, cfg, label: str, max_batch: int) -> None:
    """One short warm-up pass per server, discarded; the measured runs then use none.

    `vllm bench serve --num-warmups N` repeats the first prompt at its full output length
    before every run: 8 x 1024 tokens at batch 1 is over half an hour on the Spark.
    """
    n = int(cfg.get("warmup_requests", 0))
    if n <= 0:
        return
    ds_name, ds = next(iter(cfg["datasets"].items()))
    cmd = bench_command(
        args.model,
        port=args.port,
        dataset_path=str(Path(args.prompts_dir) / f"{ds_name}.jsonl"),
        num_prompts=n,
        output_len=int(cfg.get("warmup_output_len", 128)),
        concurrency=max_batch,
        warmups=0,
        seed=cfg["seed"],
        result_dir=args.raw_dir,
        result_filename=f"{args.hardware}-{label}-warmup.json",
        label=f"{label}-warmup",
    )
    subprocess.run(cmd, check=True)


def run_cells(args, cfg, hw, method, k, label, cmd, vllm_version, cells, guard) -> None:
    for c in cells:
        ds_name, b, n = c["dataset"], c["batch_size"], c["num_prompts"]
        path = Path(args.prompts_dir) / f"{ds_name}.jsonl"
        prompt_sha = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        reps = []
        for rep in range(cfg["repeats"]):
            fname = f"{args.hardware}-{label}-{ds_name}-b{b}-n{n}-r{rep}.json"
            bcmd = bench_command(
                args.model,
                port=args.port,
                dataset_path=str(path),
                num_prompts=n,
                output_len=c["output_len"],
                concurrency=b,
                warmups=0,
                seed=cfg["seed"],
                result_dir=args.raw_dir,
                result_filename=fname,
                label=label,
            )
            subprocess.run(bcmd, check=True)
            if guard.tripped:
                raise RuntimeError(f"memory guard stopped the server: {guard.tripped}")
            raw = json.loads((Path(args.raw_dir) / fname).read_text())
            ctx = {
                "hardware": args.hardware,
                "precision": hw["precision"],
                "model": args.model,
                "revision": args.revision,
                "dataset": ds_name,
                "batch_size": b,
                "output_len": c["output_len"],
                "num_prompts": n,
                "prompt_set_sha": prompt_sha,
                "vllm_version": vllm_version,
                "method": method["method"],
                "method_label": label,
                "num_speculative_tokens": k,
                "spec_schedule": method.get("schedule"),
                "head": method.get("model") if method["method"] != "baseline" else None,
                "raw_file": fname,
            }
            rec = normalize_result(raw, ctx)
            check_record(rec, speculative=method["method"] != "baseline")
            reps.append(rec)
        rec = aggregate_repeats(reps)
        rec["meta"] = RunMeta(
            kind="bench",
            config={"matrix": cfg, "serve_cmd": cmd, "bench_cmd": bcmd},
            seed=cfg["seed"],
        ).to_dict()
        append_jsonl(args.out, rec)
        print(
            f"[{label}] {ds_name} b={b} n={n}: {rec['output_tok_s']:.2f} tok/s, "
            f"accept={rec.get('acceptance_length')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
