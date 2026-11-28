"""Run the benchmark matrix on one machine and append results to a JSONL log.

    python scripts/bench/run_matrix.py --hardware spark --model Nanbeige/Nanbeige4.3-33B \
        --head /data/heads/v0 --prompts-dir data/bench --out results/spark.jsonl

For each method (baseline, eagle3 at each k, optional DFlash2) it starts one `vllm serve`,
then runs `vllm bench serve` for every dataset and batch size, `repeats` times, and
appends the median record (min and max kept) with full run metadata. Tables are made
later from the log with `sh-make-tables`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
import urllib.request
from pathlib import Path

import yaml

from speed_heads.bench.vllm_cli import (
    aggregate_repeats,
    bench_command,
    check_record,
    normalize_result,
    serve_command,
    speculative_config,
)
from speed_heads.runlog import RunMeta, append_jsonl, package_versions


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


def expand_methods(methods: list[dict], head: str | None) -> list[tuple[dict, int | None]]:
    out: list[tuple[dict, int | None]] = []
    for m in methods:
        if m["method"] == "baseline":
            out.append((m, None))
        elif m["method"] == "eagle3":
            if head is None:
                continue
            for k in m["num_speculative_tokens"]:
                out.append(({**m, "model": head}, k))
        else:
            out.append(({**m, "model": m["hf_id"]}, m.get("num_speculative_tokens")))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--hardware", required=True)
    # For hardware with precision fp8, pass the FP8 checkpoint (fp8_hf_id in the model config)
    # as --model; the model id is part of the record, so mixed runs cannot be compared.
    p.add_argument("--model", required=True)
    p.add_argument("--revision", default=None)
    p.add_argument("--head", default=None, help="EAGLE-3 head path or HF id")
    p.add_argument("--config", default="configs/bench/matrix.yaml")
    p.add_argument("--prompts-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--raw-dir", default="runs/bench_raw")
    p.add_argument("--port", type=int, default=8100)
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--only", nargs="*", help="limit to these method labels")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    Path(args.raw_dir).mkdir(parents=True, exist_ok=True)
    hw = cfg["hardware"][args.hardware]
    max_batch = max(cfg["batch_sizes"])
    vllm_version = package_versions(("vllm",)).get("vllm")
    for method, k in expand_methods(cfg["methods"], args.head):
        label = method["method"] if k is None else f"{method['method']}-k{k}"
        if args.only and label not in args.only:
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
        print(f"[{label}] starting: {' '.join(cmd)}", flush=True)
        log_path = Path(args.raw_dir) / f"{args.hardware}-{label}.serve.log"
        with log_path.open("w") as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            try:
                try:
                    wait_healthy(args.port, proc)
                except (RuntimeError, TimeoutError) as e:
                    if method.get("optional"):
                        print(f"[{label}] skipped, server did not start: {e} (see {log_path})")
                        continue
                    raise
                run_method(args, cfg, hw, method, k, label, cmd, vllm_version)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    proc.kill()


def run_method(args, cfg, hw, method, k, label, cmd, vllm_version) -> None:
    for ds_name, ds in cfg["datasets"].items():
        path = Path(args.prompts_dir) / f"{ds_name}.jsonl"
        prompt_sha = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        for b in cfg["batch_sizes"]:
            reps = []
            for rep in range(cfg["repeats"]):
                fname = f"{args.hardware}-{label}-{ds_name}-b{b}-r{rep}.json"
                bcmd = bench_command(
                    args.model,
                    port=args.port,
                    dataset_path=str(path),
                    num_prompts=ds["n"],
                    output_len=ds["max_tokens"],
                    concurrency=b,
                    warmups=cfg["warmup_requests"],
                    seed=cfg["seed"],
                    result_dir=args.raw_dir,
                    result_filename=fname,
                    label=label,
                )
                subprocess.run(bcmd, check=True)
                raw = json.loads((Path(args.raw_dir) / fname).read_text())
                ctx = {
                    "hardware": args.hardware,
                    "precision": hw["precision"],
                    "model": args.model,
                    "revision": args.revision,
                    "dataset": ds_name,
                    "batch_size": b,
                    "output_len": ds["max_tokens"],
                    "num_prompts": ds["n"],
                    "prompt_set_sha": prompt_sha,
                    "vllm_version": vllm_version,
                    "method": method["method"],
                    "num_speculative_tokens": k,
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
                f"[{label}] {ds_name} b={b}: {rec['output_tok_s']:.1f} tok/s, "
                f"accept={rec.get('acceptance_length')}",
                flush=True,
            )


if __name__ == "__main__":
    main()
