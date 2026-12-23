"""Check a speculators EAGLE-3 checkpoint against vLLM 0.34.0's loader and export a release
dir without optimizer state (CPU only, no torch).

    # newest checkpoint of the run, checked, copied to runs/release/v0-armA
    python scripts/bench/export_head.py --run-dir runs/train/v0-armA --out runs/release/v0-armA

    # check only (any dir with config.json + model.safetensors)
    python scripts/bench/export_head.py --checkpoint runs/train/smoke-armA/0 --check-only

Exits non-zero, and exports nothing, if a check fails. See speed_heads.bench.head_release
for what is checked and why.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from speed_heads.bench.head_release import check_head, export_release, latest_checkpoint


def target_config_path(model_cfg: dict) -> Path:
    """The target's config.json in the local HF cache, at the pinned revision."""
    import os

    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    repo = "models--" + model_cfg["hf_id"].replace("/", "--")
    path = hf_home / "hub" / repo / "snapshots" / model_cfg["revision"] / "config.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} (source env/spark.env.sh so HF_HOME points at .hf)")
    return path


def main() -> None:
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", help="one checkpoint dir")
    src.add_argument("--run-dir", help="a speculators run dir; uses its newest checkpoint")
    p.add_argument("--out", help="release dir to create (must not exist or be empty)")
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--model-config", default="configs/models/nanbeige4.3-33b.yaml")
    p.add_argument("--train-config", default="configs/train/eagle3_v0.yaml")
    p.add_argument("--target-config", default=None, help="target config.json (default: HF cache)")
    p.add_argument("--link", action="store_true", help="hardlink weights instead of copying")
    args = p.parse_args()

    ckpt = Path(args.checkpoint) if args.checkpoint else latest_checkpoint(args.run_dir)
    mcfg = yaml.safe_load(Path(args.model_config).read_text())
    tcfg = yaml.safe_load(Path(args.train_config).read_text())
    aux = tcfg.get("target_layer_ids") or tcfg.get("eagle_aux_hidden_state_layer_ids")
    target = Path(args.target_config) if args.target_config else target_config_path(mcfg)
    report = check_head(ckpt, target, expected_aux_layers=aux)
    print(f"checkpoint: {ckpt}")
    print(json.dumps({k: v for k, v in report.to_dict().items() if k != "tensors"}, indent=2))
    if not report.ok:
        sys.exit("checks failed; nothing exported")
    if args.check_only:
        return
    if not args.out:
        p.error("--out is required unless --check-only")
    manifest = export_release(ckpt, args.out, link=args.link)
    print(f"exported to {args.out}: {sorted(manifest['files'])}; left out {manifest['excluded']}")


if __name__ == "__main__":
    main()
