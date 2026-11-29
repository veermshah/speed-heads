"""Stage what a rented GPU pod needs in a private Hugging Face dataset repo (run on the Spark).

    export HF_TOKEN=...   # a write token you create on huggingface.co; never commit it
    python scripts/cloud/stage_inputs.py --repo veermshah/speed-heads-data

Uploads, under the repo:
  code/speed-heads-<sha>.tar.gz   git archive of HEAD (the pod has no GitHub access)
  code/LATEST                     the sha above
  code/bootstrap.sh               scripts/cloud/h200_bootstrap.sh
  prompts/mix-v0.jsonl (+ .manifest.json)
The repo is created private if it doesn't exist. Nothing is deleted.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repo", default="veermshah/speed-heads-data")
    p.add_argument("--prompts", default="data/prompts/mix-v0.jsonl")
    args = p.parse_args()

    if not os.environ.get("HF_TOKEN"):
        sys.exit("Set HF_TOKEN (a write token) first.")
    if subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout:
        sys.exit("Commit or stash local changes first, so the archive matches a commit.")
    prompts = Path(args.prompts)
    manifest = prompts.with_suffix(".manifest.json")
    for f in (prompts, manifest):
        if not f.exists():
            sys.exit(f"missing {f}")

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
    if not api.repo_info(args.repo, repo_type="dataset").private:
        sys.exit(f"{args.repo} exists and is public; refusing to upload to it.")

    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    sha = sha.strip()
    with tempfile.TemporaryDirectory() as tmp:
        tar = Path(tmp) / f"speed-heads-{sha}.tar.gz"
        subprocess.run(["git", "archive", "--format=tar.gz", "-o", str(tar), "HEAD"], check=True)
        latest = Path(tmp) / "LATEST"
        latest.write_text(sha + "\n")
        uploads = [
            (tar, f"code/{tar.name}"),
            (latest, "code/LATEST"),
            (Path("scripts/cloud/h200_bootstrap.sh"), "code/bootstrap.sh"),
            (prompts, f"prompts/{prompts.name}"),
            (manifest, f"prompts/{manifest.name}"),
        ]
        for local, remote in uploads:
            print(f"uploading {local} -> {args.repo}:{remote}", flush=True)
            api.upload_file(
                path_or_fileobj=str(local),
                path_in_repo=remote,
                repo_id=args.repo,
                repo_type="dataset",
                commit_message=f"stage {remote} @ {sha[:7]}",
            )
    print(f"staged code {sha[:7]} and {prompts.name} in {args.repo} (private)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
