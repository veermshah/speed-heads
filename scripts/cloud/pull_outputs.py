"""Download a pod's generations from the private dataset repo (run on the Spark).

    export HF_TOKEN=...
    python scripts/cloud/pull_outputs.py --repo veermshah/speed-heads-data --run v0
Files land in data/gen/ (git-ignored).
"""

from __future__ import annotations

import argparse
import os
import sys


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repo", default="veermshah/speed-heads-data")
    p.add_argument("--run", default="v0")
    p.add_argument("--out", default="data/gen")
    args = p.parse_args()
    if not os.environ.get("HF_TOKEN"):
        sys.exit("Set HF_TOKEN first.")

    from huggingface_hub import snapshot_download

    path = snapshot_download(
        args.repo,
        repo_type="dataset",
        allow_patterns=[f"gen/{args.run}/*"],
        local_dir=args.out + "/_pull",
    )
    print(f"downloaded gen/{args.run} to {path}/gen/{args.run}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
