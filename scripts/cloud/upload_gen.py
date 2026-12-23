"""Upload a generation run's folder to the private dataset repo (run on the GPU machine).

Only complete JSONL lines are uploaded, so it is safe to call while generation is still
writing. --pull-if-missing does the reverse before a run starts on a fresh disk: it fetches
the last uploaded rows so generation resumes instead of starting over.

    python scripts/cloud/upload_gen.py --dir /workspace/out/v0 \\
        --repo veermshah/speed-heads-data --run v0
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path


def complete_lines_copy(src: Path, dst: Path) -> int:
    data = src.read_bytes()
    keep = data[: data.rfind(b"\n") + 1]
    dst.write_bytes(keep)
    return keep.count(b"\n")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dir", required=True)
    p.add_argument("--repo", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--message", default="")
    p.add_argument("--pull-if-missing", action="store_true")
    args = p.parse_args()

    from huggingface_hub import HfApi, hf_hub_download

    folder = Path(args.dir)
    folder.mkdir(parents=True, exist_ok=True)
    gen = folder / "mix-v0-gen.jsonl"

    if args.pull_if_missing:
        if gen.exists():
            print(f"{gen} exists; resuming from it")
            return 0
        try:
            got = hf_hub_download(
                args.repo, f"gen/{args.run}/{gen.name}", repo_type="dataset", local_dir=folder
            )
        except Exception as e:  # nothing uploaded yet
            print(f"no earlier upload to resume from ({type(e).__name__})")
            return 0
        src = Path(got)
        if src.resolve() != gen.resolve():
            shutil.copyfile(src, gen)
        print(f"resuming from {sum(1 for _ in gen.open())} rows uploaded earlier")
        return 0

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        rows = 0
        for f in folder.iterdir():
            if f.is_file() and f.suffix == ".jsonl":
                rows = complete_lines_copy(f, stage / f.name)
            elif f.is_file():
                shutil.copyfile(f, stage / f.name)
        HfApi().upload_folder(
            folder_path=str(stage),
            path_in_repo=f"gen/{args.run}",
            repo_id=args.repo,
            repo_type="dataset",
            commit_message=f"{args.run}: {rows} rows {args.message}".strip(),
        )
    print(f"uploaded {rows} rows to {args.repo} gen/{args.run}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
