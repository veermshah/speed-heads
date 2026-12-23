"""Run metadata: every run records its seed, config, code version and environment.

Results tables are generated from these logs, never typed by hand, so each row
can be traced back to the exact config and commit that produced it.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import socket
import subprocess
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

TRACKED_PACKAGES = ("torch", "vllm", "transformers", "datasets", "speculators", "specforge")


def config_hash(config: dict[str, Any]) -> str:
    """Stable short hash of a config, independent of key order."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def git_sha(repo_dir: str | Path = ".") -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except (OSError, subprocess.CalledProcessError):
        # Unpacked source archives (e.g. on a rented pod) carry the sha in SH_GIT_SHA.
        return os.environ.get("SH_GIT_SHA", "unknown")


def package_versions(names: tuple[str, ...] = TRACKED_PACKAGES) -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def gpu_info() -> list[str]:
    """GPU names and driver from nvidia-smi, or an empty list on CPU-only hosts."""
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=20,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


def cuda_version() -> str | None:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return None
    return getattr(torch.version, "cuda", None)


@dataclass
class RunMeta:
    kind: str
    config: dict[str, Any]
    seed: int
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    git_sha: str = field(default_factory=git_sha)
    host: str = field(default_factory=socket.gethostname)
    machine: str = field(default_factory=platform.machine)
    python: str = field(default_factory=platform.python_version)
    packages: dict[str, str] = field(default_factory=package_versions)
    gpus: list[str] = field(default_factory=gpu_info)
    cuda: str | None = field(default_factory=cuda_version)

    @property
    def config_hash(self) -> str:
        return config_hash(self.config)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["config_hash"] = self.config_hash
        return d


def append_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True, default=str) + "\n")


def repair_jsonl(path: str | Path) -> int:
    """Cut a trailing partial line (left by a kill mid-write) so the file reads cleanly.

    Returns the number of bytes removed. Only the tail after the last newline is touched.
    """
    path = Path(path)
    if not path.exists():
        return 0
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return 0
    keep = data.rfind(b"\n") + 1
    with path.open("r+b") as f:
        f.truncate(keep)
    return len(data) - keep


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
