"""Host memory checks for the DGX Spark, whose 121 GiB is unified CPU+GPU memory shared with
other containers. A 33B BF16 target needs ~66 GB plus KV cache, so benchmarks start only
when MemAvailable is high enough and stop their own server if it falls too low (the kernel
OOM killer otherwise picks a victim, possibly someone else's process).
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

GIB = 1024**3


def parse_meminfo(text: str) -> dict[str, int]:
    """/proc/meminfo as bytes per field."""
    out = {}
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        parts = rest.split()
        if not parts:
            continue
        value = int(parts[0])
        if len(parts) > 1 and parts[1].lower() == "kb":
            value *= 1024
        out[name.strip()] = value
    return out


def mem_available_gib(path: str = "/proc/meminfo") -> float:
    return parse_meminfo(Path(path).read_text())["MemAvailable"] / GIB


def wait_for_memory(
    min_gib: float,
    *,
    timeout_s: float = 3600,
    poll_s: float = 60,
    read=mem_available_gib,
    sleep=time.sleep,
    log=print,
) -> float:
    """Block until MemAvailable >= min_gib; raise TimeoutError after timeout_s."""
    waited = 0.0
    while True:
        avail = read()
        if avail >= min_gib:
            return avail
        if waited >= timeout_s:
            raise TimeoutError(
                f"MemAvailable {avail:.1f} GiB < {min_gib} GiB for {timeout_s / 60:.0f} min"
            )
        log(f"MemAvailable {avail:.1f} GiB < {min_gib} GiB; waiting")
        sleep(poll_s)
        waited += poll_s


class MemoryGuard:
    """Background thread: SIGTERM our server's process group if MemAvailable < floor_gib."""

    def __init__(
        self, proc: subprocess.Popen, floor_gib: float, poll_s: float = 5.0, read=mem_available_gib
    ):
        self.proc, self.floor_gib, self.poll_s, self.read = proc, floor_gib, poll_s, read
        self.tripped: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> MemoryGuard:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=10)

    def _run(self) -> None:
        while not self._stop.wait(self.poll_s):
            avail = self.read()
            if avail < self.floor_gib:
                self.tripped = f"MemAvailable {avail:.1f} GiB < floor {self.floor_gib} GiB"
                stop_process_group(self.proc)
                return


def stop_process_group(proc: subprocess.Popen, grace_s: float = 120) -> None:
    """Stop a server started with start_new_session=True, children included."""
    if proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return
    os.killpg(pgid, signal.SIGTERM)
    deadline = time.time() + grace_s
    # Wait for the whole group (vLLM's EngineCore child holds the GPU memory), not just
    # the API server process.
    while time.time() < deadline and _group_alive(pgid):
        proc.poll()
        time.sleep(1)
    if _group_alive(pgid):
        os.killpg(pgid, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=60)


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
