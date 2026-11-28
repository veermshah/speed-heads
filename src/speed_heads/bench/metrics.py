"""Speculative-decoding counters from vLLM's Prometheus /metrics endpoint.

We snapshot the counters before and after a benchmark and use the difference, so a
warm-up run or an earlier benchmark on the same server does not leak into the result.

Mean acceptance length (tokens emitted per target forward pass, counting the bonus
token) is 1 + accepted_tokens / drafts. Counter names are configurable because they
have changed across vLLM versions; the defaults match the V1 engine and are checked
against the pinned vLLM version in tests/test_bench_metrics.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

DEFAULT_NAMES = {
    "drafts": "vllm:spec_decode_num_drafts_total",
    "draft_tokens": "vllm:spec_decode_num_draft_tokens_total",
    "accepted_tokens": "vllm:spec_decode_num_accepted_tokens_total",
    "accepted_per_pos": "vllm:spec_decode_num_accepted_tokens_per_pos_total",
}

_LINE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(?P<labels>[^}]*)\})?\s+(?P<value>\S+)"
)
_LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')


def parse_prometheus(text: str) -> list[tuple[str, dict[str, str], float]]:
    samples = []
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line)
        if not m:
            continue
        labels = dict(_LABEL.findall(m.group("labels") or ""))
        try:
            value = float(m.group("value"))
        except ValueError:
            continue
        samples.append((m.group("name"), labels, value))
    return samples


@dataclass
class SpecSnapshot:
    drafts: float = 0.0
    draft_tokens: float = 0.0
    accepted_tokens: float = 0.0
    accepted_per_pos: dict[int, float] | None = None

    @classmethod
    def from_text(cls, text: str, names: dict[str, str] | None = None) -> SpecSnapshot:
        n = {**DEFAULT_NAMES, **(names or {})}
        snap = cls(accepted_per_pos={})
        for name, labels, value in parse_prometheus(text):
            # Sum across label sets such as model_name or engine index.
            if name == n["drafts"]:
                snap.drafts += value
            elif name == n["draft_tokens"]:
                snap.draft_tokens += value
            elif name == n["accepted_tokens"]:
                snap.accepted_tokens += value
            elif name == n["accepted_per_pos"] and "position" in labels:
                pos = int(labels["position"])
                snap.accepted_per_pos[pos] = snap.accepted_per_pos.get(pos, 0.0) + value
        return snap

    def __sub__(self, other: SpecSnapshot) -> SpecSnapshot:
        per_pos = None
        if self.accepted_per_pos is not None:
            prev = other.accepted_per_pos or {}
            per_pos = {k: v - prev.get(k, 0.0) for k, v in self.accepted_per_pos.items()}
        return SpecSnapshot(
            drafts=self.drafts - other.drafts,
            draft_tokens=self.draft_tokens - other.draft_tokens,
            accepted_tokens=self.accepted_tokens - other.accepted_tokens,
            accepted_per_pos=per_pos,
        )

    def summary(self) -> dict[str, Any]:
        if self.drafts <= 0:
            return {"drafts": 0, "acceptance_length": None, "draft_acceptance_rate": None}
        per_pos = None
        if self.accepted_per_pos:
            per_pos = [
                self.accepted_per_pos[k] / self.drafts for k in sorted(self.accepted_per_pos)
            ]
        return {
            "drafts": self.drafts,
            "acceptance_length": 1.0 + self.accepted_tokens / self.drafts,
            "draft_acceptance_rate": (
                self.accepted_tokens / self.draft_tokens if self.draft_tokens else None
            ),
            "acceptance_rate_per_position": per_pos,
        }


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile, q in [0, 100]."""
    if not values:
        raise ValueError("no values")
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * q / 100.0
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)
