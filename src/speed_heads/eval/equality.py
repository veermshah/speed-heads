"""Greedy output equality between a baseline run and a speculative-decoding run.

Each run is a JSONL file with one record per prompt:
    {"id": str, "token_ids": [int, ...], "top2_gap": [float, ...] | null}

`top2_gap[i]` is the baseline's logprob gap between its top-1 and top-2 tokens at
output position i. With exact arithmetic, greedy speculative decoding reproduces the
baseline token for token. In bf16 the verification pass runs different kernel shapes
than plain decoding, so a position where the top two tokens are nearly tied can flip.
We report such flips separately as `near_tie`, but the headline number is the strict
exact-match rate and every mismatch is listed.

Choosing `tie_eps`: bf16 logits around 16 to 32 are spaced 0.125 apart, so kernel-level
differences flip tokens whose gap is one or two of those steps. The default 0.25 is a
starting point; calibrate it from the baseline batch-1 vs batch-16 noise-floor run.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Mismatch:
    id: str
    position: int
    baseline_token: int | None
    candidate_token: int | None
    baseline_len: int
    candidate_len: int
    top2_gap: float | None
    near_tie: bool


@dataclass
class EqualityReport:
    total: int = 0
    exact: int = 0
    missing_in_candidate: list[str] = field(default_factory=list)
    extra_in_candidate: list[str] = field(default_factory=list)
    mismatches: list[Mismatch] = field(default_factory=list)
    tie_eps: float = 0.0

    @property
    def exact_rate(self) -> float:
        return self.exact / self.total if self.total else 0.0

    @property
    def near_tie_mismatches(self) -> int:
        return sum(m.near_tie for m in self.mismatches)

    @property
    def passed(self) -> bool:
        return (
            self.total > 0
            and self.exact == self.total
            and not self.missing_in_candidate
            and not self.extra_in_candidate
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "exact": self.exact,
            "exact_rate": self.exact_rate,
            "passed": self.passed,
            "near_tie_mismatches": self.near_tie_mismatches,
            "tie_eps": self.tie_eps,
            "mismatch_gaps": sorted(m.top2_gap for m in self.mismatches if m.top2_gap is not None),
            "missing_in_candidate": self.missing_in_candidate,
            "extra_in_candidate": self.extra_in_candidate,
            "mismatches": [asdict(m) for m in self.mismatches],
        }


def first_divergence(a: list[int], b: list[int]) -> int | None:
    """Index of the first differing token, len of the shorter on a prefix, or None if equal."""
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    if len(a) != len(b):
        return min(len(a), len(b))
    return None


DEFAULT_TIE_EPS = 0.25


def compare_runs(
    baseline: list[dict[str, Any]],
    candidate: list[dict[str, Any]],
    tie_eps: float = DEFAULT_TIE_EPS,
) -> EqualityReport:
    base = {r["id"]: r for r in baseline}
    cand = {r["id"]: r for r in candidate}
    if len(base) != len(baseline):
        raise ValueError("duplicate ids in baseline run")
    if len(cand) != len(candidate):
        raise ValueError("duplicate ids in candidate run")

    report = EqualityReport(tie_eps=tie_eps)
    report.missing_in_candidate = sorted(set(base) - set(cand))
    report.extra_in_candidate = sorted(set(cand) - set(base))
    for rid in sorted(set(base) & set(cand)):
        report.total += 1
        a, b = base[rid]["token_ids"], cand[rid]["token_ids"]
        pos = first_divergence(a, b)
        if pos is None:
            report.exact += 1
            continue
        gaps = base[rid].get("top2_gap") or []
        gap = gaps[pos] if pos < len(gaps) else None
        report.mismatches.append(
            Mismatch(
                id=rid,
                position=pos,
                baseline_token=a[pos] if pos < len(a) else None,
                candidate_token=b[pos] if pos < len(b) else None,
                baseline_len=len(a),
                candidate_len=len(b),
                top2_gap=gap,
                near_tie=gap is not None and gap < tie_eps,
            )
        )
    return report
