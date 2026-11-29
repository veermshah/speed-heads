"""Convert regenerated conversations into speculators' token-level training format.

speculators `prepare-data` accepts rows that already contain `input_ids` and `loss_mask`
and then skips chat-template rendering. We use that path so training sees exactly the
tokens the target saw and produced: one row per assistant turn, the rendered context with
loss 0 followed by the generated tokens with loss 1.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator
from typing import Any

# Hidden states stored per token by speculators offline generation: 3 tapped layers plus the
# final layer, hidden size 7168, bf16 (docs/research/eagle3-recipe.md, section 4b).
BYTES_PER_TOKEN_NANBEIGE = 4 * 7168 * 2


def turn_rows(
    record: dict[str, Any], seq_length: int, min_valid_tokens: int = 16
) -> Iterator[dict[str, Any]]:
    for t, turn in enumerate(record["turns"]):
        prompt = list(turn["input_token_ids"])
        output = list(turn["output_token_ids"])
        if len(prompt) >= seq_length - min_valid_tokens:
            continue  # context alone fills the window; nothing useful to learn
        output = output[: seq_length - len(prompt)]
        if len(output) < min_valid_tokens:
            continue
        yield {
            "id": f"{record['id']}-t{t}",
            "input_ids": prompt + output,
            "loss_mask": [0] * len(prompt) + [1] * len(output),
            "source": record.get("source"),
            "domain": record.get("domain"),
            "thinking": record.get("thinking"),
            "truncated": len(output) < len(turn["output_token_ids"]),
        }


def to_speculator_rows(
    records: Iterable[dict[str, Any]], seq_length: int, min_valid_tokens: int = 16
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    stats = {"records": 0, "turns": 0, "rows": 0, "truncated": 0, "trainable_tokens": 0}
    for rec in records:
        stats["records"] += 1
        stats["turns"] += len(rec["turns"])
        for row in turn_rows(rec, seq_length, min_valid_tokens):
            rows.append(row)
            stats["truncated"] += int(row["truncated"])
            stats["trainable_tokens"] += sum(row["loss_mask"])
    stats["rows"] = len(rows)
    return rows, stats


def within_token_budget(
    rows: list[dict[str, Any]], max_total_tokens: int, seed: int = 0
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Seeded subset of rows whose total length (every position gets hidden states, prompt
    included) fits the budget. Order is by sha256(seed, row id), so it does not depend on
    the order rows were generated in, and a larger budget is a superset of a smaller one.
    """

    def key(r: dict[str, Any]) -> str:
        return hashlib.sha256(f"{seed}:{r['id']}".encode()).hexdigest()

    kept: list[dict[str, Any]] = []
    total = 0
    by_domain: dict[str, int] = {}
    for r in sorted(rows, key=key):
        n = len(r["input_ids"])
        if total + n > max_total_tokens:
            break  # a prefix of the seeded order, so budgets nest
        kept.append(r)
        total += n
        d = r.get("domain") or "unknown"
        by_domain[d] = by_domain.get(d, 0) + n
    return kept, {
        "kept_rows": len(kept),
        "dropped_rows": len(rows) - len(kept),
        "total_tokens": total,
        "tokens_by_domain": dict(sorted(by_domain.items())),
        "est_hidden_state_bytes": total * BYTES_PER_TOKEN_NANBEIGE,
    }
