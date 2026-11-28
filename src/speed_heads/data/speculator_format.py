"""Convert regenerated conversations into speculators' token-level training format.

speculators `prepare-data` accepts rows that already contain `input_ids` and `loss_mask`
and then skips chat-template rendering. We use that path so training sees exactly the
tokens the target saw and produced: one row per assistant turn, the rendered context with
loss 0 followed by the generated tokens with loss 1.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any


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
