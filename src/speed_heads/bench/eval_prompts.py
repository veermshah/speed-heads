"""Benchmark prompt sets, rendered with the target's chat template ahead of time.

Rendering once and sending raw text to /v1/completions means every method (baseline,
EAGLE-3 at each k, DFlash2) gets byte-identical inputs, thinking setting included.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Mapping
from typing import Any

# render(messages, enable_thinking) -> prompt text; wraps tokenizer.apply_chat_template.
Render = Callable[[list[dict[str, str]], bool], str]

HUMANEVAL_INSTRUCTION = (
    "Complete the following Python function. Return the full function in a Python code block.\n\n"
    "```python\n{prompt}```"
)


def mtbench_items(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        turns = row["prompt"]
        out.append(
            {"id": f"mtbench-{row['prompt_id']}", "user": turns[0], "category": row.get("category")}
        )
    return out


def humaneval_items(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "id": f"humaneval-{row['task_id']}",
            "user": HUMANEVAL_INSTRUCTION.format(prompt=row["prompt"]),
        }
        for row in rows
    ]


def gsm8k_items(rows: Iterable[Mapping[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    rows = list(rows)
    idx = sorted(random.Random(seed).sample(range(len(rows)), min(n, len(rows))))
    return [{"id": f"gsm8k-{i}", "user": rows[i]["question"]} for i in idx]


def render_items(
    items: list[dict[str, Any]], render: Render, enable_thinking: bool, output_len: int
) -> list[dict[str, Any]]:
    """JSONL rows for `vllm bench serve --dataset-name custom --skip-chat-template`."""
    ids = [it["id"] for it in items]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate prompt ids")
    return [
        {
            "id": it["id"],
            "prompt": render([{"role": "user", "content": it["user"]}], enable_thinking),
            "output_tokens": output_len,
        }
        for it in items
    ]
