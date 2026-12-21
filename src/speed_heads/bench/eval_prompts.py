"""Benchmark prompt sets, rendered with the target's chat template ahead of time.

Rendering once and sending raw text to /v1/completions means every method (baseline,
EAGLE-3 at each k, DFlash2) gets byte-identical inputs, thinking setting included.

Nanbeige's BOS token is `<|im_start|>`, which its chat template also writes as the first
token, and its sentencepiece tokenizer adds a prefix space after a fresh BOS. So neither
"send the text and let the server add BOS" nor "strip the template's BOS text" gives the
template's ids. The only exact path is to send the full rendered text with
`add_special_tokens: false` (vllm_cli.bench_command does this) and, for offline runs, the
token ids themselves (`prompt_token_ids`, used by scripts/bench/dump_greedy.py).
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Mapping
from typing import Any

# render(messages, enable_thinking) -> prompt text, or (text, token ids); wraps
# tokenizer.apply_chat_template.
Render = Callable[[list[dict[str, str]], bool], "str | tuple[str, list[int]]"]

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
    rows = []
    for it in items:
        rendered = render([{"role": "user", "content": it["user"]}], enable_thinking)
        row: dict[str, Any] = {"id": it["id"]}
        if isinstance(rendered, tuple):
            row["prompt"], row["prompt_token_ids"] = rendered[0], list(rendered[1])
        else:
            row["prompt"] = rendered
        row["output_tokens"] = output_len
        rows.append(row)
    return rows


def as_token_ids(encoded: Any) -> list[int]:
    """Token ids from `apply_chat_template(tokenize=True)` in any transformers version.

    transformers 5.x returns a BatchEncoding (a mapping) by default, and `list()` of it
    gives its keys, ['input_ids', 'attention_mask'], not ids.
    """
    if isinstance(encoded, Mapping):
        encoded = encoded["input_ids"]
    ids = list(encoded)
    if ids and isinstance(ids[0], list):  # batched form for a single conversation
        if len(ids) != 1:
            raise ValueError("expected one conversation")
        ids = ids[0]
    if not all(isinstance(i, int) for i in ids):
        raise TypeError(f"not token ids: {ids[:4]!r}")
    return ids


def checked_prompt(
    text: str, encode_plain: Callable[[str], list[int]], reference: list[int]
) -> tuple[str, list[int]]:
    """(text, ids) for a prompt sent with add_special_tokens=false.

    `encode_plain` must tokenize without adding special tokens. Raises if the text does
    not round-trip to the chat template's own ids.
    """
    if encode_plain(text) != list(reference):
        raise ValueError("rendered prompt does not tokenize to the chat-template token ids")
    return text, list(reference)


def text_matching_ids(
    text: str, bos_token: str | None, encode: Callable[[str], list[int]], reference: list[int]
) -> str:
    """Return prompt text that the server will tokenize to exactly `reference`.

    /v1/completions tokenizes with special tokens added, so a template that already writes
    the BOS token would get a second one. If that happens, drop the template's BOS text.
    Does not work for sentencepiece tokenizers that add a prefix space after BOS
    (Nanbeige); use `checked_prompt` with add_special_tokens=false for those.
    """
    if encode(text) == reference:
        return text
    if bos_token and text.startswith(bos_token):
        stripped = text[len(bos_token) :]
        if encode(stripped) == reference:
            return stripped
    raise ValueError("rendered prompt does not tokenize to the chat-template token ids")
