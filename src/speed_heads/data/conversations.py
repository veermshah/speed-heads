"""Turn sampled prompts into chat-template inputs for response regeneration.

The target writes every assistant turn. For multi-turn (replay) prompts we generate turn
1, append it, then generate turn 2 on top, and so on. We store the exact rendered input
and the generated token ids of each turn, so training sees precisely what the target
produced instead of a re-rendered approximation (chat templates can drop earlier
reasoning blocks, which would change the token stream).
"""

from __future__ import annotations

import hashlib
from typing import Any

SAMPLING = {
    "chat": {"temperature": 0.6, "top_p": 0.95},
    "agentic": {"temperature": 1.0, "top_p": 0.95},
}


def thinking_for(record: dict[str, Any]) -> bool:
    mode = record.get("thinking", "on")
    if mode == "on":
        return True
    if mode == "off":
        return False
    # mixed: a stable 50/50 split by id
    return int(hashlib.sha256(record["id"].encode()).hexdigest(), 16) % 2 == 0


def sampling_for(record: dict[str, Any]) -> dict[str, float]:
    return SAMPLING["agentic"] if record.get("tools") else SAMPLING["chat"]


def request_seed(base_seed: int, record_id: str, turn: int) -> int:
    h = hashlib.sha256(f"{base_seed}:{record_id}:{turn}".encode()).hexdigest()
    return int(h[:8], 16)


def messages_for_turn(record: dict[str, Any], assistant_so_far: list[str]) -> list[dict[str, str]]:
    """Messages for generating assistant turn len(assistant_so_far)."""
    turn = len(assistant_so_far)
    users = record["user_turns"]
    if turn >= len(users):
        raise ValueError(f"{record['id']}: no user turn {turn}")
    msgs: list[dict[str, str]] = []
    if record.get("system"):
        msgs.append({"role": "system", "content": record["system"]})
    for i in range(turn):
        msgs.append({"role": "user", "content": users[i]})
        msgs.append({"role": "assistant", "content": assistant_so_far[i]})
    msgs.append({"role": "user", "content": users[turn]})
    return msgs
