"""Small path language for pulling fields out of dataset rows.

    conversation[role=user][0].content        first user message's content
    conversation[role=user][*].content        every user message's content
    conversation_a[role=user][0].content[type=text].text
    category_tag.math_v0.1.math               nested keys that themselves contain dots

`select` always returns a list of matches; callers take the first or all of them.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

_SEGMENT = re.compile(r"^(?P<key>[^\[\]]*)(?P<brackets>(\[[^\]]*\])*)$")
_BRACKET = re.compile(r"\[([^\]]*)\]")
_MISSING = object()


def _split(path: str) -> list[str]:
    """Split on dots that are outside brackets."""
    parts, depth, cur = [], 0, []
    for ch in path:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if ch == "." and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return [p for p in parts if p != ""]


def _coerce(value: str) -> Any:
    low = value.lower()
    if low in {"true", "false"}:
        return low == "true"
    if low in {"null", "none"}:
        return None
    try:
        return int(value)
    except ValueError:
        return value


def _apply_bracket(items: list[Any], spec: str) -> list[Any]:
    out: list[Any] = []
    if spec == "*":
        # Expand a list value into its elements; a flat list of matches is kept as is.
        for it in items:
            if isinstance(it, list | tuple):
                out.extend(it)
            else:
                out.append(it)
        return out
    if "=" in spec:
        k, v = spec.split("=", 1)
        want = _coerce(v)

        def match(x: Any) -> bool:
            if not isinstance(x, Mapping) or k not in x:
                return False
            return x[k] == want or str(x[k]) == v

        for it in items:
            seq = it if isinstance(it, list | tuple) else [it]
            out.extend(x for x in seq if match(x))
        return out
    idx = int(spec)
    # Index into the list of matches produced by the previous bracket, or into a list value.
    if len(items) == 1 and isinstance(items[0], list | tuple):
        seq = items[0]
        return [seq[idx]] if -len(seq) <= idx < len(seq) else []
    return [items[idx]] if -len(items) <= idx < len(items) else []


def _get_key(obj: Any, keys: list[str], i: int) -> tuple[Any, int]:
    """Greedily match the longest dotted key at keys[i:], so 'math_v0.1' works."""
    if not isinstance(obj, Mapping):
        if isinstance(obj, list | tuple) and keys[i].lstrip("-").isdigit():
            j = int(keys[i])
            return (obj[j], i + 1) if -len(obj) <= j < len(obj) else (_MISSING, i + 1)
        return _MISSING, i + 1
    for j in range(len(keys), i, -1):
        k = ".".join(keys[i:j])
        if k in obj:
            return obj[k], j
    return _MISSING, i + 1


def select(row: Any, path: str) -> list[Any]:
    parts = _split(path)
    current: list[Any] = [row]
    i = 0
    while i < len(parts):
        m = _SEGMENT.match(parts[i])
        if not m:
            raise ValueError(f"bad path segment {parts[i]!r} in {path!r}")
        key, brackets = m.group("key"), _BRACKET.findall(m.group("brackets"))
        if key and not brackets:
            # Dotted keys can span several path parts, and different objects (mixed
            # schemas) may match different spans, so finish each object's path separately.
            out: list[Any] = []
            for obj in current:
                val, j = _get_key(obj, parts, i)
                if val is _MISSING:
                    continue
                rest = ".".join(parts[j:])
                out.extend(select(val, rest) if rest else [val])
            return out
        if key:
            current = [v for v in (_get_key(o, [key], 0)[0] for o in current) if v is not _MISSING]
        i += 1
        for spec in brackets:
            current = _apply_bracket(current, spec)
        if not current:
            return []
    return current


def select_one(row: Any, path: str, default: Any = None) -> Any:
    found = select(row, path)
    return found[0] if found else default
