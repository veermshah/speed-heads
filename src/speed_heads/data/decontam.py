"""Keep benchmark prompts out of training data.

A training prompt is dropped when its normalized text equals an eval prompt, contains a
short eval prompt verbatim, or shares any word n-gram (default 13, as in GPT-3 and
Llama decontamination) with an eval prompt.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

_WORD = re.compile(r"\w+", re.UNICODE)


def words(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFKC", text).lower())


def normalize(text: str) -> str:
    return " ".join(words(text))


def ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


class Decontaminator:
    def __init__(self, eval_texts: Iterable[str], n: int = 13) -> None:
        self.n = n
        self._exact: set[str] = set()
        self._short: list[str] = []
        self._grams: set[tuple[str, ...]] = set()
        for text in eval_texts:
            toks = words(text)
            if not toks:
                continue
            norm = " ".join(toks)
            self._exact.add(norm)
            if len(toks) < n:
                self._short.append(norm)
            else:
                self._grams |= ngrams(toks, n)

    def __len__(self) -> int:
        return len(self._exact)

    def is_contaminated(self, text: str) -> bool:
        toks = words(text)
        norm = " ".join(toks)
        if norm in self._exact:
            return True
        padded = f" {norm} "
        if any(f" {s} " in padded for s in self._short):
            return True
        return bool(self._grams) and not self._grams.isdisjoint(ngrams(toks, self.n))
