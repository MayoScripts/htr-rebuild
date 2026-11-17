"""Character vocabulary for CTC: index 0 is the blank, labels are NFC-normalized."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from htr.eval.metrics import normalize

BLANK = 0


class Charset:
    def __init__(self, chars: Iterable[str]):
        self.chars = list(chars)
        if len(set(self.chars)) != len(self.chars):
            raise ValueError("charset has duplicate characters")
        self.index = {c: i + 1 for i, c in enumerate(self.chars)}  # 0 = blank

    def __len__(self) -> int:  # number of classes including blank
        return len(self.chars) + 1

    @classmethod
    def from_texts(cls, texts: Iterable[str]) -> Charset:
        return cls(sorted({c for t in texts for c in normalize(t)}))

    def encode(self, text: str) -> list[int]:
        """NFC-normalize and map to class ids; unknown characters are dropped."""
        return [self.index[c] for c in normalize(text) if c in self.index]

    def decode_greedy(self, ids: Iterable[int]) -> str:
        """CTC best-path collapse: merge repeats, then drop blanks."""
        out, prev = [], BLANK
        for i in ids:
            if i != prev and i != BLANK:
                out.append(self.chars[i - 1])
            prev = i
        return "".join(out)

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.chars, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> Charset:
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))
