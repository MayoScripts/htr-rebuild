"""Dataset manifests: one JSON object per line, one line per sample.

Every dataset is exported to the same on-disk layout, so the classical
pipeline, the models and the evaluation all read plain image files:

    data/<name>/
    ├── DATASET.json          source repo, revision, export settings
    ├── train.jsonl  val.jsonl  test.jsonl
    └── images/<split>/<id>.png

Image paths in a manifest are relative to the manifest's directory.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Sample:
    id: str
    image: str  # relative to the manifest's directory
    text: str
    split: str
    script: str  # "latin" | "devanagari"
    source: str = ""

    def image_path(self, root: Path | str) -> Path:
        return Path(root) / self.image


def write_manifest(path: Path | str, samples: Iterable[Sample]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_manifest(path: Path | str) -> list[Sample]:
    samples = []
    with Path(path).open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                samples.append(Sample(**json.loads(line)))
            except (json.JSONDecodeError, TypeError) as e:
                raise ValueError(f"{path}:{lineno}: bad manifest line ({e})") from e
    ids = [s.id for s in samples]
    if len(ids) != len(set(ids)):
        dupes = [i for i, c in Counter(ids).items() if c > 1][:5]
        raise ValueError(f"{path}: duplicate ids, e.g. {dupes}")
    return samples


def summarize(samples: list[Sample]) -> dict:
    """Quick stats for a manifest: counts, text lengths, character set."""
    if not samples:
        return {"n": 0}
    lengths = [len(s.text) for s in samples]
    charset = sorted(set("".join(s.text for s in samples)))
    return {
        "n": len(samples),
        "scripts": dict(Counter(s.script for s in samples)),
        "chars_total": sum(lengths),
        "len_mean": round(sum(lengths) / len(lengths), 2),
        "len_max": max(lengths),
        "charset_size": len(charset),
        "charset": "".join(charset),
    }
