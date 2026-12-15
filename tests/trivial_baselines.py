"""Sanity-check predictors that prove the evaluation harness is wired correctly.

    uv run python tests/trivial_baselines.py --kind empty  --manifest data/iam/test.jsonl --out runs/empty/iam-test.jsonl
    uv run python tests/trivial_baselines.py --kind oracle --manifest data/iam/test.jsonl --out runs/oracle/iam-test.jsonl
    uv run python tests/trivial_baselines.py --kind mode   --manifest data/iam/test.jsonl \
        --train data/iam/train.jsonl --out runs/mode/iam-test.jsonl

Expected: empty -> CER 100%, oracle -> CER 0%, mode (most frequent training
non-space character, repeated to the median length) -> a floor any real model must
beat by a wide margin.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from htr.data.manifest import read_manifest


def predict(kind: str, manifest: str, train: str | None = None) -> list[dict]:
    samples = read_manifest(manifest)
    if kind == "empty":
        return [{"id": s.id, "text": ""} for s in samples]
    if kind == "oracle":
        return [{"id": s.id, "text": s.text} for s in samples]
    if kind == "mode":
        if not train:
            raise ValueError("--kind mode needs --train")
        train_samples = read_manifest(train)
        # skip whitespace: a run of spaces normalizes to "" and would equal "empty"
        chars = Counter(c for s in train_samples for c in s.text if not c.isspace())
        char = chars.most_common(1)[0][0]
        length = int(statistics.median(len(s.text) for s in train_samples))
        return [{"id": s.id, "text": char * length} for s in samples]
    raise ValueError(f"unknown kind {kind!r}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--kind", choices=["empty", "oracle", "mode"], required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--train")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    preds = predict(args.kind, args.manifest, args.train)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for pr in preds:
            f.write(json.dumps(pr, ensure_ascii=False) + "\n")
    print(f"wrote {len(preds)} predictions -> {out}")


if __name__ == "__main__":
    main()
