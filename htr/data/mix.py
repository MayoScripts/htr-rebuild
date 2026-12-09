"""Combine datasets for training: one train/val manifest whose image paths point into the
source datasets (nothing is copied).

    python -m htr.data.mix --out data/mix-iam-gnhk --train data/iam data/gnhk --val data/iam
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

from htr.data.manifest import read_manifest, write_manifest


def mix(out: Path, train: list[Path], val: list[Path]) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split, sources in (("train", train), ("val", val)):
        samples = []
        for src in sources:
            rel = Path(os.path.relpath(src, out))
            samples += [
                replace(s, image=(rel / s.image).as_posix())
                for s in read_manifest(src / f"{split}.jsonl")
            ]
        counts[split] = write_manifest(out / f"{split}.jsonl", samples)
    meta = {"train_from": [str(p) for p in train], "val_from": [str(p) for p in val], **counts}
    (out / "DATASET.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--train", nargs="+", required=True)
    p.add_argument("--val", nargs="+", required=True)
    args = p.parse_args(argv)
    print(
        json.dumps(mix(Path(args.out), [Path(t) for t in args.train], [Path(v) for v in args.val]))
    )


if __name__ == "__main__":
    main()
