"""Combine datasets for training: one train/val manifest whose image paths point into the
source datasets (nothing is copied).

    python -m htr.data.mix --out data/mix-iam-gnhk --train data/iam data/gnhk --val data/iam --natural

--natural rewrites Latin-script labels in natural punctuation spacing (htr.data.textstyle), so
IAM's tokenized labels ("Exchange .") match GNHK's ("Exchange.").
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

from htr.data.manifest import read_manifest, write_manifest
from htr.data.textstyle import natural as to_natural


def mix(out: Path, train: list[Path], val: list[Path], natural: bool = False) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split, sources in (("train", train), ("val", val)):
        samples = []
        for src in sources:
            rel = Path(os.path.relpath(src, out))
            for s in read_manifest(src / f"{split}.jsonl"):
                text = to_natural(s.text) if natural and s.script == "latin" else s.text
                samples.append(replace(s, image=(rel / s.image).as_posix(), text=text))
        counts[split] = write_manifest(out / f"{split}.jsonl", samples)
    meta = {
        "train_from": [str(p) for p in train],
        "val_from": [str(p) for p in val],
        "text_style": "natural" if natural else "as in sources",
        **counts,
    }
    (out / "DATASET.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--train", nargs="+", required=True)
    p.add_argument("--val", nargs="+", required=True)
    p.add_argument("--natural", action="store_true", help="natural punctuation spacing (Latin)")
    args = p.parse_args(argv)
    train, val = [Path(t) for t in args.train], [Path(v) for v in args.val]
    print(json.dumps(mix(Path(args.out), train, val, natural=args.natural)))


if __name__ == "__main__":
    main()
