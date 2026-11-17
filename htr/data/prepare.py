"""Download datasets from the Hugging Face Hub and export them as PNG + manifest.

    uv run python -m htr.data.prepare iam hindi            # full export
    uv run python -m htr.data.prepare iam --limit 50       # quick smoke test

Sources (both use writer-independent splits):
    iam   -> Teklia/IAM-line: IAM lines, RWTH split (6,482 / 976 / 2,915),
             images pre-resized by Teklia to 128 px height.
    hindi -> c3rl/IIIT-INDIC-HW-WORDS-Hindi: IIIT-HW-Dev words, official split
             (~69.9k / 12.7k / 12.9k).

Licences: IAM is free for non-commercial research (registration requested);
IIIT datasets are research-use. Nothing exported here is committed to git.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Mapping
from pathlib import Path

from htr.data.manifest import Sample, summarize, write_manifest

SOURCES: dict[str, dict] = {
    "iam": {
        "repo": "Teklia/IAM-line",
        "script": "latin",
        "splits": {"train": "train", "validation": "val", "test": "test"},
    },
    "hindi": {
        "repo": "c3rl/IIIT-INDIC-HW-WORDS-Hindi",
        "script": "devanagari",
        "splits": {"train": "train", "validation": "val", "test": "test"},
    },
}


def export_split(
    rows: Iterable[Mapping],
    out_dir: Path,
    name: str,
    split: str,
    script: str,
    source: str,
    limit: int | None = None,
) -> list[Sample]:
    """Save each row's image as grayscale PNG and return its manifest samples.

    ``rows`` yields mappings with a PIL ``image`` and a ``text`` string, which is
    what a Hugging Face split yields, so tests can pass plain lists.
    """
    img_dir = out_dir / "images" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    for i, row in enumerate(rows):
        if limit is not None and i >= limit:
            break
        sid = f"{name}-{split}-{i:06d}"
        rel = f"images/{split}/{sid}.png"
        row["image"].convert("L").save(out_dir / rel)
        samples.append(
            Sample(id=sid, image=rel, text=row["text"], split=split, script=script, source=source)
        )
    return samples


def prepare(name: str, root: Path | str = "data", limit: int | None = None) -> dict:
    try:
        from datasets import load_dataset
        from huggingface_hub import HfApi
    except ImportError as e:  # pragma: no cover - exercised on the Mac, not in CI
        raise SystemExit("Missing data extras. Run: uv sync --extra data") from e

    cfg = SOURCES[name]
    out_dir = Path(root) / name
    revision = HfApi().dataset_info(cfg["repo"]).sha  # pin for reproducibility
    ds = load_dataset(cfg["repo"], revision=revision)

    report = {"name": name, "repo": cfg["repo"], "revision": revision, "limit": limit, "splits": {}}
    for hf_split, split in cfg["splits"].items():
        samples = export_split(
            ds[hf_split], out_dir, name, split, cfg["script"], cfg["repo"], limit=limit
        )
        write_manifest(out_dir / f"{split}.jsonl", samples)
        stats = summarize(samples)
        stats.pop("charset", None)
        report["splits"][split] = stats
        print(f"[{name}] {split}: {stats['n']} samples -> {out_dir / (split + '.jsonl')}")

    (out_dir / "DATASET.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("names", nargs="+", choices=sorted(SOURCES))
    p.add_argument("--root", default="data")
    p.add_argument("--limit", type=int, default=None, help="max samples per split (smoke test)")
    args = p.parse_args(argv)
    for name in args.names:
        prepare(name, args.root, args.limit)


if __name__ == "__main__":
    main()
