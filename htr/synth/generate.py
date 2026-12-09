"""Render a synthetic line dataset in the repo's manifest layout (train/val, no test).

    python -m htr.synth.generate --lines data/synth/en-lines.txt --fonts data/fonts/latin \
        --out data/synth-en --name synth-en --n 200000 --val 2000 --workers 8

Images are JPEG (noise makes PNGs ~4x larger, and JPEG artefacts resemble phone photos).
Each line's randomness depends only on (seed, index), so any shard can be re-rendered.
"""

from __future__ import annotations

import argparse
import json
import random
from multiprocessing import Pool
from pathlib import Path

from htr.data.manifest import Sample, write_manifest
from htr.synth.render import is_devanagari, load_fonts, synth_line

_FONTS: list = []


def _init(font_dir: str) -> None:
    global _FONTS
    _FONTS = load_fonts(font_dir)


def _one(job: tuple) -> tuple | None:
    i, text, split, name, out, seed, height, quality = job
    rng = random.Random(seed * 1_000_003 + i)
    made = synth_line(text, _FONTS, rng, height)
    if made is None:
        return None
    im, label = made
    sid = f"{name}-{split}-{i:07d}"
    rel = f"images/{split}/{sid}.jpg"
    im.save(Path(out) / rel, quality=quality)
    return sid, rel, label, split


def generate(
    lines: list[str],
    font_dir: str,
    out: Path,
    name: str,
    n: int,
    val: int,
    seed: int = 0,
    height: int = 96,
    quality: int = 90,
    workers: int = 4,
) -> dict:
    rng = random.Random(seed)
    pool = list(dict.fromkeys(lines))  # unique texts, order kept
    rng.shuffle(pool)
    k = max(1, min(len(pool) // 10, val)) if val else 0
    val_pool, train_pool = pool[:k], pool[k:] or pool  # val texts never appear in train
    picks = [rng.choice(val_pool) for _ in range(val)] + [
        rng.choice(train_pool) for _ in range(n - val)
    ]
    jobs = []
    for i, text in enumerate(picks):
        split = "val" if i < val else "train"
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        jobs.append((i, text, split, name, str(out), seed, height, quality))
    if workers > 1:
        with Pool(workers, initializer=_init, initargs=(font_dir,)) as pool:
            done = pool.map(_one, jobs, chunksize=64)
    else:
        _init(font_dir)
        done = [_one(j) for j in jobs]
    script = "devanagari" if any(is_devanagari(t) for t in lines[:100]) else "latin"
    counts = {}
    for split in ("train", "val"):
        rows = [d for d in done if d and d[3] == split]
        counts[split] = write_manifest(
            out / f"{split}.jsonl",
            (
                Sample(sid, rel, label, split, script, f"synthetic:{name}")
                for sid, rel, label, _ in rows
            ),
        )
    meta = {
        "name": name,
        "seed": seed,
        "height": height,
        "jpeg_quality": quality,
        "fonts": sorted(p.stem for p in Path(font_dir).rglob("*.ttf")),
        "skipped_no_font": sum(d is None for d in done),
        **counts,
    }
    (out / "DATASET.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--lines", required=True, help="text file, one line per line (htr.synth.corpus)")
    p.add_argument("--fonts", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--n", type=int, default=200_000)
    p.add_argument("--val", type=int, default=2_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--height", type=int, default=96)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args(argv)
    lines = [ln for ln in Path(args.lines).read_text(encoding="utf-8").splitlines() if ln.strip()]
    meta = generate(
        lines,
        args.fonts,
        Path(args.out),
        args.name,
        args.n,
        args.val,
        args.seed,
        args.height,
        workers=args.workers,
    )
    print(json.dumps(meta | {"fonts": len(meta["fonts"])}))


if __name__ == "__main__":
    main()
