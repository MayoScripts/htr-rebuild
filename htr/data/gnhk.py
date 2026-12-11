"""GNHK (GoodNotes Handwriting Kollection, CC BY 4.0) -> line dataset in the repo layout.

Camera-captured pages of English handwriting from Europe, North America, Africa and Asia.
The SageMaker-manifest mirror has each word's text and quadrilateral but no line index, so
lines are rebuilt from geometry: each word links to its nearest right neighbour that shares
most of its height, chains become lines, and each line is cut out along its own slant.
Lines holding GNHK's markers for maths, scribbles or illegible words (%math% %SC% %NA%)
are skipped: their images contain ink the label cannot describe.

    python -m htr.data.gnhk --raw data/raw/gnhk --out data/gnhk
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

from htr.data.manifest import Sample, write_manifest

SPECIAL = ("%math%", "%SC%", "%NA%")
HEIGHT = 128


@dataclass
class Word:
    text: str
    pts: list[tuple[float, float]]

    @property
    def x0(self) -> float:
        return min(x for x, _ in self.pts)

    @property
    def x1(self) -> float:
        return max(x for x, _ in self.pts)

    @property
    def y0(self) -> float:
        return min(y for _, y in self.pts)

    @property
    def y1(self) -> float:
        return max(y for _, y in self.pts)

    @property
    def h(self) -> float:
        return max(1.0, self.y1 - self.y0)

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


def group_lines(words: list[Word]) -> list[list[Word]]:
    """Chain each word to its nearest right neighbour sharing >= half its height."""
    pairs = []
    for i, a in enumerate(words):
        for j, b in enumerate(words):
            if i == j or b.cx <= a.cx:
                continue
            overlap = min(a.y1, b.y1) - max(a.y0, b.y0)
            if overlap < 0.5 * min(a.h, b.h):
                continue
            gap = b.x0 - a.x1
            size = max(a.h, b.h)
            if gap > 2.5 * size or gap < -0.6 * min(a.x1 - a.x0, b.x1 - b.x0):
                continue
            pairs.append((gap + abs(a.cy - b.cy), i, j))
    right, left = {}, {}
    for _, i, j in sorted(pairs):  # greedy: each word gets at most one link each way
        if i not in right and j not in left:
            right[i], left[j] = j, i
    lines = []
    for start in (i for i in range(len(words)) if i not in left):
        chain, k = [start], start
        while k in right:
            k = right[k]
            chain.append(k)
        lines.append([words[k] for k in chain])
    return sorted(lines, key=lambda ln: (sum(w.cy for w in ln) / len(ln), ln[0].x0))


def crop_line(page: Image.Image, line: list[Word]) -> Image.Image:
    """Cut the line out along its own slant (fit through word centres, clipped to +-15 deg)."""
    if len(line) > 1:
        xs, ys = [w.cx for w in line], [w.cy for w in line]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        sxx = sum((x - mx) ** 2 for x in xs) or 1.0
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sxx
        theta = max(-0.26, min(0.26, math.atan(slope)))
    else:
        theta = 0.0
    u, v = (math.cos(theta), math.sin(theta)), (-math.sin(theta), math.cos(theta))
    c = (line[0].cx, line[0].cy)
    pts = [p for w in line for p in w.pts]
    s = [(x - c[0]) * u[0] + (y - c[1]) * u[1] for x, y in pts]
    t = [(x - c[0]) * v[0] + (y - c[1]) * v[1] for x, y in pts]
    h = sorted(w.h for w in line)[len(line) // 2]
    smin, smax = min(s) - 0.3 * h, max(s) + 0.3 * h
    tmin, tmax = min(t) - 0.15 * h, max(t) + 0.15 * h
    ox = c[0] + smin * u[0] + tmin * v[0]
    oy = c[1] + smin * u[1] + tmin * v[1]
    size = (max(8, round(smax - smin)), max(8, round(tmax - tmin)))
    data = (u[0], v[0], ox, u[1], v[1], oy)  # output (x, y) -> page ox + x*u + y*v
    return page.transform(size, Image.AFFINE, data, resample=Image.BICUBIC, fillcolor=255)


def convert(
    raw: Path,
    out: Path,
    val_pages: float = 0.1,
    seed: int = 0,
    only: tuple[str, ...] = ("train", "test"),
) -> dict:
    """only: which official splits to convert this run (train yields train + val)."""
    sources = {
        "train": raw / "train_data" / "train" / "train.manifest",
        "test": raw / "test_data" / "test" / "test.manifest",
    }
    pages = {
        s: [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for s, p in sources.items()
    }
    rng = random.Random(seed)
    names = sorted(p["source-ref"] for p in pages["train"])
    val_names = set(rng.sample(names, round(len(names) * val_pages)))
    samples: dict[str, list[Sample]] = {"train": [], "val": [], "test": []}
    by_source = {}
    for src, plist in pages.items():
        if src not in only:
            continue
        stats = {"lines": 0, "skipped_special": 0, "skipped_out_of_page": 0, "pages": 0}
        by_source[src] = stats
        img_dir = sources[src].parent
        for page in plist:
            name = page["source-ref"]
            split = "val" if name in val_names else src
            words = [
                Word(t["text"], [(float(p["x"]), float(p["y"])) for p in t["polygon"]])
                for t in page["annotations"]["texts"]
                if t["text"].strip() and len(t["polygon"]) >= 3
            ]
            with Image.open(img_dir / name) as im:
                # boxes were drawn on the displayed photo: apply its EXIF rotation first
                im = ImageOps.exif_transpose(im).convert("L")
                stats["pages"] += 1
                (out / "images" / split).mkdir(parents=True, exist_ok=True)
                for k, line in enumerate(group_lines(words)):
                    text = " ".join(w.text for w in line)
                    if any(tok in text for tok in SPECIAL):
                        stats["skipped_special"] += 1
                        continue
                    if (
                        max(w.x1 for w in line) > im.width * 1.02
                        or max(w.y1 for w in line) > im.height * 1.02
                    ):
                        stats["skipped_out_of_page"] += 1
                        continue
                    crop = crop_line(im, line)
                    crop = crop.resize(
                        (max(8, round(crop.width * HEIGHT / crop.height)), HEIGHT), Image.LANCZOS
                    )
                    sid = f"gnhk-{split}-{Path(name).stem}-{k:03d}"
                    rel = f"images/{split}/{sid}.jpg"
                    crop.save(out / rel, quality=92)
                    samples[split].append(
                        Sample(sid, rel, text, split, "latin", "GNHK (CC BY 4.0)")
                    )
                    stats["lines"] += 1
    produced = {"train": ("train", "val"), "test": ("test",)}
    todo = [s for src in only for s in produced[src]]
    counts = {s: write_manifest(out / f"{s}.jsonl", samples[s]) for s in todo}
    old = (
        json.loads((out / "DATASET.json").read_text(encoding="utf-8"))
        if (out / "DATASET.json").exists()
        else {}
    )
    # kept per official split, so converting one split again replaces its counts
    by_source = {**old.get("by_source", {}), **by_source}
    totals = {k: sum(s[k] for s in by_source.values()) for k in next(iter(by_source.values()))}
    meta = {
        **old,
        "source": "GNHK, GoodNotes, CC BY 4.0 (Kaggle SageMaker-manifest mirror)",
        "lines_rebuilt_from_geometry": True,
        "val_pages": sorted(val_names),
        "height": HEIGHT,
        **totals,
        "by_source": by_source,
        **counts,
    }
    (out / "DATASET.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--raw", default="data/raw/gnhk")
    p.add_argument("--out", default="data/gnhk")
    p.add_argument("--only", nargs="+", default=["train", "test"], choices=["train", "test"])
    args = p.parse_args(argv)
    meta = convert(Path(args.raw), Path(args.out), only=tuple(args.only))
    print(json.dumps({k: v for k, v in meta.items() if k != "val_pages"}))


if __name__ == "__main__":
    main()
