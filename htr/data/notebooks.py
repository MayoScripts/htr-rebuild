"""School notebooks in English (ai-forever/school_notebooks_EN, MIT) -> line dataset.

Photographed pages of English learners' essays on ruled and squared paper. Each word has a
polygon, its text as written (spelling mistakes kept) and the number of its line. A line is cut
out along its own slant, as for GNHK. Rows curve and sit close here, so a crop reaches into the
rows above and below: their words are painted over with the paper around them.

    python -m htr.data.notebooks --raw data/raw/school-notebooks-en --out data/notebooks

raw: annotations_train.json, annotations_val.json, annotations_test.json, images/*.jpg (unzipped).
The source's own split puts the same writers in every part, so this one is by writer: val holds
three writers that training never sees. Lines with ink the label leaves out (a word without
text or line number, a teacher's remark) are skipped, as are lines with Russian words.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from htr.data.gnhk import HEIGHT, Word, crop_line, line_quad
from htr.data.manifest import Sample, write_manifest

SOURCE = "School notebooks EN (ai-forever, MIT)"
WORDS = ("pupil_text", "pupil_comment")
INK = (*WORDS, "teacher_comment")
# The annotators typed some Latin letters on a Russian keyboard: same shape, other character.
LOOKALIKES = str.maketrans(
    "\u0430\u0441\u0435\u043e\u0440\u0443\u0445"
    "\u0410\u0412\u0421\u0415\u041d\u041a\u041c\u041e\u0420\u0422\u0425",
    "aceopyxABCEHKMOPTX",
)


def writer(file_name: str) -> str:
    """en_hw2022_08_IMG_2021... -> 08"""
    return re.match(r"en_hw\d+_(\d+)_", file_name).group(1)


def val_writers(names: list[str], n: int = 3, seed: int = 0) -> set[str]:
    return set(random.Random(seed).sample(sorted({writer(f) for f in names}), n))


def _word(ann: dict) -> Word:
    flat = ann["segmentation"][0]
    text = (ann.get("attributes") or {}).get("translation") or ""
    return Word(
        " ".join(text.translate(LOOKALIKES).split()), list(zip(flat[::2], flat[1::2], strict=True))
    )


def _inside(quad: list[tuple[float, float]], x: float, y: float) -> bool:
    """Is the point in the middle 60% of the line's height, between its ends?"""
    (ax, ay), (bx, by), _, (dx, dy) = quad
    ux, uy, vx, vy = bx - ax, by - ay, dx - ax, dy - ay
    s = ((x - ax) * ux + (y - ay) * uy) / max(ux * ux + uy * uy, 1e-9)
    t = ((x - ax) * vx + (y - ay) * vy) / max(vx * vx + vy * vy, 1e-9)
    return 0 < s < 1 and 0.2 < t < 0.8


def page_lines(anns: list[dict], categories: dict[int, str]) -> tuple[list[list[Word]], int]:
    """The page's lines, top to bottom, and how many were skipped."""
    lines, loose = defaultdict(list), []
    for a in anns:
        kind = categories[a["category_id"]]
        if kind not in INK or not a.get("segmentation"):
            continue
        w = _word(a)
        if kind in WORDS and w.text and a.get("group_id") is not None:
            lines[a["group_id"]].append(w)
        else:
            loose.append(w)
    out, skipped = [], 0
    for words in lines.values():
        words.sort(key=lambda w: w.cx)
        quad = line_quad(words)
        if any(_inside(quad, w.cx, w.cy) for w in loose) or not all(
            w.text.isascii()
            for w in words  # a Russian word
        ):
            skipped += 1
        else:
            out.append(words)
    return sorted(out, key=lambda ln: sum(w.cy for w in ln) / len(ln)), skipped


def id_of(w: Word) -> tuple:
    return (w.text, *w.pts)


def paint_over(page: Image.Image, others: list[Word], own: list[Word]) -> Image.Image:
    """The page (grayscale) without the other words' ink, except where it touches the own words."""
    out, keep = page.copy(), Image.new("L", page.size)
    draw = ImageDraw.Draw(keep)
    for w in own:
        draw.polygon(w.pts, fill=255)
    for w in others:
        box = (
            max(0, int(w.x0) - 2),
            max(0, int(w.y0) - 2),
            min(page.width, int(w.x1) + 3),
            min(page.height, int(w.y1) + 3),
        )
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        patch = page.crop(box)
        tone = int(np.percentile(np.asarray(patch), 70))
        mask = Image.new("L", patch.size)
        ImageDraw.Draw(mask).polygon([(x - box[0], y - box[1]) for x, y in w.pts], fill=255)
        mask = np.asarray(mask.filter(ImageFilter.MaxFilter(5))) > 0
        mask &= np.asarray(keep.crop(box)) == 0
        out.paste(tone, box, Image.fromarray(mask))
    return out


def _near(quad: list[tuple[float, float]], w: Word) -> bool:
    xs, ys = [p[0] for p in quad], [p[1] for p in quad]
    return w.x1 > min(xs) and w.x0 < max(xs) and w.y1 > min(ys) and w.y0 < max(ys)


def convert(raw: Path, out: Path, n_val: int = 3, seed: int = 0) -> dict:
    pages = []
    for part in ("train", "val", "test"):
        d = json.loads((raw / f"annotations_{part}.json").read_text(encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in d["categories"]}
        by_image = defaultdict(list)
        for a in d["annotations"]:
            by_image[a["image_id"]].append(a)
        pages += [(im["file_name"], im["width"], by_image[im["id"]], cats) for im in d["images"]]
    held_out = val_writers([p[0] for p in pages], n_val, seed)
    samples, skipped = {"train": [], "val": []}, 0
    for name, width, anns, cats in sorted(pages, key=lambda p: p[0]):
        split = "val" if writer(name) in held_out else "train"
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        lines, bad = page_lines(anns, cats)
        skipped += bad
        with Image.open(raw / "images" / name) as im:
            if im.width != width:  # polygons were drawn on the upright photo
                im = ImageOps.exif_transpose(im)
            if im.width != width:
                raise ValueError(f"{name}: image is {im.width} px wide, annotations say {width}")
            im = im.convert("L")
            ink = [
                _word(a) for a in anns if cats[a["category_id"]] in INK and a.get("segmentation")
            ]
            for k, line in enumerate(lines):
                own, quad = {id_of(w) for w in line}, line_quad(line)
                others = [w for w in ink if id_of(w) not in own and _near(quad, w)]
                crop = crop_line(paint_over(im, others, line), line)
                size = (max(8, round(crop.width * HEIGHT / crop.height)), HEIGHT)
                sid = f"notebooks-{split}-{Path(name).stem}-{k:03d}"
                rel = f"images/{split}/{sid}.jpg"
                crop.resize(size, Image.LANCZOS).save(out / rel, quality=92)
                text = " ".join(w.text for w in line)
                samples[split].append(Sample(sid, rel, text, split, "latin", SOURCE))
    counts = {s: write_manifest(out / f"{s}.jsonl", v) for s, v in samples.items()}
    meta = {
        "source": SOURCE,
        "pages": len(pages),
        "val_writers": sorted(held_out),
        "skipped_lines": skipped,
        "height": HEIGHT,
        **counts,
    }
    (out / "DATASET.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--raw", default="data/raw/school-notebooks-en")
    p.add_argument("--out", default="data/notebooks")
    args = p.parse_args(argv)
    print(json.dumps(convert(Path(args.raw), Path(args.out))))


if __name__ == "__main__":
    main()
