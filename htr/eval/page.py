"""Page-level ground truth and scoring: a photo of a page in, its text out.

    # ground truth for GNHK's validation pages (whole training pages held out, see htr.data.gnhk)
    python -m htr.eval.page gt --raw data/raw/gnhk --split val --out data/gnhk/pages/val.jsonl
    # score a system's page predictions against it
    python -m htr.eval.page score --pages data/gnhk/pages/val.jsonl \\
        --predictions runs/page/val.jsonl --label "lines v0 + crnn-iam-gnhk-v1" --out runs/page/val-score.json

Ground truth, per page: the lines in reading order (bands top to bottom, left to right within a band;
see reading_order), each with its text, box and slanted quad, and the page text = the lines joined by newlines. GNHK's markers
for maths, scribbles and illegible words (%math% %SC% %NA%) are dropped from the text; a page that
held any is "flagged" and scored as its own group, since its ink has no label.

GNHK gives no lines and no reading order: both are rebuilt from word boxes (htr.data.gnhk), so the
order is a convention (a two-column list reads row by row) and some rebuilt lines are wrong (words
chained across lines on curved pages). Page CER is fair when the system orders its lines by the same
rule (reading_order); bag of words ignores order; line precision/recall is a diagnostic.

Metrics, per page and over all pages (totals, not means of pages):
    page CER     character edits / reference characters, in reading order, after NFC, the
                 punctuation-spacing convention of cer_ps, and every run of whitespace (newlines
                 included) collapsed to one space. "strict" skips the spacing convention.
    bag of words (missing + extra) / reference words, ignoring order: multisets of words.
    lines        a predicted line matches a ground-truth line when their boxes overlap with
                 IoU >= 0.5 (also reported at 0.3), one to one, best overlap first:
                 precision = matches / predicted lines, recall = matches / ground-truth lines.
    time         seconds per page by stage (median and 90th percentile, first page left out).

Predictions: JSONL, one object per page: {"id", "text", "lines": [{"box": [x0, y0, x1, y1],
"text"}], "seconds": {"<stage>": s, ..., "total": s}}. "lines" and "seconds" are optional; a page
with no prediction scores as empty. <predictions>.meta.json, if present, is copied into the score.
Boxes are in pixels of the page after its EXIF rotation.

Other systems' output (markdown, list markers, layout tokens) can be cleaned with --strip-markup
first; what was removed is counted in the score.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from htr.data.textstyle import canonical_spacing
from htr.eval.metrics import edit_distance, normalize
from htr.provenance import git_state

SPECIAL = ("%math%", "%SC%", "%NA%")
IOU = (0.5, 0.3)

try:  # same unit-cost Levenshtein, in C: pages are ~1,000 characters
    from rapidfuzz.distance import Levenshtein as _lev

    def _distance(a, b) -> int:
        return _lev.distance(a, b)

except ImportError:  # pragma: no cover
    _distance = edit_distance


@dataclass
class GTLine:
    text: str
    box: list[float]  # x0, y0, x1, y1: the words' extent
    quad: list[list[float]] | None = None  # the line's slanted crop, clockwise from top left


@dataclass
class Page:
    id: str
    image: str  # relative to the pages manifest
    lines: list[GTLine]
    flagged: bool
    meta: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n".join(ln.text for ln in self.lines if ln.text)


# ---------------------------------------------------------------- ground truth


def reading_order(
    boxes: list[list[float]],
    slope: float = 0.0,
    centres: list[tuple[float, float]] | None = None,
    heights: list[float] | None = None,
    join: float = 0.5,
) -> list[int]:
    """Indices of lines in reading order: bands top to bottom, left to right within a band.

    A photographed page is often tilted, so lines are banded on their centre height after
    removing the page's slope (y - slope * x), not on their boxes: on a tilted page the boxes of
    neighbouring lines overlap. A line joins the current band when its corrected centre lies
    within ``join`` x the median line height of the band's mean, so side-by-side pieces of one
    row (a form's "Date ... Time ...") read left to right. centres and heights default to the
    boxes' centres and heights.
    """
    if centres is None:
        centres = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes]
    if heights is None:
        heights = [b[3] - b[1] for b in boxes]
    if not boxes:
        return []
    y = [cy - slope * cx for cx, cy in centres]
    gap = join * float(np.median(heights))
    bands: list[list[int]] = []
    for i in sorted(range(len(boxes)), key=lambda k: y[k]):
        if bands and abs(y[i] - float(np.mean([y[k] for k in bands[-1]]))) <= gap:
            bands[-1].append(i)
        else:
            bands.append([i])
    return [i for b in bands for i in sorted(b, key=lambda k: boxes[k][0])]


def gnhk_pages(raw: Path | str, split: str, manifest_dir: Path | str) -> list[Page]:
    """GNHK pages of one split ("train", "val" or "test") with lines rebuilt from word geometry."""
    from PIL import Image, ImageOps

    from htr.data.gnhk import (
        group_lines,
        line_angle,
        line_quad,
        page_words,
        read_pages,
        val_page_names,
    )

    source = "test" if split == "test" else "train"
    pages = read_pages(raw, source)
    if source == "train":
        val = val_page_names([p["source-ref"] for p in pages])
        pages = [p for p in pages if (p["source-ref"] in val) == (split == "val")]
    sub = Path(raw) / ("test_data/test" if source == "test" else "train_data/train")
    out = []
    for p in pages:
        name = p["source-ref"]
        words = page_words(p)
        lines = group_lines(words)
        boxes = [
            [
                min(w.x0 for w in ln),
                min(w.y0 for w in ln),
                max(w.x1 for w in ln),
                max(w.y1 for w in ln),
            ]
            for ln in lines
        ]
        flagged = any(w.text in SPECIAL for w in words)
        centres = [(np.mean([w.cx for w in ln]), np.mean([w.cy for w in ln])) for ln in lines]
        heights = [float(np.median([w.h for w in ln])) for ln in lines]
        slopes = [math.tan(line_angle(ln)) for ln in lines if len(ln) >= 3]
        slope = float(np.median(slopes)) if slopes else 0.0
        gt = [
            GTLine(
                " ".join(w.text for w in lines[i] if w.text not in SPECIAL),
                boxes[i],
                [[round(x, 1), round(y, 1)] for x, y in line_quad(lines[i])],
            )
            for i in reading_order(boxes, slope, centres, heights)
        ]
        with Image.open(sub / name) as im:
            size = ImageOps.exif_transpose(im).size
        rel = Path(os.path.relpath(sub / name, manifest_dir)).as_posix()
        out.append(Page(Path(name).stem, rel, gt, flagged, {"size": list(size), "split": split}))
    return out


def write_pages(path: Path | str, pages: list[Page]) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for pg in pages:
            f.write(json.dumps({**asdict(pg), "text": pg.text}, ensure_ascii=False) + "\n")
    return len(pages)


def read_pages(path: Path | str) -> list[Page]:
    pages = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                lines = [GTLine(**ln) for ln in d["lines"]]
                pages.append(Page(d["id"], d["image"], lines, d["flagged"], d.get("meta", {})))
    return pages


# ---------------------------------------------------------------- metrics


def page_norm(text: str, canonical: bool = True) -> str:
    text = normalize(text)  # NFC, all whitespace (newlines too) collapsed to one space
    return canonical_spacing(text) if canonical else text


_MARKUP = [
    ("html tags", re.compile(r"<[^>\n]{1,40}>")),
    ("code fences", re.compile(r"^\s*```.*$", re.M)),
    ("headings", re.compile(r"^\s{0,3}#{1,6}\s+", re.M)),
    ("list markers", re.compile(r"^\s*(?:[-*+•]|\d{1,3}[.)])\s+", re.M)),
    ("block quotes", re.compile(r"^\s*>\s?", re.M)),
    ("table rules", re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-*:?\s*$", re.M)),
    ("table pipes", re.compile(r"\s*\|\s*")),
    ("emphasis", re.compile(r"(\*\*|__|\*|`)")),
]


def strip_markup(text: str) -> tuple[str, dict[str, int]]:
    """Remove markdown and layout symbols other systems add. Returns (text, counts removed)."""
    removed: dict[str, int] = {}
    for name, rx in _MARKUP:
        text, n = rx.subn(" " if name == "table pipes" else "", text)
        if n:
            removed[name] = n
    return text, removed


def bag_of_words(ref: str, hyp: str) -> tuple[int, int, int]:
    """(missing, extra, reference words) between the two texts' word multisets."""
    r, h = Counter(ref.split()), Counter(hyp.split())
    return sum((r - h).values()), sum((h - r).values()), sum(r.values())


def iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_lines(gt: list[list[float]], pred: list[list[float]], threshold: float) -> int:
    """Matched pairs, one to one, greedily by descending IoU."""
    pairs = sorted(
        ((iou(g, p), i, j) for i, g in enumerate(gt) for j, p in enumerate(pred)), reverse=True
    )
    used_g, used_p, n = set(), set(), 0
    for v, i, j in pairs:
        if v < threshold:
            break
        if i not in used_g and j not in used_p:
            used_g.add(i)
            used_p.add(j)
            n += 1
    return n


def score_page(page: Page, pred: dict | None, strip: bool = False) -> dict:
    hyp = (pred or {}).get("text", "")
    removed = {}
    if strip:
        hyp, removed = strip_markup(hyp)
    ref_c, hyp_c = page_norm(page.text), page_norm(hyp)
    ref_s, hyp_s = page_norm(page.text, False), page_norm(hyp, False)
    missing, extra, ref_words = bag_of_words(ref_c, hyp_c)
    row = {
        "id": page.id,
        "flagged": page.flagged,
        "char_edits": _distance(ref_c, hyp_c),
        "ref_chars": len(ref_c),
        "char_edits_strict": _distance(ref_s, hyp_s),
        "ref_chars_strict": len(ref_s),
        "words_missing": missing,
        "words_extra": extra,
        "ref_words": ref_words,
        "gt_lines": len(page.lines),
        "predicted": pred is not None,
        "markup_removed": removed,
    }
    pred_lines = (pred or {}).get("lines")
    if pred_lines is not None:
        boxes = [ln["box"] for ln in pred_lines]
        row["pred_lines"] = len(boxes)
        for t in IOU:
            row[f"matched_{t}"] = match_lines([ln.box for ln in page.lines], boxes, t)
    if pred and "seconds" in pred:
        row["seconds"] = pred["seconds"]
    row["page_cer"] = row["char_edits"] / max(row["ref_chars"], 1)
    return row


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {"n_pages": 0}
    tot = {k: sum(r[k] for r in rows) for k in ("char_edits", "ref_chars", "char_edits_strict",
                                                 "ref_chars_strict", "words_missing",
                                                 "words_extra", "ref_words", "gt_lines")}  # fmt: skip
    out = {
        "n_pages": len(rows),
        "page_cer": tot["char_edits"] / max(tot["ref_chars"], 1),
        "page_cer_strict": tot["char_edits_strict"] / max(tot["ref_chars_strict"], 1),
        "bow_error": (tot["words_missing"] + tot["words_extra"]) / max(tot["ref_words"], 1),
        "words_missing": tot["words_missing"],
        "words_extra": tot["words_extra"],
        "ref_words": tot["ref_words"],
        "ref_chars": tot["ref_chars"],
        "page_cer_median": float(np.median([r["page_cer"] for r in rows])),
        "missing_predictions": sum(not r["predicted"] for r in rows),
    }
    with_lines = [r for r in rows if "pred_lines" in r]
    if with_lines:
        gt = sum(r["gt_lines"] for r in with_lines)
        pr = sum(r["pred_lines"] for r in with_lines)
        out["gt_lines"], out["pred_lines"] = gt, pr
        for t in IOU:
            m = sum(r[f"matched_{t}"] for r in with_lines)
            out[f"line_precision_{t}"] = m / max(pr, 1)
            out[f"line_recall_{t}"] = m / max(gt, 1)
    return out


def stage_times(rows: list[dict], warmup: int = 1) -> dict:
    """Median and 90th percentile seconds per stage, leaving out the first ``warmup`` pages."""
    secs = [r["seconds"] for r in rows if "seconds" in r]
    secs = secs[warmup:] if len(secs) > warmup else secs
    if not secs:
        return {}
    stages = list(dict.fromkeys(k for s in secs for k in s))
    return {
        k: {
            "p50": float(np.percentile([s.get(k, 0.0) for s in secs], 50)),
            "p90": float(np.percentile([s.get(k, 0.0) for s in secs], 90)),
        }
        for k in stages
    } | {"warmup_excluded": min(warmup, len(secs))}


def read_page_predictions(path: Path | str) -> tuple[dict[str, dict], list[str]]:
    preds, order = {}, []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            d = json.loads(line)
            if "id" not in d or "text" not in d:
                raise ValueError(f"{path}:{lineno}: a page prediction needs 'id' and 'text'")
            if d["id"] in preds:
                raise ValueError(f"{path}:{lineno}: duplicate page id {d['id']!r}")
            preds[d["id"]] = d
            order.append(d["id"])
    return preds, order


def evaluate_pages(
    pages_path: Path | str, predictions: Path | str, label: str = "", strip: bool = False
) -> dict:
    pages = read_pages(pages_path)
    preds, order = read_page_predictions(predictions)
    unknown = sorted(set(preds) - {p.id for p in pages})
    if unknown:
        raise ValueError(f"{len(unknown)} predictions for pages not in {pages_path}: {unknown[:3]}")
    rows = [score_page(p, preds.get(p.id), strip) for p in pages]
    by_id = {r["id"]: r for r in rows}
    run_order = [by_id[i] for i in order]  # time in the order the pages ran (warm-up first)
    meta_path = Path(f"{predictions}.meta.json")
    removed: Counter = Counter()
    for r in rows:
        removed.update(r["markup_removed"])
    return {
        "label": label,
        "pages": str(pages_path),
        "predictions": str(predictions),
        "all": summarize(rows),
        "clean": summarize([r for r in rows if not r["flagged"]]),
        "flagged": summarize([r for r in rows if r["flagged"]]),
        "seconds_per_page": stage_times(run_order),
        "markup_stripped": dict(removed) if strip else None,
        "scored_at": git_state(),
        "prediction_run": (
            json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
        ),
        "per_page": rows,
    }


def summary_line(r: dict) -> str:
    def part(name: str, s: dict) -> str:
        if not s.get("n_pages"):
            return f"{name}: no pages"
        lines = (
            f", lines P/R {s['line_precision_0.5'] * 100:.1f}/{s['line_recall_0.5'] * 100:.1f}"
            if "line_precision_0.5" in s
            else ""
        )
        return (
            f"{name} ({s['n_pages']}): page CER {s['page_cer'] * 100:.2f}%, "
            f"BoW {s['bow_error'] * 100:.2f}%{lines}"
        )

    t = r["seconds_per_page"].get("total")
    time = f" | {t['p50']:.2f} / {t['p90']:.2f} s per page" if t else ""
    return " | ".join(part(k, r[k]) for k in ("clean", "flagged", "all")) + time


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gt", help="write GNHK page ground truth")
    g.add_argument("--raw", default="data/raw/gnhk")
    g.add_argument("--split", choices=["train", "val", "test"], required=True)
    g.add_argument("--out", required=True)
    s = sub.add_parser("score", help="score page predictions")
    s.add_argument("--pages", required=True)
    s.add_argument("--predictions", required=True)
    s.add_argument("--label", default="")
    s.add_argument("--strip-markup", action="store_true", help="clean markdown/layout first")
    s.add_argument("--out", help="write the full result as JSON here")
    args = p.parse_args(argv)
    if args.cmd == "gt":
        pages = gnhk_pages(args.raw, args.split, Path(args.out).parent)
        n = write_pages(args.out, pages)
        print(f"wrote {n} pages ({sum(pg.flagged for pg in pages)} flagged) -> {args.out}")
        return
    r = evaluate_pages(args.pages, args.predictions, args.label, args.strip_markup)
    print(summary_line(r))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
