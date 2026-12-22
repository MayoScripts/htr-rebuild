"""Read photographed pages of handwriting: text on stdout, time per stage on stderr.

    python -m htr.page photo.jpg --ckpt runs/b0mix-iam-gnhk/best.pt [--lm LM --lm-params JSON]
    python -m htr.page photo.jpg --ckpt ... --debug out/   # overlay of lines and their order

    # score a set of pages (ground truth from htr.eval.page gt)
    python -m htr.page --pages data/gnhk/pages/val.jsonl --ckpt ... --out runs/page/val.jsonl \\
        --label "lines v0 + crnn-iam-gnhk-v1"

    # find lines with PP-OCRv6's detector instead (downloads 10 or 62 MB on first use)
    python -m htr.page photo.jpg --ckpt ... --lines v6-medium

Settings of the classical line finder: --set name=value (see htr.page.lines.LineParams), repeatable.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path

from htr.page.lines import LineParams
from htr.page.read import PageReader
from htr.provenance import provenance
from htr.recog.infer import checkpoint_info


def parse_params(items: list[str]) -> LineParams:
    p = LineParams()
    types = {f.name: type(getattr(p, f.name)) for f in fields(p)}
    for item in items:
        name, _, value = item.partition("=")
        if name not in types:
            raise SystemExit(f"unknown line setting {name!r}; known: {', '.join(types)}")
        kind = types[name]
        if kind is bool:
            setattr(p, name, value.lower() in ("1", "true", "yes", "on"))
        else:
            setattr(p, name, kind(value))
    return p


def write_overlay(result: dict, out_dir: Path, name: str) -> Path:
    import cv2

    img = cv2.cvtColor(result["_gray"], cv2.COLOR_GRAY2BGR)
    for k, ln in enumerate(result["lines"]):
        x0, y0, x1, y1 = map(int, ln["box"])
        col = [(0, 0, 230), (0, 150, 0), (230, 0, 0)][k % 3]
        cv2.rectangle(img, (x0, y0), (x1, y1), col, 4)
        cv2.putText(img, str(k), (x0, max(30, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 1.6, col, 4)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}-lines.jpg"
    cv2.imwrite(str(path), img)
    return path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("images", nargs="*")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--lm", default=None)
    p.add_argument("--lm-params", default=None, help="JSON with alpha/beta (htr.recog.lm_tune)")
    p.add_argument("--beam", type=int, default=16)
    p.add_argument(
        "--lines",
        default="classical",
        help="line finder: classical, v6-small, v6-medium or the path of a detector's ONNX file",
    )
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    p.add_argument("--debug", default=None, help="write line overlays here")
    p.add_argument("--pages", default=None, help="score these pages (htr.eval.page gt output)")
    p.add_argument("--out", default=None, help="with --pages: predictions JSONL")
    p.add_argument("--label", default="")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument(
        "--oracle-lines",
        action="store_true",
        help="with --pages: recognize the ground-truth lines instead of finding them",
    )
    args = p.parse_args(argv)
    alpha, beta = 0.5, 1.0
    if args.lm_params:
        tuned = json.loads(Path(args.lm_params).read_text(encoding="utf-8"))
        alpha, beta = tuned["alpha"], tuned["beta"]
    detector = None
    if args.lines != "classical":
        if args.set:
            raise SystemExit("--set only applies to --lines classical")
        from htr.page.detect import TextDetector

        detector = TextDetector(args.lines)
    reader = PageReader(
        args.ckpt, args.device, parse_params(args.set), args.lm, alpha, beta, args.beam,
        detector=detector,
    )  # fmt: skip
    debug = Path(args.debug) if args.debug else None

    if args.pages is None:
        for img in args.images:
            r = reader.read(img, keep_debug=debug is not None)
            print(r["text"])
            times = ", ".join(f"{k} {v * 1000:.0f} ms" for k, v in r["seconds"].items())
            print(f"{img}: {len(r['lines'])} lines, {times}", file=sys.stderr)
            if debug:
                write_overlay(r, debug, Path(img).stem)
        return

    if not args.out:
        raise SystemExit("--pages needs --out")
    from htr.eval.page import evaluate_pages, read_pages, summary_line

    pages = read_pages(args.pages)[: args.limit]
    root = Path(args.pages).parent
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        **provenance("htr.page", sys.argv[1:] if argv is None else argv, reader.device),
        **checkpoint_info(args.ckpt),
        **reader.settings(),
        "pages": args.pages,
        "limit": args.limit,
        "oracle_lines": args.oracle_lines,
    }
    if args.lm:
        meta["lm"]["path"] = args.lm
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for pg in pages:
            if args.oracle_lines:
                r = reader.read_given_lines(root / pg.image, [ln.quad for ln in pg.lines])
            else:
                r = reader.read(root / pg.image, keep_debug=debug is not None)
                if debug:
                    write_overlay(r, debug, pg.id)
            rec = {"id": pg.id, **{k: v for k, v in r.items() if not k.startswith("_")}}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
    Path(f"{out}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if args.limit is None:
        score = evaluate_pages(args.pages, out, args.label)
    else:  # score only the pages that ran
        sub = out.with_suffix(".pages.jsonl")
        from htr.eval.page import write_pages

        write_pages(sub, pages)
        score = evaluate_pages(sub, out, args.label)
    score_path = out.with_name(out.stem + "-score.json")
    score_path.write_text(json.dumps(score, indent=2, ensure_ascii=False), encoding="utf-8")
    print(summary_line(score))


if __name__ == "__main__":
    main()
