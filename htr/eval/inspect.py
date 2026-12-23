"""Where a reader goes right and wrong, down to the character.

    # one set: per-character table, confusions, worst lines -> one HTML page
    python -m htr.eval.inspect --out runs/x/report.html --run runs/x \\
        --set notes data/notebooks/val.jsonl runs/x/notes.jsonl runs/old/notes.jsonl

Each --set takes a name, a manifest, the predictions to inspect and, optionally, the predictions
of an older reader to compare with (the page then shows what got better and what got worse).
--run adds the training curves from metrics.jsonl and probes.jsonl (htr.recog.train --probe).
Everything is inlined, so the page can be opened or sent as it is.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import html
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

from htr.data.manifest import read_manifest
from htr.eval.metrics import normalize

KINDS = ("lower case", "capitals", "digits", "punctuation", "maths", "spaces")
MATHS = set("=+<>*/%^~±×÷")


def kind(c: str) -> str:
    if c == " ":
        return "spaces"
    if c.isdigit():
        return "digits"
    if c.isalpha():
        return "capitals" if c.isupper() else "lower case"
    return "maths" if c in MATHS else "punctuation"


def align(ref: str, hyp: str) -> list[tuple[str, str]]:
    """The cheapest edit path as (reference, read) pairs; "" on one side = missing or extra."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        row, above, r = d[i], d[i - 1], ref[i - 1]
        for j in range(1, m + 1):
            row[j] = min(above[j] + 1, row[j - 1] + 1, above[j - 1] + (r != hyp[j - 1]))
    out, i, j = [], n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            out.append((ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            out.append((ref[i - 1], ""))
            i -= 1
        else:
            out.append(("", hyp[j - 1]))
            j -= 1
    return out[::-1]


def tally(refs: list[str], hyps: list[str]) -> dict:
    """Counts behind every table: per character seen/right, extra characters, confusions."""
    seen, right, extra, swaps = Counter(), Counter(), Counter(), Counter()
    for ref, hyp in zip(refs, hyps, strict=True):
        for r, h in align(normalize(ref), normalize(hyp)):
            if r:
                seen[r] += 1
                right[r] += r == h
            else:
                extra[h] += 1
            if r != h:
                swaps[(r, h)] += 1
    return {"seen": seen, "right": right, "extra": extra, "swaps": swaps}


def summary(t: dict) -> dict:
    """CER overall, and by kind of character: the share of its characters missed or misread."""
    chars = sum(t["seen"].values())
    edits = sum(t["swaps"].values())
    seen, wrong = Counter(), Counter()
    for c, n in t["seen"].items():
        seen[kind(c)] += n
        wrong[kind(c)] += n - t["right"][c]
    return {
        "cer": edits / max(chars, 1),
        "chars": chars,
        "missed": {k: wrong[k] / seen[k] for k in KINDS if seen[k]},
        "seen": {k: seen[k] for k in KINDS if seen[k]},
    }


def probe_row(refs: list[str], hyps: list[str]) -> dict:
    """What training logs per epoch for one probe set."""
    t = tally(refs, hyps)
    s = summary(t)
    chars = {c: [t["right"][c], n] for c, n in sorted(t["seen"].items())}
    return {"cer": s["cer"], "missed": s["missed"], "chars": chars}


# ---------------------------------------------------------------- the page

STYLE = """
:root{--bg:#fbfaf8;--card:#fff;--ink:#23211e;--soft:#6f6a62;--line:#e6e1d8;--bad:#b3401f;--good:#1f7a5c;--b:#2f5f8f}
@media(prefers-color-scheme:dark){:root{--bg:#191816;--card:#22201d;--ink:#ece8e1;--soft:#a39d92;--line:#38352f;--bad:#f0906d;--good:#6fcfa9;--b:#8dbbe8}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{max-width:1080px;margin:0 auto;padding:28px 18px 80px}h1{font-size:25px;margin:0 0 4px}h2{font-size:19px;margin:38px 0 4px}
h3{font-size:15px;margin:22px 0 6px}p{margin:4px 0 12px;color:var(--soft);max-width:70ch}
.scroll{overflow-x:auto}table{border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:5px 12px 5px 0;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
td:first-child,th:first-child{text-align:left}th{color:var(--soft);font-weight:500;font-size:13px}
.good{color:var(--good)}.bad{color:var(--bad)}.chars{display:flex;flex-wrap:wrap;gap:6px}
.ch{width:64px;border:1px solid var(--line);border-radius:6px;background:var(--card);padding:5px 7px;font-size:12px;color:var(--soft)}
.ch b{display:block;font:600 18px/1.2 ui-monospace,monospace;color:var(--ink)}.ch i{font-style:normal;display:block;height:4px;border-radius:2px;background:var(--line);margin:4px 0 3px}
.ch i u{display:block;height:4px;border-radius:2px;background:var(--bad)}
.ln{border:1px solid var(--line);border-radius:8px;background:var(--card);padding:10px 12px;margin:8px 0;overflow-x:auto}
.ln img{display:block;height:52px;max-width:none;border-radius:3px;margin-bottom:6px}.ln div{font:14px/1.7 ui-monospace,monospace;white-space:pre}
.ln span{color:var(--soft);font:12px system-ui;display:inline-block;width:56px}s,ins,em{text-decoration:none;font-style:normal;font-weight:700;color:var(--bad)}
.ln .ok{color:var(--good);font-weight:700}svg text{fill:var(--soft);font:12px system-ui}nav a{color:var(--b);margin-right:14px}
"""


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def esc(s: str) -> str:
    return html.escape(s, quote=False)


def show(c: str) -> str:
    return {"": "nothing", " ": "space"}.get(c, esc(c))


def _marked(ref: str, hyp: str) -> tuple[str, str]:
    a, b = [], []
    for r, h in align(ref, hyp):
        if r == h:
            a.append(esc(r))
            b.append(esc(h))
        else:
            a.append(f"<s>{esc(r).replace(' ', '␣') or '·'}</s>")
            b.append(f"<em>{esc(h).replace(' ', '␣') or '·'}</em>")
    return "".join(a), "".join(b)


def _thumb(path: Path) -> str:
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("L")
        im = im.resize((min(1600, max(1, round(im.width * 64 / im.height))), 64))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=70)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _lines(items: list[tuple], root: Path) -> str:
    out = []
    for s, hyp, old, conf in items:
        ref = normalize(s.text)
        a, b = _marked(ref, normalize(hyp))
        extra = f"<div><span>before</span>{_marked(ref, normalize(old))[1]}</div>" if old else ""
        sure = f" title='confidence {conf:.2f}'" if conf is not None else ""
        out.append(
            f"<div class=ln{sure}><img src='{_thumb(s.image_path(root))}' alt='{html.escape(ref)}'>"
            f"<div><span>label</span>{a}</div><div><span>read</span>{b}</div>{extra}</div>"
        )
    return "".join(out)


def _curves(rows: list[dict], series: dict[str, list[tuple[int, float]]], title: str) -> str:
    """Lines over epochs, named at their right end."""
    series = {k: v for k, v in series.items() if v}
    if not series:
        return ""
    w, h, left, right, top, bottom = 900, 260, 44, 150, 12, 26
    xs = [x for v in series.values() for x, _ in v]
    lo_x, hi_x = min(xs), max(max(xs), min(xs) + 1)
    # the first epochs are off the chart (CER near 100%); scale to the later ones
    settled = [y for v in series.values() for _, y in v[len(v) // 5 :]] or [1.0]
    hi = max(0.01, min(1.0, 1.15 * max(settled)))

    def px(x):
        return left + (w - left - right) * (x - lo_x) / (hi_x - lo_x)

    def py(y):
        return top + (h - top - bottom) * (1 - min(y, hi) / hi)

    colors = ["#2f7fc1", "#c2571a", "#1f8a66", "#8a5bb5", "#b0892a", "#c04a78", "#6b7280"]
    parts = [
        f"<line x1='{left}' x2='{w - right}' y1='{py(hi * k / 4):.1f}' y2='{py(hi * k / 4):.1f}' "
        f"stroke='var(--line)'/><text x='{left - 6}' y='{py(hi * k / 4) + 4:.1f}' "
        f"text-anchor='end'>{100 * hi * k / 4:.0f}%</text>"
        for k in range(5)
    ]
    ends = sorted((py(v[-1][1]), k) for k, v in series.items())
    label_y, last = {}, -99.0
    for y, k in ends:  # keep the names apart
        last = max(y, last + 15)
        label_y[k] = last
    for n, (k, v) in enumerate(series.items()):
        c = colors[n % len(colors)]
        path = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in v)
        parts.append(
            f"<polyline points='{path}' fill='none' stroke='{c}' stroke-width='2'/>"
            f"<text x='{w - right + 8}' y='{label_y[k] + 4:.1f}' style='fill:{c}'>"
            f"{esc(k)} {pct(v[-1][1])}</text>"
        )
    parts.append(f"<text x='{left}' y='{h - 6}'>epoch {lo_x}</text>")
    parts.append(f"<text x='{w - right}' y='{h - 6}' text-anchor='end'>{hi_x}</text>")
    return (
        f"<h3>{esc(title)}</h3><div class=scroll><svg viewBox='0 0 {w} {h}' width='{w}' "
        f"role='img' aria-label='{esc(title)}'>{''.join(parts)}</svg></div>"
    )


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        # skip a line still being written by a running training
        with contextlib.suppress(json.JSONDecodeError):
            rows.append(json.loads(line))
    return rows


def _training(run: Path) -> str:
    rows, probes = read_jsonl(run / "metrics.jsonl"), read_jsonl(run / "probes.jsonl")
    if not rows:
        return ""
    cer = {"validation": [(r["epoch"], r["val_cer"]) for r in rows]}
    kinds, sources = defaultdict(list), defaultdict(list)
    for r in probes:
        cer.setdefault(r["probe"], []).append((r["epoch"], r["cer"]))
    names = sorted({r["probe"] for r in probes})
    for r in rows:
        for k, v in r.get("train_cer_by_source", {}).items():
            sources[k].append((r["epoch"], v))
    parts = [_curves(rows, cer, "Wrong characters (CER) on each set")]
    for name in names:
        kinds = defaultdict(list)
        for r in probes:
            if r["probe"] == name:
                for k, v in r["missed"].items():
                    kinds[k].append((r["epoch"], v))
        parts.append(_curves(rows, kinds, f"{name}: characters missed or misread, by kind"))
    parts.append(_curves(rows, sources, "Training lines: CER by dataset, as seen while training"))
    best = min(rows, key=lambda r: r["val_cer"])
    facts = (
        f"<p>{len(rows)} epochs, {sum(r['seconds'] for r in rows) / 3600:.1f} h. "
        f"Best validation CER {pct(best['val_cer'])} at epoch {best['epoch']}. "
        f"Training loss {rows[0]['train_loss']:.2f} at the start, {rows[-1]['train_loss']:.3f} now."
        "</p>"
    )
    return f"<h2 id=training>Training</h2>{facts}{''.join(parts)}"


def _set(name: str, manifest: Path, new: Path, old: Path | None, worst: int) -> tuple[str, dict]:
    samples = {s.id: s for s in read_manifest(manifest)}
    pred = {r["id"]: r for r in read_jsonl(new)}
    before = {r["id"]: r["text"] for r in read_jsonl(old)} if old else {}
    ids = [i for i in samples if i in pred and (not old or i in before)]
    if not ids:
        raise SystemExit(f"{name}: no line is in both {manifest} and {new}")
    refs = [samples[i].text for i in ids]
    t = tally(refs, [pred[i]["text"] for i in ids])
    s = summary(t)
    t0 = tally(refs, [before[i] for i in ids]) if old else None
    s0 = summary(t0) if t0 else None

    def change(a, b):
        if b is None:
            return "<td></td><td></td>"
        cls = "good" if a < b - 5e-4 else "bad" if a > b + 5e-4 else ""
        return f"<td>{pct(b)}</td><td class='{cls}'>{100 * (a - b):+.1f}</td>"

    head = "<tr><th>Kind</th><th>In the set</th><th>Missed or misread</th>" + (
        "<th>Before</th><th>Change</th></tr>" if old else "</tr>"
    )
    kinds = "".join(
        f"<tr><td>{k}</td><td>{s['seen'][k]}</td><td>{pct(v)}</td>"
        + (change(v, s0["missed"].get(k)) if s0 else "")
        + "</tr>"
        for k, v in s["missed"].items()
    )
    cells = []
    for c, n in sorted(t["seen"].items(), key=lambda kv: (KINDS.index(kind(kv[0])), kv[0])):
        miss = 1 - t["right"][c] / n
        was = f", was {pct(1 - t0['right'][c] / n)}" if t0 else ""
        faint = " style='opacity:.45'" if n < 10 else ""
        cells.append(
            f"<div class=ch{faint} title='{html.escape(show(c))}: {n} in the set{was}'>"
            f"<b>{show(c) if c != ' ' else '␣'}</b>"
            f"<i><u style='width:{100 * miss:.0f}%'></u></i>{pct(miss)}<br>of {n}</div>"
        )
    swaps = "".join(
        f"<tr><td>{show(r)}</td><td>{show(h)}</td><td>{n}</td>"
        + (f"<td>{t0['swaps'][(r, h)]}</td>" if t0 else "")
        + "</tr>"
        for (r, h), n in t["swaps"].most_common(25)
    )

    def edits(i, text):
        return sum(r != h for r, h in align(normalize(samples[i].text), normalize(text)))

    err = {i: edits(i, pred[i]["text"]) for i in ids}
    rows = sorted(ids, key=lambda i: -err[i] / max(len(samples[i].text), 6))[:worst]

    def pack(some):
        return [
            (samples[i], pred[i]["text"], before.get(i), pred[i].get("confidence")) for i in some
        ]

    out = [
        f"<h2 id='{html.escape(name)}'>{esc(name)}</h2><p>{len(ids)} lines, {s['chars']} characters. "
        f"CER {pct(s['cer'])}" + (f", before {pct(s0['cer'])}" if s0 else "") + ".</p>",
        f"<div class=scroll><table>{head}{kinds}</table></div>",
        "<h3>Every character</h3><p>The bar is the share missed or misread. Faint: fewer than 10 in "
        f"the set, too few to judge.</p><div class=chars>{''.join(cells)}</div>",
        "<h3>Most common mistakes</h3><div class=scroll><table><tr><th>Written</th><th>Read as</th>"
        f"<th>Times</th>{'<th>Before</th>' if t0 else ''}</tr>{swaps}</table></div>",
    ]
    if old:
        gain = {i: edits(i, before[i]) - err[i] for i in ids}
        order = sorted(ids, key=lambda i: gain[i])
        out.append(
            f"<h3>Got worse</h3>{_lines(pack([i for i in order[:8] if gain[i] < 0]), manifest.parent)}"
        )
        up = [i for i in order[::-1][:8] if gain[i] > 0]
        out.append(f"<h3>Got better</h3>{_lines(pack(up), manifest.parent)}")
    out.append(f"<h3>Worst lines</h3>{_lines(pack(rows), manifest.parent)}")
    return "".join(out), {"name": name, **s, "before": s0 and s0["cer"]}


def report(title: str, sets: list[list[str]], run: Path | None, worst: int = 20) -> str:
    bodies, rows = [], []
    for name, manifest, new, *old in sets:
        body, s = _set(name, Path(manifest), Path(new), Path(old[0]) if old else None, worst)
        bodies.append(body)
        rows.append(s)
    any_old = any(r["before"] is not None for r in rows)
    table = "".join(
        f"<tr><td><a href='#{html.escape(r['name'])}'>{esc(r['name'])}</a></td><td>{pct(r['cer'])}</td>"
        + (f"<td>{pct(r['before']) if r['before'] is not None else ''}</td>" if any_old else "")
        + "".join(f"<td>{pct(r['missed'][k]) if k in r['missed'] else ''}</td>" for k in KINDS)
        + "</tr>"
        for r in rows
    )
    head = "".join(f"<th>{k}</th>" for k in KINDS)
    training = _training(run) if run else ""
    return (
        f"<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width'>"
        f"<title>{esc(title)}</title><style>{STYLE}</style><main><h1>{esc(title)}</h1>"
        "<p>CER is the share of characters wrong. The other columns are the share of that kind of "
        "character missed or misread.</p>"
        f"<div class=scroll><table><tr><th>Set</th><th>CER</th>{'<th>Before</th>' if any_old else ''}"
        f"{head}</tr>{table}</table></div>{training}{''.join(bodies)}</main></html>"
    )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--set", nargs="+", action="append", required=True, metavar="X", dest="sets")
    p.add_argument("--run", type=Path, help="training folder, for the curves")
    p.add_argument("--title", default="Reader report")
    p.add_argument("--worst", type=int, default=20, help="worst lines to show per set")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    for s in args.sets:
        if len(s) not in (3, 4):
            p.error("--set needs: name manifest predictions [older predictions]")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report(args.title, args.sets, args.run, args.worst), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
