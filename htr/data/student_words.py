"""SSL-HWD word images (Shree10/SSL-HWD-Words, Apache-2.0) -> pseudo-lines.

Two million labelled word crops from handwritten notes (physics, computer science, biology,
history, ...) by 835 writers. Its worth here is what IAM and GNHK lack: digits, =, %, brackets
and capitals. The crops are single words, so a line is put together from neighbouring words of
one writer, at their own size, on a shared baseline. Lines rich in rare characters are picked
first; a share is picked at random so ordinary words stay in.

    python -m htr.data.student_words --raw data/raw/ssl-hwd --out data/student-words

The archive is 14.5 GB; only the labels and the chosen crops are read from it, by byte range.
raw keeps the archive's index, the labels and the chosen crops, so a second run is offline.
Val holds writers that training never sees.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import struct
import threading
import time
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from htr.data.manifest import Sample, write_manifest

REPO, FILE = "Shree10/SSL-HWD-Words", "SSL-HWD-Words(Labeled).zip"
REVISION = "91b51355f7"
SOURCE = "SSL-HWD words, stitched (Apache-2.0)"
# characters the reader can output; words with others (°, £, ₹) are left out
ALLOWED = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,;:!?'\"()[]{}<>=+-*/&%#@$"
)

# its labels sit one or two rows off its images
MISLABELLED = {"writer141"}

# ---------------------------------------------------------------- reading the archive by range


class RemoteZip:
    def __init__(self, raw: Path):
        from huggingface_hub import hf_hub_url

        self.url = hf_hub_url(REPO, FILE, repo_type="dataset", revision=REVISION)
        self.raw, self.local, self.lock = raw, threading.local(), threading.Lock()
        self.cdn, self.when, self.size = None, 0.0, 0

    def _link(self, renew: bool = False) -> str:
        import requests

        with self.lock:  # the download link expires, and asking for one per crop is rate-limited
            if renew or time.time() - self.when > 1200:
                r = requests.get(self.url, headers={"Range": "bytes=0-0"}, timeout=60)
                r.raise_for_status()
                self.cdn, self.when = r.url, time.time()
                self.size = int(r.headers["Content-Range"].split("/")[1])
            return self.cdn

    def read(self, a: int, b: int) -> bytes:
        import requests

        if not hasattr(self.local, "s"):
            self.local.s = requests.Session()
        for attempt in range(6):
            try:
                url = self._link(renew=attempt > 1)
                r = self.local.s.get(url, headers={"Range": f"bytes={a}-{b - 1}"}, timeout=60)
                if r.status_code == 206 and len(r.content) == b - a:
                    return r.content
            except requests.RequestException:
                pass
            time.sleep(1 + attempt)
        raise OSError(f"could not read bytes {a}-{b} of {FILE}")

    def index(self) -> dict[str, tuple[int, int, int]]:
        """File name -> (offset, compressed size, method), from the archive's directory."""
        path = self.raw / "directory.bin"
        if not path.exists():
            self._link()
            tail = self.read(self.size - 70000, self.size)
            i = tail.rfind(b"PK\x06\x06")  # zip64 end record
            _, size, offset = struct.unpack("<QQQ", tail[i + 32 : i + 56])
            step = 16 << 20
            parts = [
                self.read(o, min(o + step, offset + size))
                for o in range(offset, offset + size, step)
            ]
            path.write_bytes(b"".join(parts))
        return parse_directory(path.read_bytes())

    def extract(self, files: list[tuple[int, int, int]]) -> list[bytes]:
        """The files' contents; neighbours in the archive are read together."""
        order = sorted(range(len(files)), key=lambda k: files[k][0])
        groups: list[list] = []
        for k in order:
            start, end = files[k][0], files[k][0] + files[k][1] + 400  # 400: the local header
            if groups and start - groups[-1][1] < 60_000 and end - groups[-1][0] < 4 << 20:
                groups[-1][1] = max(end, groups[-1][1])
                groups[-1][2].append(k)
            else:
                groups.append([start, end, [k]])
        out: list[bytes] = [b""] * len(files)

        def one(g):
            blob = self.read(g[0], g[1])
            for k in g[2]:
                out[k] = unpack(blob[files[k][0] - g[0] :], files[k][1], files[k][2])

        with ThreadPoolExecutor(32) as pool:
            list(pool.map(one, groups))
        return out


def parse_directory(d: bytes) -> dict[str, tuple[int, int, int]]:
    entry, out, i = struct.Struct("<4s6H3I5H2I"), {}, 0
    while i < len(d):
        f = entry.unpack_from(d, i)
        method, size, full, n, x, c, offset = f[4], f[8], f[9], f[10], f[11], f[12], f[16]
        name = d[i + 46 : i + 46 + n].decode("utf-8", "replace")
        extra = d[i + 46 + n : i + 46 + n + x]
        while len(extra) >= 4:  # zip64: values over 4 GB live here
            tag, length = struct.unpack_from("<HH", extra)
            if tag == 1:
                vals = list(struct.unpack_from(f"<{length // 8}Q", extra, 4))
                if full == 0xFFFFFFFF:
                    vals.pop(0)
                if size == 0xFFFFFFFF:
                    size = vals.pop(0)
                if offset == 0xFFFFFFFF:
                    offset = vals.pop(0)
            extra = extra[4 + length :]
        out[name.rsplit("/", 1)[-1]] = (offset, size, method)
        i += 46 + n + x + c
    return out


def unpack(blob: bytes, size: int, method: int) -> bytes:
    n, x = struct.unpack_from("<HH", blob, 26)
    data = blob[30 + n + x : 30 + n + x + size]
    return zlib.decompress(data, -15) if method == 8 else data


def read_labels(raw: Path, archive: RemoteZip, index: dict) -> dict[str, list[tuple[str, str]]]:
    """Writer -> its (file name, text) rows, in the archive's order."""
    path = raw / "labels.json"
    if not path.exists():
        names = sorted(n for n in index if n.endswith(".csv"))
        rows = {}
        for n, blob in zip(names, archive.extract([index[n] for n in names]), strict=True):
            table = list(csv.reader(io.StringIO(blob.decode("utf-8", "replace"))))[1:]
            rows[n[:-4]] = [(r[0], r[1]) for r in table if len(r) > 1 and r[0] in index]
        path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return {
        w: [tuple(r) for r in v] for w, v in json.loads(path.read_text(encoding="utf-8")).items()
    }


# ---------------------------------------------------------------- choosing which words


def windows(rows: list[tuple[str, str]], rng: random.Random) -> list[list[tuple[str, str]]]:
    """The writer's words cut into runs of 3 to 8 neighbours; unusable words are dropped."""
    rows = [r for r in rows if r[1].strip() == r[1] and r[1] and set(r[1]) <= ALLOWED]
    out, i = [], 0
    while i < len(rows):
        n = rng.randint(3, 8)
        out.append(rows[i : i + n])
        i += n
    return [w for w in out if len(w) >= 3]


def rarity(texts: list[str], have: Counter) -> float:
    """How much a line adds: characters training has seldom seen count most."""
    s = "".join(texts)  # each character counts once: "= = = 2" teaches one "="
    return sum(1.0 / (have[c] + 50) for c in sorted(set(s))) / (len(s) + 6)


def choose(
    labels: dict[str, list[tuple[str, str]]],
    n: int,
    per_writer: int,
    have: Counter,
    rare_share: float,
    rng: random.Random,
) -> list[tuple[str, list[tuple[str, str]]]]:
    """n runs of words, at most per_writer from one writer, rare_share of them for rarity."""
    pool = [(w, run) for w, rows in sorted(labels.items()) for run in windows(rows, rng)]
    rng.shuffle(pool)
    have, used, taken, out = Counter(have), Counter(), set(), []

    def take(k):
        w, run = pool[k]
        taken.add(k)
        used[w] += 1
        have.update("".join(t for _, t in run))
        out.append((w, run))

    step = 400  # re-rank as counts grow, so one character does not eat the budget
    while len(out) < round(n * rare_share):
        free = [k for k in range(len(pool)) if k not in taken and used[pool[k][0]] < per_writer]
        if not free:
            break
        free.sort(key=lambda k: -rarity([t for _, t in pool[k][1]], have))
        before = len(out)
        for k in free:
            if len(out) - before >= min(step, round(n * rare_share) - before):
                break
            if used[pool[k][0]] < per_writer:
                take(k)
    for k in range(len(pool)):
        if len(out) >= n:
            break
        if k not in taken and used[pool[k][0]] < per_writer:
            take(k)
    return out


# ---------------------------------------------------------------- drawing the line


def extent(text: str) -> tuple[float, float]:
    """(rise above, drop below) the baseline, in x-heights, as most hands write it.
    A negative drop: the mark floats above the baseline, as = and " do."""
    ups, downs = [], []
    for c in text:
        if c.isupper() or c.isdigit() or c in "bdfhklt()[]{}/!?&%#@$":
            up = 1.8
        elif c in "ij;:":
            up = 1.5
        elif c in "\"'*":
            up = 1.9
        elif c in "=+-<>":
            up = 1.1
        else:
            up = 0.2 if c in ".," else 1.0
        down = {"=": -0.4, "+": -0.2, "-": -0.6, "<": -0.2, ">": -0.2, "*": -1.2}.get(c, 0.0)
        if c in "\"'":
            down = -1.2
        elif c in "gjpqy":
            down = 0.7
        elif c in "()[]{},;$/":
            down = 0.35
        ups.append(up)
        downs.append(down)
    return max(ups), max(downs)


def sideways(images: list[Image.Image], texts: list[str]) -> bool:
    """Some pages were scanned turned by 90 degrees: words of 3 letters and more stand upright."""
    shapes = [
        im.width / im.height
        for im, t in zip(images, texts, strict=True)
        if sum(c.isalnum() for c in t) >= 3
    ]
    return bool(shapes) and float(np.median(shapes)) < 0.8


def stitch(images: list[Image.Image], texts: list[str], rng: random.Random) -> Image.Image | None:
    """The words side by side on one baseline, on the paper tone they share."""
    if sideways(images, texts):
        return None
    grays = [np.asarray(im.convert("L"), dtype=np.float32) for im in images]
    ext = [extent(t) for t in texts]
    sizes = [
        g.shape[0] / (1.12 * (u + d))
        for g, (u, d), t in zip(grays, ext, texts, strict=True)
        if any(c.isalnum() for c in t)
    ]
    if not sizes:
        return None
    x = float(np.median(sizes))
    if x < 5 or max(g.shape[0] for g in grays) > 7 * x:  # tiny or mismatched crops
        return None
    paper = [float(np.percentile(g, 75)) for g in grays]
    tone = float(np.median(paper))
    base, places = 0.0, []
    for g, (u, d) in zip(grays, ext, strict=True):
        middle = base - (u - d) / 2 * x + rng.uniform(-0.12, 0.12) * x
        places.append(middle - g.shape[0] / 2)
    top = min(places) - 0.15 * x
    bottom = max(p + g.shape[0] for p, g in zip(places, grays, strict=True)) + 0.15 * x
    gaps = [rng.uniform(0.35, 1.3) * x for _ in grays]
    width = round(sum(g.shape[1] for g in grays) + sum(gaps) + 0.5 * x)
    canvas = np.full((round(bottom - top), width), tone, dtype=np.float32)
    left = 0.4 * x
    for g, p, y, gap in zip(grays, paper, places, gaps, strict=True):
        r, c = min(round(y - top), canvas.shape[0] - g.shape[0]), round(left)
        r = max(r, 0)
        spot = canvas[r : r + g.shape[0], c : c + g.shape[1]]
        spot[:] = (g - p + tone)[: spot.shape[0], : spot.shape[1]]
        left += g.shape[1] + gap
    canvas = canvas[:, : round(left)]
    return Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))


# ---------------------------------------------------------------- putting it together


def convert(
    raw: Path,
    out: Path,
    n_train: int,
    n_val: int,
    val_writers: int,
    per_writer: int,
    have: Counter,
    seed: int = 0,
) -> dict:
    raw.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    archive = RemoteZip(raw)
    index = archive.index()
    labels = read_labels(raw, archive, index)
    usable = sorted(w for w, rows in labels.items() if len(rows) >= 50)
    held_out = set(rng.sample(usable, val_writers))
    parts = {
        "val": ({w: labels[w] for w in held_out}, n_val, max(1, -(-n_val // val_writers)) + 4, 0.5),
        "train": ({w: r for w, r in labels.items() if w not in held_out}, n_train, per_writer, 0.6),
    }
    counts, words = {}, {}
    for split, (rows, n, cap, share) in parts.items():
        lines = choose(rows, n, cap, have, share, rng)
        names = sorted({f for _, run in lines for f, _ in run})
        crops = {}
        wanted = set(names)
        for path in sorted(raw.glob("crops-*.npz")):  # earlier runs' crops
            with np.load(path) as z:
                crops.update({k: z[k] for k in z.files if k in wanted})
        todo = [f for f in names if f not in crops]
        for i in range(0, len(todo), 4000):
            part = todo[i : i + 4000]
            blobs = archive.extract([index[f] for f in part])
            new = {
                f: np.asarray(Image.open(io.BytesIO(b)).convert("L"))
                for f, b in zip(part, blobs, strict=True)
            }
            np.savez(raw / f"crops-{len(list(raw.glob('crops-*.npz'))):03d}.npz", **new)
            crops.update(new)
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        samples = []
        for w, run in lines:
            if w in MISLABELLED:
                continue
            texts = [t for _, t in run]
            jitter = random.Random(f"{seed}-{run[0][0]}")  # a line looks the same in every build
            im = stitch([Image.fromarray(crops[f]) for f, _ in run], texts, jitter)
            if im is None:
                continue
            sid = f"student-{split}-{run[0][0][:-4]}"
            rel = f"images/{split}/{sid}.jpg"
            im.save(out / rel, quality=92)
            samples.append(Sample(sid, rel, " ".join(texts), split, "latin", SOURCE))
        counts[split] = write_manifest(out / f"{split}.jsonl", samples)
        words[split] = sum(len(s.text.split()) for s in samples)
    meta = {
        "source": f"{SOURCE}, {REPO} @ {REVISION}",
        "val_writers": sorted(held_out),
        "words": words,
        "seed": seed,
        **counts,
    }
    (out / "DATASET.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--raw", default="data/raw/ssl-hwd")
    p.add_argument("--out", default="data/student-words")
    p.add_argument("--train", type=int, default=12000, help="lines")
    p.add_argument("--val", type=int, default=600, help="lines")
    p.add_argument("--val-writers", type=int, default=60)
    p.add_argument("--per-writer", type=int, default=60, help="most training lines from one writer")
    p.add_argument("--have", nargs="*", default=[], help="manifests training already holds")
    args = p.parse_args(argv)
    from htr.data.manifest import read_manifest

    have = Counter(c for m in args.have for s in read_manifest(m) for c in s.text)
    meta = convert(
        Path(args.raw),
        Path(args.out),
        args.train,
        args.val,
        args.val_writers,
        args.per_writer,
        have,
    )
    print(json.dumps({k: v for k, v in meta.items() if k != "val_writers"}))


if __name__ == "__main__":
    main()
