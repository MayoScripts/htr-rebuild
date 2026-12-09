"""Synthetic handwriting lines from handwriting fonts.

One line = one font, then layers of variation so no letter is drawn the same way twice:
per-word size, tilt and baseline jitter; a line-level slant and baseline drift; a mesh warp
that bends each letter differently; stroke width, ink tone and pressure; paper tone,
uneven lighting, blur and sensor noise. Words are shaped whole (libraqm), which keeps
cursive joins and Devanagari conjuncts and headlines intact.

    python -m htr.synth.render --fonts data/fonts --text lines.txt --out runs/_synth/sheet.png
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT_HEIGHT = 128  # IAM lines (Teklia) are 128 px tall

# Joined-script and calligraphic fonts: nobody writes ALL CAPS in these, so no capitals.
# Reviewed by eye from the font contact sheets; one google/fonts dir name per line.
SCRIPT_LIST = Path(__file__).with_name("font_script.txt")


def _script_fonts() -> frozenset[str]:
    if not SCRIPT_LIST.exists():
        return frozenset()
    lines = SCRIPT_LIST.read_text(encoding="utf-8").splitlines()
    return frozenset(n for ln in lines if (n := ln.split("#")[0].strip()))


SCRIPT_FONTS = _script_fonts()


@dataclass(frozen=True)
class Font:
    path: Path
    chars: frozenset[str]

    @property
    def name(self) -> str:
        return self.path.stem


def load_fonts(folder: Path | str) -> list[Font]:
    """Every .ttf under folder, with the characters its cmap covers."""
    from fontTools.ttLib import TTFont

    from htr.synth.fonts import vetoed

    skip = vetoed()
    fonts = []
    for p in sorted(Path(folder).rglob("*.ttf")):
        if p.stem in skip:
            continue
        cmap = TTFont(p, lazy=True).getBestCmap() or {}
        fonts.append(Font(p, frozenset(chr(c) for c in cmap)))
    return fonts


def is_devanagari(text: str) -> bool:
    return any("ऀ" <= c <= "ॿ" for c in text)


def covers(font: Font, text: str) -> bool:
    return all(c in font.chars for c in set(text) - {" "})


def vary_case(text: str, rng: random.Random, caps: bool = True) -> str:
    """Some writers print in capitals (the worst IAM test writer did); IAM train has few."""
    r = rng.random()
    if caps and r < 0.08:
        return text.upper()
    if r < 0.10:
        return text.lower()
    return text


def _word(word: str, font: ImageFont.FreeTypeFont, size: int, rng: random.Random, jitter=1.0):
    """Ink mask of one word (L, ink = 255) and its baseline row."""
    x0, t, x1, b = font.getbbox(word, anchor="ls")
    pad = size // 4
    im = Image.new("L", (x1 - x0 + 2 * pad, b - t + 2 * pad), 0)
    ImageDraw.Draw(im).text((pad - x0, pad - t), word, font=font, fill=255, anchor="ls")
    base = pad - t
    box = im.getbbox()
    if box:  # keep full height (baseline stays put), drop side padding so gaps are real gaps
        im = im.crop((box[0], 0, box[2], im.height))
    sx, sy = rng.uniform(0.88, 1.12), rng.uniform(0.9, 1.1)
    im = im.resize((max(1, round(im.width * sx)), max(1, round(im.height * sy))), Image.BICUBIC)
    base = round(base * sy)
    angle = rng.gauss(0, 1.2 * jitter)
    if abs(angle) > 0.2:
        h0 = im.height
        im = im.rotate(angle, resample=Image.BICUBIC, expand=True)
        base += (im.height - h0) // 2
        box = im.getbbox()
        if box:
            im = im.crop((box[0], 0, box[2], im.height))
    return im, base


@dataclass(frozen=True)
class FontStats:
    x_height: float  # height of 'x' (or 'क') at size 100
    weight: float  # ink share of a sample word's box: ~0.08 hairline .. ~0.5 marker
    caps_only: bool  # lowercase letters are drawn as capitals (labels must be upper case)
    joined: bool  # cursive: letters connect, so draw words whole and never in capitals


_STATS: dict[tuple[str, bool], FontStats] = {}


def _glyph_vec(f: ImageFont.FreeTypeFont, ch: str):
    im = Image.new("L", (240, 220), 0)
    ImageDraw.Draw(im).text((50, 160), ch, font=f, fill=255, anchor="ls")
    box = im.getbbox()
    if not box:
        return None
    g = im.crop(box).resize((32, 32), Image.BILINEAR).point(lambda v: 255 if v > 60 else 0)
    a = np.asarray(g.filter(ImageFilter.MaxFilter(5)), dtype=np.float32) / 255  # equalise stroke
    return a - a.mean()


def _pieces(mask: np.ndarray) -> int:
    """Number of 8-connected ink pieces in a boolean mask."""
    seen = np.zeros_like(mask, dtype=bool)
    h, w = mask.shape
    n = 0
    for y0, x0 in zip(*np.nonzero(mask), strict=True):
        if seen[y0, x0]:
            continue
        n += 1
        stack = [(y0, x0)]
        seen[y0, x0] = True
        while stack:
            y, x = stack.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not seen[yy, xx]:
                        seen[yy, xx] = True
                        stack.append((yy, xx))
    return n


def _is_joined(f: ImageFont.FreeTypeFont) -> bool:
    """'minimum' drawn joined is one stroke plus three i-dots; printed it is ~10 pieces."""
    im = Image.new("L", (520, 120), 0)
    ImageDraw.Draw(im).text((10, 90), "minimum", font=f, fill=255, anchor="ls")
    mask = np.asarray(im.resize((260, 60), Image.BILINEAR)) > 90
    return 0 < _pieces(mask) <= 5


def font_stats(font: Font, deva: bool = False) -> FontStats:
    """Measured once per font and script: lets a palette pair only fonts of similar size, weight
    and case. Dual-script fonts (Kalam, Amita...) are measured on the script being drawn."""
    key = (font.name, deva)
    if key not in _STATS:
        f = ImageFont.truetype(str(font.path), 100, layout_engine=ImageFont.Layout.RAQM)
        x0, t, x1, b = f.getbbox("क" if deva else "x", anchor="ls")
        im = Image.new("L", (900, 220), 0)
        ImageDraw.Draw(im).text(
            (20, 160), "नमक" if deva else "nomad", font=f, fill=255, anchor="ls"
        )
        box = im.getbbox()
        weight = float(np.asarray(im.crop(box), dtype=np.float32).mean() / 255) if box else 0.2
        corr = []
        if not deva:
            for ch in "aegnrbd":
                lo, up = _glyph_vec(f, ch), _glyph_vec(f, ch.upper())
                if lo is not None and up is not None:
                    den = float(np.sqrt((lo**2).sum() * (up**2).sum())) + 1e-6
                    corr.append(float((lo * up).sum()) / den)
        caps = bool(corr) and float(np.median(corr)) >= 0.6
        caps = caps or "unicase" in font.name or font.name.endswith("sc")
        joined = font.name in SCRIPT_FONTS or (
            not deva and not caps and _is_joined(ImageFont.truetype(str(font.path), 60))
        )
        _STATS[key] = FontStats(max(20.0, float(b - t)), weight, caps, joined)
    return _STATS[key]


def _palette(fonts: list[Font], main: Font, text: str, rng: random.Random, size: int):
    """1-3 fonts for one 'writer': the main font most of the time, now and then a font of the
    same kind (joined or not, caps-only or not) and similar stroke weight, scaled so the
    x-heights match."""
    deva = is_devanagari(text)
    ms = font_stats(main, deva)
    joined = ms.joined

    def similar(f: Font) -> bool:
        fs = font_stats(f, deva)
        return (
            fs.joined == joined
            and fs.caps_only == ms.caps_only
            and 0.7 <= fs.weight / max(ms.weight, 1e-3) <= 1.43
        )

    pool = [f for f in fonts if f != main and covers(f, text) and similar(f)]
    extra = rng.sample(pool, k=min(len(pool), rng.choice([0, 1, 1, 2])))
    target = ms.x_height * size / 100
    out = []
    for k, f in enumerate([main, *extra]):
        scale = min(1.25, max(0.8, target / (font_stats(f, deva).x_height * size / 100)))
        fsize = max(12, round(size * scale))
        pil = ImageFont.truetype(str(f.path), fsize, layout_engine=ImageFont.Layout.RAQM)
        out.append((pil, fsize, 0.75 if k == 0 else 0.25 / max(1, len(extra))))
    return out


def _choose(palette, rng: random.Random):
    r, acc = rng.random() * sum(w for *_, w in palette), 0.0
    for pil, fsize, w in palette:
        acc += w
        if r <= acc:
            return pil, fsize
    return palette[0][0], palette[0][1]


def _glyph_word(word: str, palette, rng: random.Random, size: int):
    """A word drawn letter by letter: each letter its own font pick, size, tilt and baseline."""
    glyphs = []
    for ch in word:
        pil, fsize = _choose(palette, rng)
        im, base = _word(ch, pil, fsize, rng, jitter=1.8)
        adv = pil.getlength(ch) * rng.uniform(0.9, 1.04)
        glyphs.append((im, base, max(adv, im.width * 0.8), rng.gauss(0, 0.035 * size)))
    above = max(b - dy for _, b, _, dy in glyphs)
    below = max(im.height - b + dy for im, b, _, dy in glyphs)
    width = int(sum(a for *_, a, _ in glyphs) + size)
    canvas = Image.new("L", (width, int(above + below) + 2), 0)
    x = 0.0
    for im, b, adv, dy in glyphs:
        canvas.paste(im, (int(x + (adv - im.width) / 2), int(above - b + dy)), im)
        x += adv
    box = canvas.getbbox()
    if box:
        canvas = canvas.crop((box[0], 0, box[2], canvas.height))
    return canvas, int(above)


def _mesh_warp(im: Image.Image, cell: int, amount: float, rng: random.Random) -> Image.Image:
    """Elastic-style warp: a coarse grid whose vertices are jittered, mapped piecewise."""
    w, h = im.size
    nx, ny = max(1, w // cell), max(1, h // cell)
    xs = [round(i * w / nx) for i in range(nx + 1)]
    ys = [round(j * h / ny) for j in range(ny + 1)]
    jit = {
        (i, j): (
            xs[i] + (rng.gauss(0, amount) if 0 < i < nx else 0),
            ys[j] + (rng.gauss(0, amount) if 0 < j < ny else 0),
        )
        for i in range(nx + 1)
        for j in range(ny + 1)
    }
    mesh = []
    for i in range(nx):
        for j in range(ny):
            box = (xs[i], ys[j], xs[i + 1], ys[j + 1])
            quad = (*jit[i, j], *jit[i, j + 1], *jit[i + 1, j + 1], *jit[i + 1, j])
            mesh.append((box, quad))
    return im.transform(im.size, Image.MESH, mesh, resample=Image.BICUBIC)


def _shear(im: Image.Image, k: float) -> Image.Image:
    """Slant: positive k leans letters to the right (tops shift right of bottoms)."""
    w, h = im.size
    extra = int(abs(k) * h) + 2
    # output (x, y) samples input x = x - extra/2 + k * (y - h/2)
    data = (1, k, -extra / 2 - k * h / 2, 0, 1, 0)
    return im.transform((w + extra, h), Image.AFFINE, data, resample=Image.BICUBIC)


def _paper(w: int, h: int, base: float, rng: random.Random) -> np.ndarray:
    """Paper tone with a soft lighting gradient and sensor noise (float, 0-255)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    theta = rng.uniform(0, 2 * np.pi)
    ramp = (np.cos(theta) * xx / max(w, 1) + np.sin(theta) * yy / max(h, 1)) * rng.uniform(0, 30)
    noise = np.random.default_rng(rng.getrandbits(32)).normal(0, rng.uniform(0, 6), (h, w))
    return np.clip(base - ramp + noise, 0, 255)


def render_line(
    text: str,
    font: Font,
    rng: random.Random,
    out_height: int = OUT_HEIGHT,
    fonts: list[Font] | None = None,
):
    """Render one line of text. Returns a greyscale PIL image of height out_height.

    fonts: the pool a writer palette is drawn from (default: just `font`). Print-style
    fonts are drawn letter by letter; joined scripts and Devanagari word by word, since
    splitting them would break the joins and the headline.
    """
    deva = is_devanagari(text)
    if deva:
        require_raqm()
    size = rng.randint(56, 84)
    palette = _palette(fonts or [font], font, text, rng, size)
    by_letter = not deva and not font_stats(font, deva).joined and rng.random() < 0.7
    words = [w for w in text.split(" ") if w]
    pieces = []
    for w in words:
        if by_letter:
            pieces.append(_glyph_word(w, palette, rng, size))
        else:
            pil, fsize = _choose(palette, rng)
            pieces.append(_word(w, pil, fsize, rng))
    space = size * rng.uniform(0.22, 0.5)
    gaps = [space * rng.uniform(0.7, 1.3) for _ in pieces]
    slope = rng.uniform(-0.025, 0.025)
    drift, offs = 0.0, []
    for _ in pieces:
        drift += rng.gauss(0, 0.03 * size)
        offs.append(drift)
    above = max(b for _, b in pieces) + size
    below = max(im.height - b for im, b in pieces) + size
    width = int(sum(im.width for im, _ in pieces) + sum(gaps) + 2 * size)
    height = int(above + below + abs(slope) * width)
    canvas = Image.new("L", (width, height), 0)
    x = size
    y0 = above + (abs(slope) * width if slope < 0 else 0)
    for (im, b), gap, off in zip(pieces, gaps, offs, strict=True):
        y = y0 + slope * x + off + rng.gauss(0, 0.035 * size) - b
        canvas.paste(im, (int(x), int(y)), im)
        x += im.width + gap

    slant = rng.uniform(-0.12, 0.12) if deva else rng.uniform(-0.15, 0.45)
    canvas = _shear(canvas, slant)
    cell = max(8, size // 3)
    canvas = _mesh_warp(canvas, cell=cell, amount=cell * rng.uniform(0.05, 0.14), rng=rng)
    weight = font_stats(font, deva).weight
    stroke = rng.random()
    if weight < 0.15 or stroke < 0.3:  # hairline fonts always get a real pen
        canvas = canvas.filter(ImageFilter.MaxFilter(3 if size < 70 else 5))
    elif stroke < 0.45 and weight > 0.3:  # only heavy fonts can afford a finer pen
        canvas = canvas.filter(ImageFilter.MinFilter(3))

    box = canvas.getbbox()
    if box is None:
        raise ValueError(f"nothing rendered for {text!r} with {font.name}")
    m = int(size * rng.uniform(0.1, 0.35))
    canvas = canvas.crop((max(0, box[0] - m), max(0, box[1] - m), box[2] + m, box[3] + m))
    w = max(8, round(canvas.width * out_height / canvas.height))
    canvas = canvas.resize((w, out_height), Image.LANCZOS)
    canvas = canvas.filter(ImageFilter.GaussianBlur(rng.uniform(0, 0.9)))

    alpha = np.asarray(canvas, dtype=np.float32) / 255.0
    field = np.random.default_rng(rng.getrandbits(32)).uniform(0.7, 1.0, (4, max(2, w // 64)))
    pressure = (
        np.asarray(
            Image.fromarray((field * 255).astype(np.uint8)).resize(canvas.size, Image.BICUBIC),
            dtype=np.float32,
        )
        / 255.0
    )
    base = rng.uniform(195, 250)
    ink = rng.uniform(5, min(90.0, base - 110))  # keep at least ~110 levels of contrast
    paper = _paper(w, out_height, base, rng)
    out = paper - np.clip(alpha * pressure, 0, 1) * (paper - ink)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "L")


def pick_font(fonts: list[Font], text: str, rng: random.Random) -> Font | None:
    ok = [f for f in fonts if covers(f, text)]
    return rng.choice(ok) if ok else None


def synth_line(text: str, fonts: list[Font], rng: random.Random, out_height: int = OUT_HEIGHT):
    """Font choice + case variation + render. Returns (image, label) or None if no font fits.
    Caps-only fonts draw every letter as a capital, so their labels are upper case."""
    font = pick_font(fonts, text, rng)
    if font is None:
        return None
    st = font_stats(font, is_devanagari(text))
    label = text.upper() if st.caps_only else vary_case(text, rng, caps=not st.joined)
    if not covers(font, label):  # the capitals may be missing from the font
        if st.caps_only:
            return None
        label = text
    return render_line(label, font, rng, out_height, fonts=fonts), label


def require_raqm() -> None:
    """Devanagari needs complex shaping; without libraqm Pillow silently draws it wrong."""
    from PIL import features

    if not features.check("raqm"):
        raise RuntimeError(
            "Pillow has no libraqm, so Devanagari would be shaped wrongly. "
            "macOS: brew install fribidi harfbuzz; Linux: apt install libraqm0"
        )


def sample_sheet(lines: list[str], fonts: list[Font], seed: int = 0, width: int = 1600):
    """Stack rendered lines into one image (for eyeballing realism)."""
    rng = random.Random(seed)
    ims = []
    for text in lines:
        made = synth_line(text, fonts, rng)
        if made is None:
            continue
        im = made[0]
        if im.width > width:
            im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
        ims.append(im)
    sheet = Image.new("L", (width, sum(im.height + 12 for im in ims)), 255)
    y = 0
    for im in ims:
        sheet.paste(im, (0, y))
        y += im.height + 12
    return sheet


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--fonts", default="data/fonts")
    p.add_argument("--text", required=True, help="one line of text per line")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    lines = [
        ln.strip() for ln in Path(args.text).read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    sheet = sample_sheet(lines, load_fonts(args.fonts), args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    print(f"{len(lines)} lines -> {args.out}")


if __name__ == "__main__":
    main()
