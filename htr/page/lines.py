"""Classical line finder: a photo of a handwritten page in, one image per text line out.

No learned parts. Every step can be switched off or retuned through LineParams, and each is timed:

    cleanup  downscale to a working size; find the sheet when it lies on a darker surround and
             ignore ink off it; flatten the lighting (divide by a large median blur); binarise
             (Sauvola, or Otsu).
    deskew   the angle whose horizontal projection has the most variance, coarse then fine.
    lines    text height = the ink-weighted median component height; ruled lines and frame sides
             removed (straight strokes longer than any letter, also slightly tilted ones);
             connected components, size-filtered; the page cut into vertical strips; in each strip
             the smoothed horizontal projection's peaks are line centres; peaks of neighbouring
             strips at about the same height are joined into one centreline, so slanted and curved
             lines are followed piecewise; components too tall for text (words joined to a frame)
             are cut along the midlines between centrelines; each component goes to the nearest
             centreline; a line is split where its ink has a wide gap (a form's "Date ... Time").
    crop     each line is cut from the full-resolution photo along its own slant (lines of a
             few words: along the deskewed frame), with padding; ink of other lines that reaches
             into the crop is painted over.

Defaults were chosen on GNHK's validation pages, by page CER of the whole reader. The sheet finder
trades: on val it drops 80 of 3,188 words on pages in partial shadow,
and still lowers page CER, since a textured surround otherwise reads as many lines of junk.

Boxes are reported in pixels of the page as given (after its EXIF rotation): the extent of the
line's components, mapped back through the deskew and the downscale.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class LineParams:
    work_size: int = 1600  # long side of the working image, px
    flatten: bool = True
    flatten_frac: float = 0.03  # median-blur window, as a fraction of the long side
    binarize: str = "sauvola"  # or "otsu"
    sauvola_window: float = 1.5  # window, in estimated text heights (first pass: 1/40 page)
    sauvola_k: float = 0.2
    page_mask: str = "otsu"  # ignore ink off the sheet: "otsu", "ratio" or "off"
    page_ratio: float = 0.5  # "ratio": background is darker than this x the paper
    remove_rules: bool = True
    rule_len: float = 4.0  # min length of a horizontal rule, x text height
    vrule_len: float = 3.0  # min length of a vertical rule (frame sides), x text height
    rule_tol: int = 5  # px of drift across a rule that still counts as straight
    deskew: bool = True
    deskew_range: float = 10.0  # degrees either way
    min_comp_h: float = 0.35  # components shorter than this x median height are marks
    max_comp_h: float = 4.0  # taller ones are drawings or frames: not used for banding
    strips: int = 2
    smooth: float = 0.3  # profile smoothing sigma, x median height
    peak_rel: float = 0.15  # peak must reach this fraction of the strip's highest peak
    min_sep: float = 0.7  # min distance between line centres, x median height
    link_dist: float = 0.6  # max centre shift between neighbouring strips, x median height
    assign_dist: float = 1.0  # max distance of a component to its centreline, x median height
    split_gap: float = 2.5  # split a line at horizontal gaps wider than this x median height
    min_line_ink: float = 1.0  # drop lines narrower than this x median height
    line_slant: bool = True  # cut each line along its own slant (see _line_frame)
    slant_min_comps: int = 3  # a line needs this many core components to get its own slant
    slant_min_span: float = 6.0  # ... spread over this many x their median height
    # crop padding; units depend on line_slant (see _line_frame): with it, x the line's ink height;
    # without it, pad_y x the line's ink height and pad_x x the page's text height
    pad_y: float = 0.25
    pad_x: float = 0.4
    mask_others: bool = True  # paint over other lines' ink inside a crop
    normalize_crop: bool = False  # divide each crop by its paper tone (val: no gain)


@dataclass
class Line:
    box: list[float]  # x0, y0, x1, y1 on the input page
    crop: np.ndarray  # uint8 grayscale, dark ink on light paper
    levelled: list[float] = field(default_factory=list)  # x0, y0, x1, y1 on the deskewed page


@dataclass
class PageLines:
    lines: list[Line]
    angle: float  # degrees the page was rotated to level it
    seconds: dict[str, float] = field(default_factory=dict)
    debug: dict = field(default_factory=dict)


def sauvola(gray: np.ndarray, window: int, k: float, r: float = 128.0) -> np.ndarray:
    """Ink mask (True = ink) by Sauvola's local threshold, with box filters."""
    window = max(3, window | 1)
    g = gray.astype(np.float32)
    mean = cv2.boxFilter(g, -1, (window, window), borderType=cv2.BORDER_REFLECT)
    sq = cv2.boxFilter(g * g, -1, (window, window), borderType=cv2.BORDER_REFLECT)
    std = np.sqrt(np.maximum(sq - mean * mean, 0))
    return g < mean * (1 + k * (std / r - 1))


def _rotate(img: np.ndarray, angle: float, interp=cv2.INTER_NEAREST, border=0) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=interp, borderValue=border)


def skew_angle(ink: np.ndarray, limit: float) -> float:
    """Degrees to rotate (counter-clockwise, as cv2) so text rows become horizontal."""
    small = ink.astype(np.uint8)
    f = 800 / max(small.shape)
    if f < 1:
        small = cv2.resize(small, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)

    def score(a: float) -> float:
        prof = _rotate(small, a).sum(1, dtype=np.float64)
        return float(np.var(prof))

    best = max(np.arange(-limit, limit + 1e-6, 1.0), key=score)
    return float(max(np.arange(best - 1, best + 1 + 1e-6, 0.25), key=score))


def text_height(stats: np.ndarray) -> float:
    """Typical text height: the median component height weighted by ink, so that specks and
    small print, which outnumber words, do not set it."""
    hs, areas = stats[1:, cv2.CC_STAT_HEIGHT], stats[1:, cv2.CC_STAT_AREA]
    ok = (areas >= 20) & (hs >= 4)
    if not ok.any():
        return 10.0
    order = np.argsort(hs[ok])
    cum = np.cumsum(areas[ok][order])
    return float(hs[ok][order][np.searchsorted(cum, cum[-1] / 2)])


def remove_rules(ink: np.ndarray, med_h: float, p: LineParams) -> np.ndarray:
    """Remove ruled lines and frame sides: straight strokes longer than any letter. The ink is
    first smeared across the stroke by rule_tol px, so a slightly tilted rule still counts."""
    u = ink.astype(np.uint8)
    rect = cv2.MORPH_RECT
    hz = cv2.morphologyEx(
        cv2.dilate(u, np.ones((p.rule_tol, 1), np.uint8)), cv2.MORPH_OPEN,
        cv2.getStructuringElement(rect, (max(15, int(p.rule_len * med_h)), 1)),
    )  # fmt: skip
    vt = cv2.morphologyEx(
        cv2.dilate(u, np.ones((1, p.rule_tol), np.uint8)), cv2.MORPH_OPEN,
        cv2.getStructuringElement(rect, (1, max(15, int(p.vrule_len * med_h)))),
    )  # fmt: skip
    ink = ink & ((hz | vt) == 0)
    # tilted rules and frame sides (perspective): long straight segments at any angle
    segs = cv2.HoughLinesP(
        ink.astype(np.uint8), 1, np.pi / 360, threshold=int(p.vrule_len * med_h),
        minLineLength=int(p.vrule_len * med_h), maxLineGap=2,
    )  # fmt: skip
    if segs is not None:
        cut = np.zeros(ink.shape, np.uint8)
        for x0, y0, x1, y1 in segs.reshape(-1, 4):
            cv2.line(cut, (int(x0), int(y0)), (int(x1), int(y1)), 1, p.rule_tol)
        ink = ink & (cut == 0)
    return ink


def page_region(gray: np.ndarray, method: str = "ratio", ratio: float = 0.5) -> np.ndarray | None:
    """The sheet of paper, when it lies on a darker background: the convex hull of the largest
    bright region. None when there is no clear sheet (all paper, or no darker surround).
    "ratio": darker than ratio x the paper tone (90th percentile) is background; "otsu" splits
    at Otsu's threshold, which also cuts off paper in shadow (80 of 3,188 val words, vs 13)."""
    f = 400 / max(gray.shape)
    small = cv2.GaussianBlur(
        cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (7, 7), 0
    )
    if method == "otsu":
        _, bright = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    else:
        bright = ((small >= ratio * np.percentile(small, 90)) * 255).astype(np.uint8)
    # opening cuts bright texture (fibres, wood grain) off the sheet; writing on the sheet
    # leaves holes, which the convex hull below fills
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(bright, connectivity=4)
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    frac = st[k, cv2.CC_STAT_AREA] / bright.size
    if not 0.15 <= frac <= 0.97:
        return None
    pts = cv2.findNonZero((lab == k).astype(np.uint8))
    hull = np.zeros_like(bright)
    cv2.fillConvexPoly(hull, cv2.convexHull(pts), 255)
    inside, outside = small[hull > 0], small[hull == 0]
    if outside.size == 0 or float(np.median(inside)) - float(np.median(outside)) < 30:
        return None
    hull = cv2.dilate(hull, np.ones((5, 5), np.uint8))  # keep writing at the very edge
    return cv2.resize(hull, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST) > 0


def _peaks(profile: np.ndarray, min_sep: int, rel: float) -> list[int]:
    """Local maxima at least min_sep apart (higher first) and at least rel x the highest."""
    if profile.max() <= 0:
        return []
    cand = np.where(
        (profile[1:-1] >= profile[:-2]) & (profile[1:-1] > profile[2:])
        & (profile[1:-1] >= rel * profile.max())
    )[0] + 1  # fmt: skip
    keep: list[int] = []
    for i in sorted(cand, key=lambda k: -profile[k]):
        if all(abs(i - j) >= min_sep for j in keep):
            keep.append(int(i))
    return sorted(keep)


def _centrelines(core: np.ndarray, med_h: float, p: LineParams) -> list[list[tuple[float, float]]]:
    """Piecewise line centres: peaks per vertical strip, joined across neighbouring strips."""
    h, w = core.shape
    n = max(1, p.strips)
    edges = np.linspace(0, w, n + 1).astype(int)
    sigma = max(1.0, p.smooth * med_h)
    ks = int(sigma * 3) * 2 + 1
    per_strip = []
    for s in range(n):
        prof = core[:, edges[s] : edges[s + 1]].sum(1, dtype=np.float32)
        prof = cv2.GaussianBlur(prof.reshape(-1, 1), (1, ks), sigma).ravel()
        xc = (edges[s] + edges[s + 1]) / 2
        per_strip.append([(xc, float(y)) for y in _peaks(prof, int(p.min_sep * med_h), p.peak_rel)])
    chains: list[list[tuple[float, float]]] = []
    open_chains: list[list[tuple[float, float]]] = []  # ends in the previous strip
    for pts in per_strip:
        pairs = sorted(
            (abs(c[-1][1] - y), ci, pi)
            for ci, c in enumerate(open_chains)
            for pi, (_, y) in enumerate(pts)
            if abs(c[-1][1] - y) <= p.link_dist * med_h
        )
        used_c, used_p, nxt = set(), set(), []
        for _, ci, pi in pairs:
            if ci in used_c or pi in used_p:
                continue
            used_c.add(ci)
            used_p.add(pi)
            open_chains[ci].append(pts[pi])
            nxt.append(open_chains[ci])
        for pi, pt in enumerate(pts):
            if pi not in used_p:
                c = [pt]
                chains.append(c)
                nxt.append(c)
        open_chains = nxt
    return chains


def _y_at(chain: list[tuple[float, float]], x: float) -> float:
    xs, ys = [c[0] for c in chain], [c[1] for c in chain]
    return float(np.interp(x, xs, ys))


def _ink(labels: np.ndarray, stats: np.ndarray, i: int) -> np.ndarray:
    """Pixel coordinates (x, y) of component i: the top-left corner of each of its pixels."""
    x, y, w, h = stats[i, :4]
    ys, xs = np.nonzero(labels[y : y + h, x : x + w] == i)
    return np.column_stack([xs + x, ys + y]).astype(np.float64)


def _line_frame(g, labels, stats, cents, is_core, med_h: float, p: LineParams):
    """Where to cut one line, on the deskewed page: origin, unit axes u (along the line) and v
    (across it), and the extents along each, padded.

    line_slant: u follows the line's own slant, an ink-weighted fit through its core components'
    centres, clipped to +-15 deg, as GNHK's training crops follow each line. Only lines long enough
    to measure one get a slant (at least slant_min_comps core components spanning slant_min_span
    x their median height): over a word or two the fit follows letter shapes (an ascender next to
    a descender), not the line. Extents are those of the line's ink pixels projected on u and v,
    so a long word on a slanted line doesn't make the crop taller; padding is in units of the
    line's median ink height across v.
    Otherwise u is horizontal and the padding follows the page's text height (x) and the line's
    ink height (y). Both extents cover every component of the line, small marks included."""
    core = [i for i in g if is_core[i]]
    w = stats[core, cv2.CC_STAT_AREA].astype(np.float64)
    c = cents[core]
    o = (c * w[:, None]).sum(0) / w.sum()
    theta = 0.0
    if p.line_slant and len(core) >= p.slant_min_comps:
        h_box = float(np.median(stats[core, cv2.CC_STAT_HEIGHT]))
        dx, dy = c[:, 0] - o[0], c[:, 1] - o[1]
        sxx = (w * dx * dx).sum()
        if np.ptp(c[:, 0]) >= p.slant_min_span * h_box and sxx > 0:
            theta = float(np.clip(np.arctan((w * dx * dy).sum() / sxx), -0.26, 0.26))
    u = np.array([np.cos(theta), np.sin(theta)])
    v = np.array([-np.sin(theta), np.cos(theta)])
    ink = {i: _ink(labels, stats, i) - o for i in g}
    s = np.concatenate([q @ u for q in ink.values()])
    t = np.concatenate([q @ v for q in ink.values()])
    s0, s1, t0, t1 = s.min(), s.max() + 1, t.min(), t.max() + 1  # exact boxes when theta = 0
    if p.line_slant:
        h = float(np.median([np.ptp(ink[i] @ v) + 1 for i in core]))
        px, py = p.pad_x * h, p.pad_y * h
    else:
        px, py = p.pad_x * med_h, p.pad_y * (t1 - t0)
    return o, u, v, (s0 - px, s1 + px), (t0 - py, t1 + py)


def find_lines(
    gray: np.ndarray, p: LineParams | None = None, keep_debug: bool = False
) -> PageLines:
    """gray: uint8 page (H, W), dark ink on light paper, already EXIF-rotated."""
    p = p or LineParams()
    t = time.perf_counter()
    secs: dict[str, float] = {}
    H, W = gray.shape
    f = min(1.0, p.work_size / max(H, W))
    work = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else gray
    page = page_region(work, p.page_mask, p.page_ratio) if p.page_mask != "off" else None
    if p.flatten:
        k = max(3, int(p.flatten_frac * max(work.shape)) | 1)
        small = cv2.resize(work, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        bg = cv2.medianBlur(small, max(3, (k // 4) | 1))
        bg = cv2.resize(bg, (work.shape[1], work.shape[0]), interpolation=cv2.INTER_LINEAR)
        work = np.clip(work.astype(np.float32) / np.maximum(bg, 1) * 255, 0, 255).astype(np.uint8)
    if p.binarize == "otsu":
        _, b = cv2.threshold(work, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        ink = b.astype(bool)
    else:
        ink = sauvola(work, int(max(work.shape) / 40 * p.sauvola_window), p.sauvola_k)
    if page is not None:
        ink &= page
    secs["cleanup"] = time.perf_counter() - t

    t = time.perf_counter()
    angle = skew_angle(ink, p.deskew_range) if p.deskew else 0.0
    if angle:
        ink = _rotate(ink.astype(np.uint8), angle).astype(bool)
    secs["deskew"] = time.perf_counter() - t

    t = time.perf_counter()
    n, labels, stats, cents = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    med_h = text_height(stats)
    if p.remove_rules:  # after deskew, rules are level; their length is set by the text height
        ink = remove_rules(ink, med_h, p)
        n, labels, stats, cents = cv2.connectedComponentsWithStats(
            ink.astype(np.uint8), connectivity=8
        )
        med_h = text_height(stats)
    comp_h = stats[:, cv2.CC_STAT_HEIGHT]
    core_ids = [i for i in range(1, n) if p.min_comp_h * med_h <= comp_h[i] <= p.max_comp_h * med_h]
    core = np.isin(labels, core_ids)
    chains = _centrelines(core, med_h, p)
    big = [i for i in range(1, n) if comp_h[i] > p.max_comp_h * med_h]
    if big and len(chains) > 1:  # e.g. words joined to a frame: cut between lines, keep words
        xs = np.arange(ink.shape[1])
        ys = np.sort(
            np.stack([np.interp(xs, [c[0] for c in ch], [c[1] for c in ch]) for ch in chains]), 0
        )
        mids = np.round((ys[1:] + ys[:-1]) / 2).astype(int)  # (lines - 1, width)
        cut = np.zeros(ink.shape, bool)
        for row in mids:
            ok = (row >= 1) & (row < ink.shape[0] - 1)
            for dy in (-1, 0):
                cut[row[ok] + dy, xs[ok]] = True
        ink = ink & ~(np.isin(labels, big) & cut)
        n, labels, stats, cents = cv2.connectedComponentsWithStats(
            ink.astype(np.uint8), connectivity=8
        )
        comp_h = stats[:, cv2.CC_STAT_HEIGHT]
        core_ids = [
            i for i in range(1, n) if p.min_comp_h * med_h <= comp_h[i] <= p.max_comp_h * med_h
        ]
    is_core = np.zeros(n, bool)
    is_core[core_ids] = True
    members: dict[int, list[int]] = {c: [] for c in range(len(chains))}
    for i in range(1, n):
        if comp_h[i] > p.max_comp_h * med_h or not chains:
            continue
        cx, cy = cents[i]
        d = [abs(cy - _y_at(ch, cx)) for ch in chains]
        c = int(np.argmin(d))
        if d[c] <= p.assign_dist * med_h:
            members[c].append(i)
    left, width = stats[:, cv2.CC_STAT_LEFT], stats[:, cv2.CC_STAT_WIDTH]
    top = stats[:, cv2.CC_STAT_TOP]
    groups: list[list[int]] = []
    for ids in members.values():
        core_m = sorted((i for i in ids if is_core[i]), key=lambda i: left[i])
        chain_groups: list[list[int]] = []
        right = -1e9
        for i in core_m:  # split the centreline's words at wide gaps
            if not chain_groups or left[i] - right > p.split_gap * med_h:
                chain_groups.append([])
            chain_groups[-1].append(i)
            right = max(right, left[i] + width[i])
        for i in ids:  # marks (dots, commas) join the piece they sit in
            if is_core[i]:
                continue
            for g in chain_groups:
                gx0 = min(left[j] for j in g) - 0.5 * med_h
                gx1 = max(left[j] + width[j] for j in g) + 0.5 * med_h
                if gx0 <= cents[i][0] <= gx1:
                    g.append(i)
                    break
        groups += chain_groups
    owner = np.zeros(n, np.int32)  # component -> line number + 1
    found = []
    for g in groups:
        core_g = [i for i in g if is_core[i]]
        x0 = min(left[i] for i in g)
        x1 = max(left[i] + width[i] for i in g)
        if x1 - x0 < p.min_line_ink * med_h:
            continue
        y0 = min(top[i] for i in core_g)
        y1 = max(top[i] + comp_h[i] for i in core_g)
        found.append((g, [x0, y0, x1, y1]))
        owner[g] = len(found)
    secs["lines"] = time.perf_counter() - t

    t = time.perf_counter()
    wh, ww = ink.shape
    rot = cv2.getRotationMatrix2D((ww / 2, wh / 2), angle, 1.0)  # work -> deskewed
    inv = cv2.invertAffineTransform(rot)  # deskewed -> work
    lines = []
    for k, (g, (x0, y0, x1, y1)) in enumerate(found, start=1):
        # the crop's frame on the deskewed page: origin o, axes u (along the line) and v, extents
        o, u, v, (s0, s1), (t0, t1) = _line_frame(g, labels, stats, cents, is_core, med_h, p)
        # the box: the line's own components, mapped back to the page
        corners = np.array(
            [
                [stats[i, 0] + dx, stats[i, 1] + dy]
                for i in g
                for dx in (0, stats[i, 2])
                for dy in (0, stats[i, 3])
            ],
            np.float64,
        )
        page_pts = (corners @ inv[:, :2].T + inv[:, 2]) / f
        box = [*page_pts.min(0).tolist(), *page_pts.max(0).tolist()]
        # the crop, at page resolution: output (a, b) -> deskewed o + (s0 + a*f) u + (t0 + b*f) v
        # -> work (through inv) -> page (/ f)
        corner = o + s0 * u + t0 * v
        to_desk = np.array([[u[0] * f, v[0] * f, corner[0]], [u[1] * f, v[1] * f, corner[1]]])
        to_page = (
            np.hstack(
                [inv[:, :2] @ to_desk[:, :2], (inv[:, :2] @ to_desk[:, 2] + inv[:, 2])[:, None]]
            )
            / f
        )
        out_w = max(8, round((s1 - s0) / f))
        out_h = max(8, round((t1 - t0) / f))
        crop = cv2.warpAffine(
            gray, to_page, (out_w, out_h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE,
        )  # fmt: skip
        if p.normalize_crop:  # divide by the paper tone, column by column
            col = np.percentile(crop, 90, axis=0).astype(np.float32)
            col = cv2.GaussianBlur(col.reshape(1, -1), (0, 0), max(1.0, out_h / 2)).ravel()
            crop = np.clip(crop / np.maximum(col, 1) * 255, 0, 255).astype(np.uint8)
        if p.mask_others:
            sub = cv2.warpAffine(
                labels.astype(np.float32), to_desk, (out_w, out_h),
                flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0,
            ).astype(np.int32)  # fmt: skip
            foreign = (owner[sub] > 0) & (owner[sub] != k)
            if foreign.any():
                foreign = cv2.dilate(foreign.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                crop[foreign] = 255 if p.normalize_crop else int(np.percentile(crop, 90))
        lines.append(Line(box, crop, [x0 / f, y0 / f, x1 / f, y1 / f]))
    secs["crop"] = time.perf_counter() - t
    debug = {}
    if keep_debug:
        debug = {
            "ink": ink,
            "chains": chains,
            "med_h": med_h,
            "boxes_deskewed": [b for _, b in found],
        }
    return PageLines(lines, angle, secs, debug)
