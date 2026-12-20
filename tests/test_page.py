"""Classical line finder and page reader on synthetic pages."""

import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from htr.page.lines import (  # noqa: E402
    LineParams,
    find_lines,
    page_region,
    remove_rules,
    sauvola,
    skew_angle,
)

TEXT = ["the quick brown fox", "jumps over the lazy", "dog and runs away", "into the dark wood"]


def _page(angle=0.0, rules=False, background=None, size=(1400, 1000)):
    """White page, four lines of large text, optionally ruled, rotated and on a dark surround."""
    h, w = size
    img = np.full((h, w), 235, np.uint8)
    for k, t in enumerate(TEXT):
        y = 300 + k * 140
        if rules:
            cv2.line(img, (40, y + 12), (w - 40, y + 12), 150, 2)
        cv2.putText(img, t, (120, y), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 30, 6)
    if angle:
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        img = cv2.warpAffine(img, m, (w, h), borderValue=235)
    if background is not None:
        big = np.full((h + 400, w + 400), background, np.uint8)
        rng = np.random.default_rng(0)
        big = np.clip(big + rng.normal(0, 25, big.shape), 0, 255).astype(np.uint8)
        big[200 : 200 + h, 200 : 200 + w] = img
        img = big
    return img


def _ys(found):
    return sorted((ln.box[1] + ln.box[3]) / 2 for ln in found.lines)


def test_four_lines_found_level_page():
    found = find_lines(_page())
    assert len(found.lines) == 4
    assert all(ln.crop.ndim == 2 and ln.crop.dtype == np.uint8 for ln in found.lines)
    # each box covers its line: centres about 140 px apart, near the text rows
    ys = _ys(found)
    assert np.allclose(np.diff(ys), 140, atol=20)


@pytest.mark.parametrize("angle", [-4.0, 3.0])
def test_tilted_page_is_levelled(angle):
    found = find_lines(_page(angle=angle))
    assert abs(found.angle + angle) <= 0.5  # the correction: opposite to the tilt
    assert len(found.lines) == 4


def test_ruled_page_rules_do_not_become_lines():
    found = find_lines(_page(rules=True))
    assert len(found.lines) == 4
    assert all(ln.box[2] - ln.box[0] < 900 for ln in found.lines)  # rules span 920 px


def test_dark_surround_is_masked():
    img = _page(background=60)
    mask = page_region(cv2.resize(img, None, fx=0.5, fy=0.5))
    assert mask is not None and 0.4 < mask.mean() < 0.8
    assert page_region(_page()) is None  # all paper: no mask
    found = find_lines(img)
    assert len(found.lines) == 4


def test_boxes_map_back_to_the_input_page():
    img = _page(angle=3.0)
    found = find_lines(img, LineParams(work_size=700))  # downscaled 2x inside
    for ln in found.lines:
        x0, y0, x1, y1 = map(int, ln.box)
        assert 0 <= x0 < x1 <= img.shape[1] and 0 <= y0 < y1 <= img.shape[0]
        assert (img[y0:y1, x0:x1] < 100).mean() > 0.03  # ink inside


def test_building_blocks():
    img = _page(rules=True)
    ink = sauvola(img, 61, 0.2)
    assert ink.mean() < 0.2
    assert abs(skew_angle(ink, 10)) <= 0.25
    cleaned = remove_rules(ink, 40.0, LineParams())
    assert cleaned.sum() < ink.sum()
    row = 300 + 12
    assert ink[row, 40:100].any() and not cleaned[row, 40:100].any()  # rule left of the text


def test_reader_and_cli_end_to_end(tmp_path):
    torch = pytest.importorskip("torch")
    from htr.eval.page import GTLine, Page, write_pages
    from htr.page.__main__ import main
    from htr.recog.charset import Charset
    from htr.recog.model import CRNN

    chars = Charset.from_texts(TEXT)
    model = CRNN(len(chars), height=32, hidden=16)
    ckpt = tmp_path / "m.pt"
    torch.save(
        {"model": model.state_dict(), "charset": chars.chars, "epoch": 1,
         "config": {"height": 32, "hidden": 16}},
        ckpt,
    )  # fmt: skip
    cv2.imwrite(str(tmp_path / "p.png"), _page())
    lines = []
    for k, t in enumerate(TEXT):  # the boxes _page draws the text in
        (tw, th), base = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 2.0, 6)
        y = 300 + k * 140
        lines.append(GTLine(t, [120, y - th, 120 + tw, y + base]))
    write_pages(tmp_path / "pages.jsonl", [Page("p", "p.png", lines, False)])
    out = tmp_path / "pred.jsonl"
    main(["--pages", str(tmp_path / "pages.jsonl"), "--ckpt", str(ckpt), "--out", str(out)])
    pred = json.loads(out.read_text(encoding="utf-8"))
    assert len(pred["lines"]) == 4
    assert {"load", "cleanup", "lines", "recognition", "decode", "total"} <= set(pred["seconds"])
    score = json.loads((tmp_path / "pred-score.json").read_text(encoding="utf-8"))
    assert score["clean"]["n_pages"] == 1 and score["clean"]["line_recall_0.5"] == 1.0
    assert score["prediction_run"]["batch_size"] == 1


def _slanted_words(img, deg, widths, thick=30, gap=40, start=(150, 1050), ink=30, dots=True):
    """Draw "words" (filled bars thick px across) on a line climbing at deg, each with a small
    square dot above its left end (on the side the text's top is), into img (modified)."""
    a = np.radians(deg)
    u, v = np.array([np.cos(a), -np.sin(a)]), np.array([np.sin(a), np.cos(a)])  # image y is down
    pos = np.array(start, float)
    for w in widths:
        quad = [pos - v * thick / 2, pos + u * w - v * thick / 2, pos + u * w + v * thick / 2]
        quad.append(pos + v * thick / 2)
        cv2.fillPoly(img, [np.round(quad).astype(np.int32)], ink)
        if dots:
            d = pos + u * 8 - v * (thick / 2 + 14)
            cv2.rectangle(img, tuple((d - 5).astype(int)), tuple((d + 5).astype(int)), ink, -1)
        pos = pos + u * (w + gap)
    return img


def _frame_of(img, **kw):
    from htr.page.lines import _line_frame

    n, labels, stats, cents = cv2.connectedComponentsWithStats((img < 128).astype(np.uint8))
    is_core = stats[:, cv2.CC_STAT_AREA] > 200
    return _line_frame(list(range(1, n)), labels, stats, cents, is_core, 30.0, LineParams(**kw))


@pytest.mark.parametrize("deg", [4.0, -6.0])
def test_line_frame_follows_the_slope_and_not_the_word_length(deg):
    heights = []
    for w in (40, 160):
        img = _slanted_words(np.full((900, 1600), 235, np.uint8), deg, [w] * 5, start=(100, 450))
        o, u, v, (s0, s1), (t0, t1) = _frame_of(img)
        # image y runs down, so a line climbing at deg has u at -deg
        assert np.degrees(np.arctan2(u[1], u[0])) == pytest.approx(-deg, abs=0.5)
        assert abs(u @ v) < 1e-9 and s1 - s0 > 5 * w
        heights.append(t1 - t0)
    # bars 30 across + dots 24 above + padding 2 x 0.25 x 30: the same for short and long words
    # (projecting bounding boxes instead of ink would add ~2 x 160 x sin(deg))
    assert heights[0] == pytest.approx(heights[1], abs=3) and 60 < heights[0] < 80
    _, u, *_ = _frame_of(img, line_slant=False)
    assert u.tolist() == [1.0, 0.0]


def test_a_word_or_two_gets_no_slant_of_its_own():
    img = _slanted_words(np.full((600, 900), 235, np.uint8), 12.0, [60, 60], start=(100, 300))
    _, u, *_ = _frame_of(img)  # 2 core components: an ascender next to a descender looks like this
    assert u.tolist() == [1.0, 0.0]


def _fifth_line(deg):
    """_page() plus a fifth line of text below the others, rotated by deg about its middle."""
    page = _page()
    line = np.full_like(page, 235)
    cv2.putText(line, "jumps over a lazy dog", (120, 1150), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 30, 6)
    rot = cv2.getRotationMatrix2D((520, 1130), deg, 1.0)
    return np.minimum(page, cv2.warpAffine(line, rot, page.shape[::-1], borderValue=235))


def _fifth(page):
    found = find_lines(page)
    assert abs(found.angle) <= 0.5  # the page itself stays level
    (ln,) = [ln for ln in found.lines if (ln.box[1] + ln.box[3]) / 2 > 950]
    return ln


def _tilt(crop):
    """Mean ink row in the left quarter minus that in the right quarter, px."""
    rows, cols = np.nonzero(crop < 128)
    q = (cols.max() - cols.min()) / 4
    return rows[cols < cols.min() + q].mean() - rows[cols > cols.max() - q].mean()


def test_slanted_line_on_a_level_page_is_cut_level_and_upright():
    # 2 deg: steeper lines are split where neighbouring strips' centrelines don't link
    slanted = _fifth(_fifth_line(2.0)).crop
    # reference: the same line drawn level, sliced straight from the page around its box (the
    # box doesn't go through the crop mapping under test)
    flat = _fifth_line(0.0)
    x0, y0, x1, y1 = np.round(_fifth(flat).box).astype(int)
    level = flat[y0 - 10 : y1 + 10, x0 - 15 : x1 + 15]
    assert slanted.shape[1] > 5 * slanted.shape[0]
    assert (slanted < 128).sum() == pytest.approx((level < 128).sum(), rel=0.1)  # all its ink
    # level: the same left-right offset as the level line (cut along the page: ~13 px more)
    assert abs(_tilt(slanted) - _tilt(level)) < 3
    # upright, not mirrored: it matches the level line better as is than flipped
    ref = cv2.resize(level, slanted.shape[::-1]).astype(np.float32)

    def ncc(a):
        a = a.astype(np.float32)
        return float(((a - a.mean()) * (ref - ref.mean())).sum() / (a.std() * ref.std() * a.size))

    assert ncc(slanted) > 0.8, ncc(slanted)
    assert ncc(slanted) > ncc(slanted[::-1]) + 0.15 and ncc(slanted) > ncc(slanted[:, ::-1]) + 0.15
