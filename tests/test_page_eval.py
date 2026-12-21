"""Page-level scoring: toy pages with known errors."""

import json

import numpy as np
import pytest

from htr.eval.page import (
    GTLine,
    Page,
    bag_of_words,
    blank_regions,
    evaluate_pages,
    gnhk_pages,
    iou,
    match_lines,
    page_norm,
    reading_order,
    score_page,
    strip_markup,
    summarize,
    write_pages,
)

LINES = [
    GTLine("The cat sat.", [10, 10, 200, 40]),
    GTLine("on the mat", [10, 60, 180, 90]),
    GTLine("all day long", [10, 110, 220, 140]),
]


def _page(flagged=False):
    return Page("p1", "p1.jpg", list(LINES), flagged)


def _pred(lines):
    return {"id": "p1", "text": "\n".join(t for t, _ in lines), "lines": [
        {"text": t, "box": b} for t, b in lines
    ]}  # fmt: skip


def test_perfect_page():
    r = score_page(_page(), _pred([(ln.text, ln.box) for ln in LINES]))
    assert r["page_cer"] == 0
    assert r["words_missing"] == r["words_extra"] == 0
    assert r["matched_0.5"] == 3 and r["pred_lines"] == 3


def test_newlines_and_spacing_do_not_count():
    pred = {"id": "p1", "text": "The cat sat .  on the\n\nmat all day long"}
    assert score_page(_page(), pred)["page_cer"] == 0


def test_swapped_lines_cost_characters_but_not_words():
    lines = [(ln.text, ln.box) for ln in LINES]
    lines[1], lines[2] = lines[2], lines[1]
    r = score_page(_page(), _pred(lines))
    assert r["page_cer"] > 0
    assert r["words_missing"] == r["words_extra"] == 0
    assert r["matched_0.5"] == 3  # boxes still match, order aside


def test_missing_line():
    lines = [(ln.text, ln.box) for ln in LINES[:2]]
    r = score_page(_page(), _pred(lines))
    assert r["words_missing"] == 3 and r["words_extra"] == 0
    assert r["char_edits"] == len(" all day long")
    s = summarize([r])
    assert s["line_recall_0.5"] == pytest.approx(2 / 3)
    assert s["line_precision_0.5"] == 1


def test_split_line_fails_iou_05_but_not_03():
    # the first line found as two halves: neither half overlaps the whole by 0.5
    a, b = [10, 10, 100, 40], [110, 10, 200, 40]  # IoU 0.47 each
    lines = [("The cat", a), ("sat.", b)] + [(ln.text, ln.box) for ln in LINES[1:]]
    r = score_page(_page(), _pred(lines))
    assert r["page_cer"] == 0
    assert r["matched_0.5"] == 2  # only the two other lines
    assert r["pred_lines"] == 4
    assert r["matched_0.3"] == 3


def test_missing_prediction_is_a_full_miss():
    r = score_page(_page(), None)
    assert r["page_cer"] == 1 and not r["predicted"]
    assert "pred_lines" not in r


def test_bag_of_words_counts_duplicates():
    assert bag_of_words("a a b", "a b b c") == (1, 2, 3)


def test_iou_and_one_to_one_matching():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1
    assert iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3)
    # two predictions on one ground-truth line: only one may match
    assert match_lines([[0, 0, 10, 10]], [[0, 0, 10, 10], [0, 0, 10, 9]], 0.5) == 1


def test_reading_order_bands_then_left_to_right():
    boxes = [[300, 12, 400, 42], [10, 60, 200, 90], [10, 10, 200, 40]]
    assert reading_order(boxes) == [2, 0, 1]


def test_reading_order_on_a_tilted_page():
    # one line rising 10% left to right, in two pieces, and the line below its left half
    boxes = [[0, 0, 200, 20], [800, 80, 1000, 100], [0, 30, 200, 50]]
    centres = [(100, 10), (900, 90), (100, 40)]
    assert reading_order(boxes, 0.0, centres, [20] * 3) == [0, 2, 1]  # untilted: scrambled
    assert reading_order(boxes, 0.1, centres, [20] * 3) == [0, 1, 2]


def test_strip_markup():
    text, removed = strip_markup("# Notes\n- **milk** and eggs\n1. bread\n| a | b |\n|---|---|")
    assert page_norm(text) == "Notes milk and eggs bread a b"
    assert removed["headings"] == 1 and removed["list markers"] == 2


def test_evaluate_pages_groups_flagged(tmp_path):
    flagged = Page("p2", "p2.jpg", [GTLine("x y", [0, 0, 10, 10])], True)
    write_pages(tmp_path / "pages.jsonl", [_page(), flagged])
    preds = [
        {**_pred([(ln.text, ln.box) for ln in LINES]), "seconds": {"lines": 0.1, "total": 1.0}},
        {"id": "p2", "text": "x", "seconds": {"lines": 0.2, "total": 2.0}},
    ]
    (tmp_path / "pred.jsonl").write_text(
        "".join(json.dumps(p) + "\n" for p in preds), encoding="utf-8"
    )
    r = evaluate_pages(tmp_path / "pages.jsonl", tmp_path / "pred.jsonl")
    assert r["clean"]["n_pages"] == 1 and r["clean"]["page_cer"] == 0
    assert r["flagged"]["n_pages"] == 1 and r["flagged"]["page_cer"] == pytest.approx(2 / 3)
    assert r["all"]["n_pages"] == 2
    assert r["seconds_per_page"]["total"]["p50"] == 2.0  # first page is warm-up


def _z(x0, y0, x1, y1):
    """A box's corners in GNHK's order: a Z, not a loop."""
    return [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]


def test_blanking_removes_the_region_and_nothing_else():
    pytest.importorskip("cv2")
    page = np.full((200, 300), 230, np.uint8)
    page[40:60, 40:120:2] = 20  # a formula, no label
    page[40:60, 160:240:2] = 20  # a word
    out = blank_regions(page, [_z(35, 35, 125, 65)])
    assert out[35:66, 35:126].min() == 230  # all of it: a bow-tie would leave ink at the sides
    assert (out[:, 126:] == page[:, 126:]).all()
    assert page[50, 40] == 20  # the input is not changed


def test_blanking_spares_a_word_the_region_overlaps():
    pytest.importorskip("cv2")
    page = np.full((100, 300, 3), 230, np.uint8)
    page[40:60, 40:200:2] = 20
    out = blank_regions(page, [_z(30, 30, 150, 70)], keep=[_z(100, 35, 200, 65)])
    assert out[30:71, 30:99].min() == 230
    assert (out[35:66, 100:201] == page[35:66, 100:201]).all()


def test_blanked_pages_give_every_reader_the_same_ink(tmp_path):
    """Whether or not a system can read the formula, its page looks the same once blanked."""
    pytest.importorskip("cv2")
    from PIL import Image

    sub = tmp_path / "raw/test_data/test"
    sub.mkdir(parents=True)
    names = {"clean.jpg": False, "formula.jpg": True, "no-formula.jpg": True}
    rows = []
    for name, flagged in names.items():
        a = np.full((200, 300), 230, np.uint8)
        a[40:60, 160:240:2] = 20
        if name == "formula.jpg":
            a[40:60, 40:120:2] = 20
        Image.fromarray(a).save(sub / name, quality=100)
        words = [("word", _z(155, 35, 245, 65))] + [("%math%", _z(30, 30, 130, 70))] * flagged
        texts = [{"text": t, "polygon": [{"x": x, "y": y} for x, y in q]} for t, q in words]
        rows.append({"source-ref": name, "annotations": {"texts": texts}})
    (sub / "test.manifest").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    pages = {p.id: p for p in gnhk_pages(tmp_path / "raw", "test", tmp_path, tmp_path / "blanked")}
    assert pages["clean"].image == "raw/test_data/test/clean.jpg"
    assert pages["formula"].image == "blanked/formula.jpg"
    assert pages["formula"].text == "word"
    a, b = (np.asarray(Image.open(tmp_path / pages[k].image)) for k in ("formula", "no-formula"))
    assert np.abs(a.astype(int) - b.astype(int)).max() <= 12  # JPEG noise only
    assert a[30:71, 30:131].min() > 200


def test_either_accepted_reading_order_scores_as_correct():
    page = _page()
    page.meta["also_accept"] = ["The cat sat.\nall day long\non the mat"]
    rows, columns = "The cat sat. on the mat all day long", "The cat sat. all day long on the mat"
    assert score_page(page, {"text": rows})["page_cer"] == 0
    r = score_page(page, {"text": columns})
    assert r["page_cer"] == 0 and r["reading_order"] == 1
    assert score_page(page, {"text": "all day long The cat sat. on the mat"})["page_cer"] > 0


def test_pages_with_the_official_lines(tmp_path):
    from PIL import Image

    sub = tmp_path / "raw/test_data/test"
    sub.mkdir(parents=True)
    Image.new("L", (400, 200), 230).save(sub / "a.jpg")
    boxes = {"left": (10, 10, 80, 40), "list": (10, 60, 80, 90), "right": (90, 10, 160, 40)}
    number = {"left": 0, "list": 1, "right": 2}  # two columns, close enough to chain into a row
    texts = [
        {"text": t, "polygon": [{"x": x, "y": y} for x, y in _z(*b)]} for t, b in boxes.items()
    ]
    row = {"source-ref": "a.jpg", "annotations": {"texts": texts}}
    (sub / "test.manifest").write_text(json.dumps(row), encoding="utf-8")

    def loop(b):
        corners = [(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])]
        return {f"{a}{k}": v for k, p in enumerate(corners) for a, v in zip("xy", p, strict=True)}

    words = [
        {"text": t, "polygon": loop(b), "line_idx": number[t], "type": "H"}
        for t, b in boxes.items()
    ]
    index = tmp_path / "index.jsonl"
    index.write_text(json.dumps({"image": "a.jpg", "words": words}), encoding="utf-8")
    (rebuilt,) = gnhk_pages(tmp_path / "raw", "test", tmp_path)
    (page,) = gnhk_pages(tmp_path / "raw", "test", tmp_path, line_index=index)
    assert [ln.text for ln in rebuilt.lines] == ["left right", "list"]
    assert [ln.text for ln in page.lines] == ["left", "right", "list"]  # rows
    assert page.meta["also_accept"] == ["left\nlist\nright"]  # the annotators' order
    index.write_text(json.dumps({"image": "a.jpg", "words": words[:2]}), encoding="utf-8")
    with pytest.raises(ValueError, match="right"):
        gnhk_pages(tmp_path / "raw", "test", tmp_path, line_index=index)
