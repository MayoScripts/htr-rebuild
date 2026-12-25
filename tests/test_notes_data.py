"""School notebooks, stitched student words, the label audit and the character report."""

import json
import random

import numpy as np
import pytest
from PIL import Image, ImageDraw

from htr.data import audit, notebooks, student_words
from htr.data.gnhk import Word, stacked
from htr.data.manifest import Sample, read_manifest, write_manifest
from htr.data.mix import mix
from htr.eval import inspect


def box(text, x, y, w=60, h=30):
    return Word(text, [(x, y), (x + w, y), (x + w, y + h), (x, y + h)])


def ann(kind, text, x, y, group, w=60, h=30):
    return {
        "category_id": kind,
        "group_id": group,
        "segmentation": [[x, y, x + w, y, x + w, y + h, x, y + h]],
        "attributes": {"translation": text},
    }


# ---------------------------------------------------------------- notebooks


def test_notebook_lines_keep_order_and_skip_ink_without_a_label():
    kinds = {0: "pupil_text", 1: "teacher_comment", 2: "paper"}
    anns = [
        ann(0, "world", 100, 10, 1),
        ann(0, "hello", 10, 10, 1),
        ann(0, "second", 10, 80, 2),
        ann(0, "row", 200, 80, 2),
        ann(1, "wrong!", 100, 80, 2),  # a remark inside the second row
        ann(0, "\u0434\u0430", 10, 150, 3),  # Russian
        ann(0, "\u0441at", 10, 220, 4),  # "cat" with a Cyrillic c
        ann(2, "", 0, 0, None),
    ]
    lines, skipped = notebooks.page_lines(anns, kinds)
    assert [[w.text for w in ln] for ln in lines] == [["hello", "world"], ["cat"]]
    assert skipped == 2
    assert all(w.text.isascii() for ln in lines for w in ln)


def test_paint_over_removes_the_neighbours_and_keeps_the_line():
    page = Image.new("L", (300, 120), 200)
    draw = ImageDraw.Draw(page)
    draw.rectangle((20, 20, 60, 40), fill=0)
    draw.rectangle((20, 60, 60, 80), fill=0)
    own, other = box("a", 15, 15, 60, 30), box("b", 15, 55, 60, 30)
    out = np.asarray(notebooks.paint_over(page, [other], [own]))
    assert out[30, 40] == 0
    assert out[56:86, 16:74].min() == 200
    assert np.asarray(page)[70, 40] == 0  # the page itself is untouched


def test_val_writers_are_whole_writers():
    names = [f"en_hw2022_{w:02d}_{k}.jpg" for w in range(1, 9) for k in range(3)]
    held = notebooks.val_writers(names)
    assert len(held) == 3 and held == notebooks.val_writers(names[::-1])
    assert notebooks.writer("en_hw2022_08_IMG_20211001_134309.jpg") == "08"


# ---------------------------------------------------------------- student words


@pytest.mark.parametrize(
    ("text", "expected"),
    [("ace", (1.0, 0.0)), ("The", (1.8, 0.0)), ("egg", (1.0, 0.7)), ("=", (1.1, -0.4))],
)
def test_extent(text, expected):
    assert student_words.extent(text) == expected


def test_stitch_puts_words_on_one_baseline():
    ink = [Image.new("L", (40, 20), 0), Image.new("L", (60, 36), 0)]  # "ace" and "The", no paper
    ims = []
    for im in ink:
        paper = Image.new("L", (im.width + 200, im.height), 255)
        paper.paste(im, (0, 0))
        ims.append(paper)
    out = np.asarray(student_words.stitch(ims, ["ace", "The"], random.Random(0)))
    rows = [np.flatnonzero((out[:, a:b] < 100).any(axis=1)) for a, b in ((0, 200), (250, 500))]
    x = 18  # about one x-height
    assert abs(rows[0][-1] - rows[1][-1]) < 0.5 * x  # same foot
    assert rows[0][0] > rows[1][0]  # the capital rises higher


def test_sideways_pages_are_left_out():
    upright = [Image.new("L", (90, 40), 255)] * 3
    turned = [im.rotate(90, expand=True) for im in upright]
    texts = ["flow", "graph", "2"]
    assert not student_words.sideways(upright, texts)
    assert student_words.sideways(turned, texts)
    assert student_words.stitch(turned, texts, random.Random(0)) is None


def test_choose_prefers_rare_characters_and_is_repeatable():
    from collections import Counter

    labels = {
        f"w{k}": [(f"w{k}_{i}.png", "the" if (i // 20) % 2 else "7") for i in range(200)]
        for k in range(5)
    }
    have = Counter({"t": 9000, "h": 9000, "e": 9000})
    pick = [student_words.choose(labels, 20, 10, have, 1.0, random.Random(1)) for _ in range(2)]
    assert pick[0] == pick[1]
    assert max(Counter(w for w, _ in pick[0]).values()) <= 10
    sevens = sum(t == "7" for _, run in pick[0] for _, t in run)
    assert sevens > 0.6 * sum(len(run) for _, run in pick[0])


def test_zip_directory_with_zip64(tmp_path):
    import zipfile

    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("top/w1/w1.csv", "image_filename,transcription\nw1_1.png,7\n")
        z.writestr("top/w1/w1_1.png", b"x" * 1000)
    raw = path.read_bytes()
    with zipfile.ZipFile(path) as z:
        start = z.start_dir
    found = student_words.parse_directory(raw[start : raw.rfind(b"PK\x05\x06")])
    offset, size, method = found["w1_1.png"]
    assert student_words.unpack(raw[offset:], size, method) == b"x" * 1000


# ---------------------------------------------------------------- GNHK rows, audit, mix


def test_stacked_rows_are_noticed():
    assert not stacked([box("one", 0, 0), box("two", 70, 4)])
    assert stacked([box("one", 0, 0), box("two", 5, 40)])


LONG = "we compared the cost of goods available for sale in both years"


@pytest.mark.parametrize(
    ("label", "a", "b", "why"),
    [
        # one wrong word is a fifth of a short line: the line as a whole is accused
        ("cost of available", "cost of goods available", "cost of goods available", "label"),
        ("Britain alone.", "British alone.", "Britsh alone.", "label"),
        ("the cat sat", "a dog ran off", "a dog ran off", "label"),
        # in a long line it takes the word by word look
        (LONG.replace("goods ", ""), LONG, LONG, "missing"),
        (LONG, LONG.replace("goods ", ""), LONG.replace("goods ", ""), "word"),
        (LONG, LONG.replace("goods", "gaads"), LONG.replace("goods", "gosds"), None),
        ("hello world again", "zq", "", "image"),
        ("a small mistake", "a smoll mistake", "a small mistoke", None),
    ],
)
def test_judge(label, a, b, why):
    found = audit.judge(label, a, b)
    assert (found and found[0]) == why


def test_audit_and_mix_drop(tmp_path):
    src = tmp_path / "d"
    texts = {"x1": "good line here", "x2": "cost of available"}
    samples = [Sample(i, f"{i}.png", t, "train", "latin", "t") for i, t in texts.items()]
    write_manifest(src / "train.jsonl", samples)
    write_manifest(src / "val.jsonl", samples[:1])
    reads = tmp_path / "r.jsonl"
    seen = {"x1": "good line here", "x2": "cost of goods available"}
    reads.write_text(
        "".join(json.dumps({"id": i, "text": t}) + "\n" for i, t in seen.items()), encoding="utf-8"
    )
    rows = audit.audit(src / "train.jsonl", [reads, reads])
    assert [r["id"] for r in rows] == ["x2"]
    drop = tmp_path / "drop.jsonl"
    drop.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    meta = mix(tmp_path / "m", [src], [src], drop=[drop])
    assert meta["dropped"] == 1 and meta["train"] == 1 and meta["val"] == 1
    assert [s.id for s in read_manifest(tmp_path / "m" / "train.jsonl")] == ["x1"]


# ---------------------------------------------------------------- the report


def test_align_and_tally():
    pairs = inspect.align("a 7b", "a 1bb")
    assert "".join(r for r, _ in pairs) == "a 7b" and "".join(h for _, h in pairs) == "a 1bb"
    t = inspect.tally(["a 7b", "=A"], ["a 1b", "A"])
    assert t["swaps"] == {("7", "1"): 1, ("=", ""): 1}
    s = inspect.summary(t)
    assert s["cer"] == pytest.approx(2 / 6)
    assert s["missed"]["digits"] == 1 and s["missed"]["maths"] == 1 and s["missed"]["capitals"] == 0


def test_report_page(tmp_path):
    Image.new("L", (80, 30), 220).save(tmp_path / "a.png")
    write_manifest(tmp_path / "v.jsonl", [Sample("a", "a.png", "x < 7", "val", "latin", "t")])
    for name, text in (("new", "x < 7"), ("old", "x < 1")):
        row = {"id": "a", "text": text, "confidence": 0.9}
        (tmp_path / f"{name}.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    run = tmp_path / "run"
    run.mkdir()
    epochs = [
        {"epoch": e, "val_cer": 0.5 / e, "train_loss": 1 / e, "seconds": 60,
         "train_cer_by_source": {"t": 0.1 / e}}
        for e in (1, 2, 3)
    ]  # fmt: skip
    (run / "metrics.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in epochs) + '{"epo', encoding="utf-8"
    )
    probes = [{"epoch": e, "probe": "notes", **inspect.probe_row(["x 7"], ["x 1"])} for e in (1, 2)]
    (run / "probes.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in probes), encoding="utf-8"
    )
    out = tmp_path / "r.html"
    files = [str(tmp_path / f) for f in ("v.jsonl", "new.jsonl", "old.jsonl")]
    inspect.main(["--set", "notes", *files, "--run", str(run), "--out", str(out)])
    page = out.read_text(encoding="utf-8")
    assert "Got better" in page and "x &lt; " in page and "data:image/jpeg" in page
    assert "http://" not in page and "https://" not in page
