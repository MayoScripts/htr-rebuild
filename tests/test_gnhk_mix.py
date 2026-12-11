import json

from PIL import Image

from htr.data.gnhk import Word, convert, crop_line, group_lines
from htr.data.manifest import Sample, read_manifest, write_manifest
from htr.data.mix import mix


def _w(text, x0, y0, w=60, h=30, slope=0.0):
    """A word box; with slope it is a parallelogram riding a slanted baseline."""
    y0 = y0 + slope * x0
    d = slope * w
    return Word(text, [(x0, y0), (x0 + w, y0 + d), (x0, y0 + h), (x0 + w, y0 + h + d)])


def test_words_chain_into_lines_in_reading_order():
    words = [
        _w("c", 220, 100),
        _w("a", 20, 100),
        _w("b", 120, 104),
        _w("d", 20, 200),
        _w("e", 115, 198),
    ]
    lines = [" ".join(w.text for w in ln) for ln in group_lines(words)]
    assert lines == ["a b c", "d e"]


def test_slanted_line_stays_one_line_and_crops_along_its_slant():
    words = [_w(t, 20 + 100 * i, 100, slope=0.1) for i, t in enumerate("abcd")]  # ~6 degrees
    (line,) = group_lines(words)
    page = Image.new("L", (700, 400), 255)
    crop = crop_line(page, line)
    assert crop.height < 80  # straightened: about one word tall, not the slanted bounding box


def test_mix_points_into_sources_without_copying(tmp_path):
    for name in ("a", "b"):
        d = tmp_path / name
        (d / "images" / "train").mkdir(parents=True)
        Image.new("L", (40, 16), 255).save(d / "images" / "train" / f"{name}.png")
        s = Sample(f"{name}-1", "images/train/" + f"{name}.png", "hi", "train", "latin")
        write_manifest(d / "train.jsonl", [s])
        write_manifest(d / "val.jsonl", [s])
    out = tmp_path / "mixed"
    meta = mix(out, [tmp_path / "a", tmp_path / "b"], [tmp_path / "a"])
    assert meta["train"] == 2 and meta["val"] == 1
    assert all((out / s.image).exists() for s in read_manifest(out / "train.jsonl"))
    assert json.loads((out / "DATASET.json").read_text(encoding="utf-8"))["val_from"][0].endswith(
        "a"
    )


def _page(folder, split, name, words):
    folder.mkdir(parents=True)
    Image.new("L", (400, 120), 255).save(folder / name)
    texts = [
        {
            "text": w.text,
            "polygon": [
                {"x": x, "y": y} for x, y in ((w.x0, 20), (w.x1, 20), (w.x1, 50), (w.x0, 50))
            ],
        }
        for w in words
    ]
    page = {"source-ref": name, "annotations": {"texts": texts}}
    (folder / f"{split}.manifest").write_text(json.dumps(page) + "\n", encoding="utf-8")


def test_gnhk_counts_stay_right_when_one_split_is_converted_again(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "gnhk"
    _page(raw / "train_data" / "train", "train", "a.png", [_w("hello", 20, 20)])
    _page(raw / "test_data" / "test", "test", "b.png", [_w("%math%", 20, 20)])
    keys = ("lines", "skipped_special", "pages", "train", "test")
    full = convert(raw, out)
    assert [full[k] for k in keys] == [1, 1, 2, 1, 0]
    again = convert(raw, out, only=("test",))
    assert {k: again[k] for k in keys} == {k: full[k] for k in keys}
