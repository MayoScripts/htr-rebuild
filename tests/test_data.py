import pytest
from PIL import Image

from htr.data.manifest import Sample, read_manifest, summarize, write_manifest
from htr.data.prepare import export_split


def _rows(texts):
    return [{"image": Image.new("RGB", (40, 12), "white"), "text": t} for t in texts]


def test_manifest_roundtrip(tmp_path):
    samples = [Sample("a-1", "images/x/a-1.png", "hello", "test", "latin", "src")]
    write_manifest(tmp_path / "test.jsonl", samples)
    assert read_manifest(tmp_path / "test.jsonl") == samples


def test_manifest_keeps_devanagari_readable(tmp_path):
    write_manifest(tmp_path / "m.jsonl", [Sample("h-1", "i.png", "कमल", "test", "devanagari")])
    assert "कमल" in (tmp_path / "m.jsonl").read_text(encoding="utf-8")


def test_duplicate_ids_rejected(tmp_path):
    s = Sample("dup", "i.png", "x", "test", "latin")
    write_manifest(tmp_path / "m.jsonl", [s, s])
    with pytest.raises(ValueError, match="duplicate"):
        read_manifest(tmp_path / "m.jsonl")


def test_bad_line_reports_location(tmp_path):
    (tmp_path / "m.jsonl").write_text('{"id": "a"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=":1:"):
        read_manifest(tmp_path / "m.jsonl")


def test_export_split_writes_grayscale_pngs_and_samples(tmp_path):
    samples = export_split(_rows(["one", "two"]), tmp_path, "iam", "test", "latin", "repo")
    assert [s.id for s in samples] == ["iam-test-000000", "iam-test-000001"]
    with Image.open(samples[0].image_path(tmp_path)) as img:
        assert img.mode == "L" and img.size == (40, 12)
    assert samples[1].text == "two" and samples[1].source == "repo"


def test_export_split_respects_limit(tmp_path):
    assert (
        len(export_split(_rows(["a", "b", "c"]), tmp_path, "n", "train", "latin", "r", limit=2))
        == 2
    )


def test_summarize():
    stats = summarize([Sample("1", "i", "ab", "t", "latin"), Sample("2", "i", "abc", "t", "latin")])
    assert stats["n"] == 2 and stats["chars_total"] == 5 and stats["charset"] == "abc"
