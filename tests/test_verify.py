from PIL import Image, ImageDraw

from htr.data.manifest import write_manifest
from htr.data.prepare import export_split
from htr.data.verify import expected_char, verify


def _noisy(text):
    im = Image.new("L", (60, 20), 255)
    ImageDraw.Draw(im).text((2, 4), text, fill=0)  # distinct, non-blank images
    return {"image": im, "text": text}


def test_expected_char():
    assert expected_char("a", "latin") and not expected_char("क", "latin")
    assert expected_char("क", "devanagari") and expected_char("-", "devanagari")
    assert not expected_char("a", "devanagari")


def test_clean_dataset_passes(tmp_path):
    for split, words in [("train", ["ab", "cd"]), ("val", ["ef"]), ("test", ["gh"])]:
        write_manifest(
            tmp_path / f"{split}.jsonl",
            export_split([_noisy(w) for w in words], tmp_path, "t", split, "latin", "r"),
        )
    r = verify(tmp_path, workers=1)
    assert r["passed"] and r["cross_split_duplicate_images"] == {}


def test_cross_split_duplicate_is_a_failure(tmp_path):
    for split in ("train", "val", "test"):
        write_manifest(
            tmp_path / f"{split}.jsonl",
            export_split([_noisy("same")], tmp_path, "t", split, "latin", "r"),
        )
    r = verify(tmp_path, workers=1)
    assert not r["passed"] and any("leak" in f for f in r["failures"])
