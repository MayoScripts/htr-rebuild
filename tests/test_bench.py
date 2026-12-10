import json

import pytest

torch = pytest.importorskip("torch")

from PIL import Image, ImageDraw

from htr.data.manifest import write_manifest
from htr.data.prepare import export_split
from htr.recog import bench


def _text_image(text):
    im = Image.new("RGB", (12 + 7 * len(text), 24), "white")
    ImageDraw.Draw(im).text((4, 6), text, fill="black")
    return {"image": im, "text": text}


@pytest.fixture
def manifest(tmp_path):
    words = ["cab", "bad", "dab", "add", "a long line of text"]
    path = tmp_path / "val.jsonl"
    write_manifest(
        path,
        export_split(
            [_text_image(w) for w in words], tmp_path, "tiny", "val", "latin", "synthetic"
        ),
    )
    return path


def test_export_sample_roundtrip(manifest, tmp_path):
    out = tmp_path / "s.npz"
    assert bench.export_sample(str(manifest), str(out), n=3, seed=0) == 3
    ids, blobs = bench.load_sample(str(out))
    assert len(ids) == len(blobs) == 3 and len(set(ids)) == 3
    assert all(b[:8] == b"\x89PNG\r\n\x1a\n" for b in blobs)  # original files, byte for byte


@pytest.mark.parametrize("stride", [2, 4])
def test_bench_untrained_model_cli(manifest, tmp_path, capsys, stride):
    sample, out = tmp_path / "s.npz", tmp_path / "r.json"
    bench.main(["--export-sample", str(sample), "--manifest", str(manifest), "--n", "5"])
    bench.main(
        ["--sample", str(sample), "--width-stride", str(stride), "--warmup", "1",
         "--threads", "1", "--json", str(out)]
    )  # fmt: skip
    r = json.loads(out.read_text(encoding="utf-8"))
    assert r["lines"] == 5 and r["width_stride"] == stride and r["threads"] == 1
    for stage in ("pre", "forward", "decode", "total"):
        assert 0 < r["ms"][stage]["p50"] <= r["ms"][stage]["p90"] <= r["ms"][stage]["max"]
    assert r["ms"]["total"]["mean"] == pytest.approx(
        sum(r["ms"][s]["mean"] for s in ("pre", "forward", "decode"))
    )
    assert "gate p90 total" in capsys.readouterr().out
