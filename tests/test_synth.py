import random
import shutil
from pathlib import Path

import pytest

pytest.importorskip(
    "fontTools", reason="synthetic-data tests need fontTools: uv sync --inexact --extra synth"
)

from htr.data.manifest import read_manifest
from htr.synth.corpus import chunk, ngrams, protected_ngrams, select
from htr.synth.render import SCRIPT_FONTS, Font, load_fonts, render_line, synth_line, vary_case

LATIN_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
]


@pytest.fixture
def font_dir(tmp_path):
    src = next((Path(p) for p in LATIN_CANDIDATES if Path(p).exists()), None)
    if src is None:
        pytest.skip("no system Latin font found")
    d = tmp_path / "fonts"
    d.mkdir()
    shutil.copy(src, d / "plain.ttf")
    return d


def test_render_line_is_deterministic_and_inked(font_dir):
    font = load_fonts(font_dir)[0]
    a = render_line("Hello there, 42 quick foxes.", font, random.Random(7), out_height=96)
    b = render_line("Hello there, 42 quick foxes.", font, random.Random(7), out_height=96)
    assert a.mode == "L" and a.height == 96 and a.width > 3 * a.height
    assert a.tobytes() == b.tobytes()
    lo, hi = a.getextrema()
    assert lo < 120 < hi  # dark ink on light paper


def test_script_fonts_are_never_capitalised():
    rng = random.Random(0)
    assert all(vary_case("quiet words", rng, caps=False) != "QUIET WORDS" for _ in range(500))
    assert any(vary_case("quiet words", rng) == "QUIET WORDS" for _ in range(500))
    assert "dancingscript" in SCRIPT_FONTS


def test_synth_line_skips_text_no_font_covers(font_dir):
    fonts = load_fonts(font_dir)
    no_glyphs = Font(fonts[0].path, frozenset("abc"))
    assert synth_line("xyz", [no_glyphs], random.Random(0)) is None


def test_corpus_chunks_and_filters(tmp_path):
    rng = random.Random(0)
    para = " ".join(f"w{i}" for i in range(100))
    assert all(6 <= len(c.split()) <= 14 for c in chunk(para, rng))
    secret = tmp_path / "test.jsonl"
    secret.write_text('{"text": "the cat sat on the old red mat"}\n', encoding="utf-8")
    protect = protected_ngrams([secret])
    assert ngrams("the cat sat on the old") <= protect
    paras = [
        "well then the cat sat on the old red mat and nobody said a single word",
        "a perfectly ordinary line of plain words that should pass every filter",
        "this one has a forbidden character \u00e9 inside it and many more words",
    ]
    charset = set("abcdefghijklmnopqrstuvwxyz ")
    kept = list(select(paras, charset, protect, 100, random.Random(1)))
    assert kept and all(not (ngrams(k) & protect) and set(k) <= charset for k in kept)


def test_generate_writes_a_trainable_manifest(font_dir, tmp_path):
    from htr.synth.generate import generate

    out = tmp_path / "synth"
    lines = ["the river ran fast after the storm", "bring two pens and a notebook today"]
    meta = generate(lines, str(font_dir), out, "t", n=6, val=2, workers=1, height=64)
    assert meta["train"] == 4 and meta["val"] == 2
    samples = read_manifest(out / "train.jsonl")
    assert all((out / s.image).exists() and s.source == "synthetic:t" for s in samples)
    torch = pytest.importorskip("torch")
    from htr.recog.charset import Charset
    from htr.recog.data import LineDataset

    ds = LineDataset(out / "train.jsonl", Charset.from_texts(lines + [s.text for s in samples]), 64)
    assert isinstance(ds[0][0], torch.Tensor) and ds[0][0].shape[0] == 64


def test_piece_count_separates_joined_from_printed():
    import numpy as np

    from htr.synth.render import _pieces

    m = np.zeros((10, 30), dtype=bool)
    m[4, 2:28] = True  # one joined stroke
    assert _pieces(m) == 1
    m[4, 10] = m[4, 20] = False  # lift the pen twice
    assert _pieces(m) == 3
    m[0, 0] = True  # an i-dot touching nothing
    assert _pieces(m) == 4


def test_font_stats_measure_the_test_font(font_dir):
    from htr.synth.render import font_stats

    st = font_stats(load_fonts(font_dir)[0])  # a plain print font
    assert not st.caps_only and not st.joined and 20 < st.x_height < 100 and 0.05 < st.weight < 0.6


def test_corpus_maps_typography_instead_of_rejecting():
    from htr.synth.corpus import clean

    cs = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 \"'-.,")
    para = "The bridge \u2013 built in 1931 \u2013 carried \u201cheavy\u201d trams over the wide river every day."
    assert (
        clean(para)
        == 'The bridge - built in 1931 - carried "heavy" trams over the wide river every day.'
    )
    kept = list(select([para], cs, set(), 10, random.Random(0)))
    assert kept and all(set(k) <= cs for k in kept)
    hi = clean("\u091c\u0928\u0917\u0923\u0928\u093e 2011, \u0917\u093e\u0901\u0935", "hi")
    assert (
        hi
        == "\u091c\u0928\u0917\u0923\u0928\u093e \u0968\u0966\u0967\u0967 \u0917\u093e\u0901\u0935"
    )


def test_leak_filter_keeps_hindi_words_whole_and_guards_short_lines(tmp_path):
    from htr.synth.corpus import words

    assert words("\u0915\u093f\u0924\u093e\u092c \u0918\u0930\u0964") == [
        "\u0915\u093f\u0924\u093e\u092c",
        "\u0918\u0930",
    ]
    short = tmp_path / "short.jsonl"
    short.write_text('{"text": "the old red mat"}\n', encoding="utf-8")
    protect = protected_ngrams([short])
    para = "in the hall stood the old red mat that nobody ever cleaned at all"
    charset = set("abcdefghijklmnopqrstuvwxyz ")
    assert list(select([para], charset, protect, 10, random.Random(0))) == [] or all(
        "the old red mat" not in k for k in select([para], charset, protect, 10, random.Random(0))
    )


def test_generate_keeps_val_texts_out_of_train(font_dir, tmp_path):
    from htr.synth.generate import generate

    lines = [f"line number {w} of the test corpus" for w in "abcdefghijklmnopqrst"]
    generate(lines, str(font_dir), tmp_path / "g", "t", n=40, val=10, workers=1, height=48)
    val = {s.text.lower() for s in read_manifest(tmp_path / "g" / "val.jsonl")}
    train = {s.text.lower() for s in read_manifest(tmp_path / "g" / "train.jsonl")}
    assert val and train and not (val & train)
