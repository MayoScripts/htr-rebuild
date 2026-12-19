"""Character n-gram LM + CTC beam search (numpy only, fast)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from htr.recog.lm import CharNGramLM, ctc_beam_search, tune

TEXTS = [
    "the cat sat on the mat",
    "the dog ate the bone",
    "then there was the end",
    "a cat and the hat",
] * 5
CHARS = sorted(set("".join(TEXTS)) | {"b", "z"})


@pytest.fixture(scope="module")
def lm() -> CharNGramLM:
    return CharNGramLM.train(TEXTS, order=4)


def _matrix(frames: list[dict[str, float]], chars: list[str]) -> np.ndarray:
    """Build (T, C) log-probs: each frame maps symbols ("-" = blank) to probability."""
    idx = {c: i + 1 for i, c in enumerate(chars)}
    idx["-"] = 0
    m = np.full((len(frames), len(chars) + 1), 1e-4)
    for t, f in enumerate(frames):
        for sym, p in f.items():
            m[t, idx[sym]] = p
    m /= m.sum(axis=1, keepdims=True)
    return np.log(m)


def _greedy(lp: np.ndarray, chars: list[str]) -> str:
    out, prev = [], 0
    for i in lp.argmax(axis=1):
        if i != prev and i != 0:
            out.append(chars[i - 1])
        prev = i
    return "".join(out)


@pytest.mark.parametrize("context", ["", "t", "th", "the c", "xyzq", "zzzzzzzz", "on the m"])
def test_probabilities_normalize(lm, context):
    support = [*lm.vocab, CharNGramLM.EOS]
    total = sum(math.exp(lm.logprob(context, c)) for c in support)
    assert abs(total - 1.0) < 1e-6


def test_unseen_char_finite(lm):
    lp = lm.logprob("the ", "Q")
    assert math.isfinite(lp)
    assert lp < lm.logprob("the ", "c")


def test_save_load_roundtrip(lm, tmp_path):
    path = tmp_path / "sub" / "lm.json.gz"
    lm.save(path)
    lm2 = CharNGramLM.load(path)
    assert lm2.order == lm.order and lm2.vocab == lm.vocab
    for ctx in ["", "th", "the c", "xyz", "and the h"]:
        for c in [*lm.vocab, CharNGramLM.EOS, "Q"]:
            assert lm2.logprob(ctx, c) == lm.logprob(ctx, c)


def test_beam_without_lm_matches_greedy():
    chars = list("abc ")
    seq = ["a", "a", "-", "a", "b", "b", "-", "-", " ", "c", "c", "a", "-"]
    lp = _matrix([{s: 0.9} for s in seq], chars)
    text, score = ctc_beam_search(lp, chars, lm=None, beam_width=8)
    assert text == _greedy(lp, chars) == "aab ca"
    assert math.isfinite(score)


def test_lm_fixes_ambiguous_char(lm):
    # Acoustics slightly prefer "tbe" over "the".
    frames = [{"t": 0.9}, {"-": 0.9}, {"b": 0.5, "h": 0.45}, {"-": 0.9}, {"e": 0.9}, {"-": 0.9}]
    lp = _matrix(frames, CHARS)
    assert ctc_beam_search(lp, CHARS)[0] == "tbe"
    assert ctc_beam_search(lp, CHARS, lm=lm, alpha=1.0, beta=0.0)[0] == "the"


def test_tune_returns_best(lm):
    frames = [{"t": 0.9}, {"-": 0.9}, {"b": 0.5, "h": 0.45}, {"-": 0.9}, {"e": 0.9}]
    lp = _matrix(frames, CHARS)
    res = tune([lp, lp], ["the", "the"], CHARS, lm, alphas=(0.0, 1.0), betas=(0.0,), beam_width=4)
    assert {"alpha", "beta", "cer"} <= res.keys()
    assert res["alpha"] == 1.0 and res["cer"] == 0.0


def test_tune_reports_each_group(lm):
    good = _matrix([{"t": 0.9}, {"-": 0.9}, {"h": 0.9}, {"-": 0.9}, {"e": 0.9}], CHARS)
    bad = _matrix([{"t": 0.9}, {"-": 0.9}, {"b": 0.9}, {"-": 0.9}, {"e": 0.9}], CHARS)
    res = tune(
        [good, bad], ["the", "the"], CHARS, lm, alphas=(0.0,), betas=(0.0,), groups=["a", "b"]
    )
    assert res["by_group"] == {"a": 0.0, "b": pytest.approx(1 / 3)}
    assert res["cer"] == pytest.approx(1 / 6)
