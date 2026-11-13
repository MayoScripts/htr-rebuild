import pytest

from htr.eval.metrics import cer, edit_distance, normalize, score, wer


def test_identical_is_zero():
    assert cer("hello world", "hello world") == 0.0
    assert wer("hello world", "hello world") == 0.0


def test_classic_levenshtein():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3
    assert edit_distance("abc", "") == 3


def test_edit_distance_on_word_lists():
    assert edit_distance(["who", "is", "there"], ["is", "there"]) == 1


def test_standard_cer_uses_reference_length():
    # 3 insertions over a 3-char reference = 100% CER.
    # The legacy metric (edits / max(len)) would report 50% here.
    assert cer("abc", "abcdef") == pytest.approx(1.0)


def test_corpus_level_is_length_weighted_not_mean_of_lines():
    s = score(["aaaaaaaaaa", "b"], ["aaaaaaaaaa", "c"])
    assert s.cer == pytest.approx(1 / 11)
    assert s.exact_match == pytest.approx(0.5)


def test_wer_counts_word_edits():
    assert wer("the quick brown fox", "the quick brown box") == pytest.approx(0.25)


def test_whitespace_is_collapsed():
    assert cer("hello  world ", " hello world") == 0.0


def test_hindi_nukta_encodings_score_equal():
    precomposed = "\u0958"  # DEVANAGARI LETTER QA
    decomposed = "\u0915\u093c"  # KA + NUKTA
    assert normalize(precomposed) == normalize(decomposed)
    assert cer("\u0958\u093e\u0917\u091c", "\u0915\u093c\u093e\u0917\u091c") == 0.0


def test_hindi_substitution_counts_one_edit():
    # "कमल" vs "कमर": one substituted code point out of three
    assert cer("\u0915\u092e\u0932", "\u0915\u092e\u0930") == pytest.approx(1 / 3)


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        score(["a", "b"], ["a"])


def test_empty_set_raises():
    with pytest.raises(ValueError):
        score([], [])
