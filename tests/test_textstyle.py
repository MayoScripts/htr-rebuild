import json

import pytest

from htr.data.manifest import Sample, read_manifest, write_manifest
from htr.data.mix import mix
from htr.data.textstyle import canonical_spacing, natural
from htr.eval.metrics import score
from htr.eval.run import evaluate

# Invented lines in IAM's tokenized style, and what natural spacing should make of them.
CASES = [
    ("Hartley, J P for Northern Harbour .", "Hartley, J P for Northern Harbour."),
    ("( Ledger Vol. 12B ) .", "(Ledger Vol. 12B)."),
    ("it 's not", "it's not"),
    (
        'a shelf built to " hold up " an uneven',
        'a shelf built to "hold up" an uneven',
    ),
    (
        "to be repainted . \" Tomorrow Aunt May's",
        "to be repainted.\" Tomorrow Aunt May's",
    ),
    ('next week : " We ought to measure what to', 'next week: "We ought to measure what to'),
    ('cut if the wooden panels . "', 'cut if the wooden panels."'),
    ("never feels ' sticky ' , is quite smooth and", "never feels 'sticky', is quite smooth and"),
    (
        "asked us , ' the baker will wait . ' By six or seven",
        "asked us, 'the baker will wait.' By six or seven",
    ),
    ("pleasant evening . ' \" Mrs. Okafor agreed", "pleasant evening.'\" Mrs. Okafor agreed"),
]


@pytest.mark.parametrize(("tokenized", "expected"), CASES)
def test_natural_spacing_of_iam_labels(tokenized, expected):
    assert natural(tokenized) == expected


@pytest.mark.parametrize(("tokenized", "expected"), CASES)
def test_natural_is_idempotent_and_canonical_ignores_the_convention(tokenized, expected):
    assert natural(expected) == expected
    assert canonical_spacing(tokenized) == canonical_spacing(expected)


def test_canonical_keeps_real_differences():
    assert canonical_spacing("the cat .") != canonical_spacing("the cats.")
    assert canonical_spacing("a, b") != canonical_spacing("a. b")


@pytest.mark.parametrize(
    ("ref", "hyp", "edits"),
    [
        ("don't", "dont", 1),  # an apostrophe is one character
        ("it 's", "its", 1),  # ... in IAM's tokenized labels too
        ("do n't go", "don't go", 0),
        ("Roy 's hat", "Roy's hat", 0),
        ('he said " no "', 'he said "no"', 0),
        ("the 's' key", "the ' s ' key", 0),  # a quoted letter is not a clitic
    ],
)
def test_apostrophes_cost_one_edit_and_spacing_costs_none(ref, hyp, edits):
    assert score([ref], [hyp], canonical=True).char_edits == edits


def test_spacing_insensitive_score():
    refs, hyps = ["Exchange .", "it 's here"], ["Exchange.", "it's here"]
    assert score(refs, hyps).cer > 0
    ps = score(refs, hyps, canonical=True)
    assert ps.cer == 0 and ps.wer == 0 and ps.exact_match == 1


def test_evaluate_reports_both_scores(tmp_path):
    m = tmp_path / "m.jsonl"
    write_manifest(m, [Sample("s1", "i.png", "Exchange .", "test", "latin")])
    p = tmp_path / "p.jsonl"
    p.write_text(json.dumps({"id": "s1", "text": "Exchange."}) + "\n", encoding="utf-8")
    r = evaluate(m, p)
    assert r["cer"] > 0 and r["cer_ps"] == 0 and r["exact_match_ps"] == 1


def test_mix_natural_rewrites_latin_labels_only(tmp_path):
    for name, text, script in (("a", "Exchange .", "latin"), ("b", "कमल ।", "devanagari")):
        d = tmp_path / name
        d.mkdir()
        for split in ("train", "val"):
            write_manifest(d / f"{split}.jsonl", [Sample(f"{name}1", "i.png", text, split, script)])
    out = tmp_path / "mix"
    meta = mix(out, [tmp_path / "a", tmp_path / "b"], [tmp_path / "a"], natural=True)
    assert meta["text_style"] == "natural"
    texts = {s.id: s.text for s in read_manifest(out / "train.jsonl")}
    assert texts == {"a1": "Exchange.", "b1": "कमल ।"}
