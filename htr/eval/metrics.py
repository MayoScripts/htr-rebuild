"""Text-recognition metrics: CER, WER and exact match.

Definitions (standard, corpus-level):
    CER = total character edits / total reference characters
    WER = total word edits      / total reference words

Both sides are Unicode-normalized (NFC by default) and whitespace is collapsed
before scoring. That matters for Hindi: the same visible character can be
encoded as different code-point sequences (e.g. a precomposed nukta vs.
base + nukta). Characters are counted as code points after normalization,
the usual convention in IAM / IIIT-INDIC-HW benchmarks.

With ``canonical=True`` both sides also get one punctuation spacing
(``htr.data.textstyle.canonical_spacing``), so IAM's tokenized style ("Exchange .") and natural
style ("Exchange.") score the same. Reported as ``cer_ps`` / ``wer_ps`` next to the strict scores.

Note: the legacy 2023 code averaged per-line edits / max(len(pred), len(ref)),
which understates CER. Don't compare legacy numbers to these directly.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass

from htr.data.textstyle import canonical_spacing


def normalize(text: str, form: str = "NFC", collapse_whitespace: bool = True) -> str:
    """Unicode-normalize ``text`` and optionally collapse runs of whitespace."""
    text = unicodedata.normalize(form, text)
    if collapse_whitespace:
        text = " ".join(text.split())
    return text


def edit_distance(ref: Sequence[Hashable], hyp: Sequence[Hashable]) -> int:
    """Levenshtein distance (unit-cost insert/delete/substitute).

    Works on any sequences: strings for characters, lists for words.
    O(len(ref) * len(hyp)) time, O(min(len)) memory.
    """
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref  # distance is symmetric; keep the inner row short
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, start=1):
            cur[j] = min(
                prev[j] + 1,  # deletion
                cur[j - 1] + 1,  # insertion
                prev[j - 1] + (r != h),  # substitution / match
            )
        prev = cur
    return prev[-1]


@dataclass(frozen=True)
class Scores:
    cer: float
    wer: float
    exact_match: float
    n_samples: int
    char_edits: int
    ref_chars: int
    word_edits: int
    ref_words: int


def score(
    refs: Iterable[str],
    hyps: Iterable[str],
    form: str = "NFC",
    canonical: bool = False,
) -> Scores:
    """Corpus-level CER / WER / exact-match over aligned reference/hypothesis pairs.

    ``canonical``: ignore the punctuation-spacing convention (see module docstring).
    """
    refs, hyps = list(refs), list(hyps)
    if len(refs) != len(hyps):
        raise ValueError(f"got {len(refs)} references but {len(hyps)} hypotheses")
    if not refs:
        raise ValueError("cannot score an empty set")

    char_edits = ref_chars = word_edits = ref_words = exact = 0
    for ref, hyp in zip(refs, hyps, strict=True):
        ref, hyp = normalize(ref, form), normalize(hyp, form)
        if canonical:
            ref, hyp = canonical_spacing(ref), canonical_spacing(hyp)
        char_edits += edit_distance(ref, hyp)
        ref_chars += len(ref)
        ref_w, hyp_w = ref.split(), hyp.split()
        word_edits += edit_distance(ref_w, hyp_w)
        ref_words += len(ref_w)
        exact += ref == hyp

    return Scores(
        # max(..., 1) guards empty references: the result is then "edits per char"
        cer=char_edits / max(ref_chars, 1),
        wer=word_edits / max(ref_words, 1),
        exact_match=exact / len(refs),
        n_samples=len(refs),
        char_edits=char_edits,
        ref_chars=ref_chars,
        word_edits=word_edits,
        ref_words=ref_words,
    )


def cer(ref: str, hyp: str, form: str = "NFC") -> float:
    """Character error rate for a single pair."""
    return score([ref], [hyp], form).cer


def wer(ref: str, hyp: str, form: str = "NFC") -> float:
    """Word error rate for a single pair."""
    return score([ref], [hyp], form).wer
