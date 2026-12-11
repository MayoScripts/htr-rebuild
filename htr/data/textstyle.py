"""Punctuation-spacing conventions.

IAM (Teklia lines) labels are tokenized: punctuation, clitics and quote marks are split off
by spaces ("Exchange .", "it 's", "( Ledger", "to \" hold up \" an"). GNHK, the prompt sheets
and the synthetic corpus use natural text ("Exchange.", "it's", "(Ledger", "to \"hold up\" an").
Training on both teaches two conventions for the same ink, so:

- ``natural(text)`` rewrites tokenized text in the natural convention (training labels).
- ``canonical_spacing(text)`` maps either convention to one form, for scores that ignore the
  convention (``cer_ps`` / ``wer_ps``): clitics joined ("it's"), no space before closing
  punctuation or after an opening bracket, double quotes spaced on both sides, and a single
  quote spaced only at a word edge. An apostrophe inside a word is a character like any other:
  writing "dont" for "don't" costs one edit.

A quote mark can open on one line and close on the next, so ``natural`` decides open vs close
from position (line start/end), alternation within the line, and the token before it
(".", "!", "?" or a just-closed quote before it means close). That is right for the usual
cases; the rare miss only moves one space, and ``canonical_spacing`` is immune to it.
"""

from __future__ import annotations

import re

_SPACE_BEFORE_CLOSER = re.compile(r"\s+(?=[.,;:!?)\]])")
_SPACE_AFTER_OPENER = re.compile(r"(?<=[(\[])\s+")
_SPACE_BEFORE_CLITIC = re.compile(r"\s+(?='(?:s|t|re|ve|ll|d|m)\b|n't\b)")
# Scoring only: the clitic must end there, so the opening quote in "the 's' key" is left alone.
_SPACE_BEFORE_WHOLE_CLITIC = re.compile(
    r"(?<=\w)\s+(?='(?:s|t|re|ve|ll|d|m)(?=[\s.,;:!?)\]\"]|$)|n't\b)"
)
_DOUBLE_QUOTE = re.compile(r"\s*\"\s*")
_EDGE_SINGLE_QUOTE = re.compile(r"\s*(?:(?<!\w)'|'(?!\w))\s*")
QUOTES = ('"', "'")


def _attach_quotes(tokens: list[str]) -> list[str]:
    """Glue standalone quote tokens to the word they open or close."""
    out: list[str] = []
    pending = ""  # opening quote(s) waiting for the next word
    last_role: dict[str, str] = {}
    prev_closed_quote = False
    for i, tok in enumerate(tokens):
        if tok not in QUOTES:
            out.append(pending + tok)
            pending, prev_closed_quote = "", False
            continue
        if i == len(tokens) - 1:
            role = "close"
        elif i == 0:
            role = "open"
        elif tok in last_role:
            role = "close" if last_role[tok] == "open" else "open"
        elif out and (out[-1][-1] in ".!?" or prev_closed_quote):
            role = "close"
        else:
            role = "open"
        last_role[tok] = role
        if role == "close" and out and not pending:
            out[-1] += tok
            prev_closed_quote = True
        else:
            pending += tok
            prev_closed_quote = False
    if pending:
        if out:
            out[-1] += pending
        else:
            out.append(pending)
    return out


def natural(text: str) -> str:
    """Tokenized (IAM-style) text -> natural spacing. Natural text passes through unchanged."""
    text = " ".join(_attach_quotes(text.split()))
    text = _SPACE_BEFORE_CLOSER.sub("", text)
    text = _SPACE_AFTER_OPENER.sub("", text)
    text = _SPACE_BEFORE_CLITIC.sub("", text)
    return text


def canonical_spacing(text: str) -> str:
    """One spacing for both conventions, for convention-insensitive scoring."""
    text = " ".join(text.split())
    text = _SPACE_BEFORE_WHOLE_CLITIC.sub("", text)
    text = _SPACE_BEFORE_CLOSER.sub("", text)
    text = _SPACE_AFTER_OPENER.sub("", text)
    text = _DOUBLE_QUOTE.sub(' " ', text)
    text = _EDGE_SINGLE_QUOTE.sub(" ' ", text)
    return " ".join(text.split())
