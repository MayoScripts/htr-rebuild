"""Text lines for synthetic handwriting, cut from Wikipedia (CC BY-SA) and filtered.

Filters, in order: NFC + whitespace cleanup; only characters the target model's train set
uses; 6-14 words per line; no word 6-gram shared with any protected text (benchmark val/test
transcripts, the real-world prompt sheets), so synthetic data cannot leak test sentences;
no duplicates.

    python -m htr.synth.corpus --lang en --lines 300000 --out data/synth/en-lines.txt \
        --charset-from data/iam/train.jsonl \
        --protect data/iam/val.jsonl data/iam/test.jsonl collect/prompts.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import unicodedata
from collections.abc import Iterable, Iterator
from pathlib import Path

WIKI = {"en": "20231101.en", "hi": "20231101.hi"}

# Typographic characters a hand writes plainly; mapped instead of rejecting the line.
_PLAIN = str.maketrans(
    {
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2018": "'",
        "\u2019": "'",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u00a0": " ",
        "\u2026": "...",
    }
)
# Hindi model's train labels are single words: no Latin digits or punctuation, so map the
# digits to Devanagari and drop punctuation it never saw (the label is what gets rendered).
_HI = str.maketrans(
    {
        **{
            str(d): "\u0966\u0967\u0968\u0969\u096a\u096b\u096c\u096d\u096e\u096f"[d]
            for d in range(10)
        },
        **dict.fromkeys(",;:()[]\"'!?", " "),
    }
)
NGRAM = 6
_PUNCT = "\"'.,;:!?()[]{}-\u0964\u0965"


def clean(text: str, lang: str = "en") -> str:
    text = unicodedata.normalize("NFC", text).translate(_PLAIN)
    if lang == "hi":
        text = text.translate(_HI)
    return " ".join(text.split())


def segments(text: str, charset: set[str]) -> list[str]:
    """Split at characters outside the charset, so one stray symbol costs a phrase, not a line."""
    out, cur = [], []
    for c in text:
        if c in charset:
            cur.append(c)
        elif cur:
            out.append("".join(cur).strip())
            cur = []
    if cur:
        out.append("".join(cur).strip())
    return [o for o in out if o]


def words(text: str) -> list[str]:
    """Lower-cased whitespace words without edge punctuation. Splitting on whitespace (not \\w)
    keeps Devanagari words whole: their vowel signs are not alphanumeric."""
    return [w for w in (t.strip(_PUNCT) for t in text.lower().split()) if w]


def ngrams(text: str, n: int = NGRAM) -> set[tuple[str, ...]]:
    ws = words(text)
    return {tuple(ws[i : i + n]) for i in range(len(ws) - n + 1)}


def protected_ngrams(paths: Iterable[Path | str]) -> set[tuple[str, ...]]:
    """Word n-grams of every transcript in the given manifests / prompt files (JSONL, "text")."""
    grams: set[tuple[str, ...]] = set()
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    text = clean(json.loads(line)["text"])
                    ws = words(text)
                    if len(ws) >= NGRAM:
                        grams |= ngrams(text)
                    elif len(ws) >= 4:  # short line: protected whole (shorter ones are too generic)
                        grams.add(tuple(ws))
    return grams


def charset_from(manifest: Path | str) -> set[str]:
    with open(manifest, encoding="utf-8") as f:
        return {c for line in f if line.strip() for c in clean(json.loads(line)["text"])} | {" "}


def chunk(paragraph: str, rng: random.Random, lo: int = 6, hi: int = 14) -> Iterator[str]:
    """Cut a paragraph into consecutive lines of lo..hi words."""
    words = paragraph.split()
    i = 0
    while len(words) - i >= lo:
        n = rng.randint(lo, hi)
        yield " ".join(words[i : i + n])
        i += n


def select(
    paragraphs: Iterable[str],
    charset: set[str],
    protect: set[tuple[str, ...]],
    n_lines: int,
    rng: random.Random,
    lang: str = "en",
) -> Iterator[str]:
    """Yield up to n_lines clean, unique, leak-free lines."""
    seen: set[str] = set()
    for para in paragraphs:
        for seg in segments(clean(para, lang), charset):
            for line in chunk(seg, rng):
                if line in seen or (
                    protect and (ngrams(line) | ngrams(line, 5) | ngrams(line, 4)) & protect
                ):
                    continue
                seen.add(line)
                yield line
                if len(seen) >= n_lines:
                    return


def wikipedia_paragraphs(lang: str, seed: int = 0, max_articles: int = 200_000) -> Iterator[str]:
    """Streamed Wikipedia paragraphs (needs the `data` extra: datasets)."""
    from datasets import load_dataset

    ds = load_dataset("wikimedia/wikipedia", WIKI[lang], split="train", streaming=True)
    for k, article in enumerate(ds.shuffle(seed=seed, buffer_size=1_000)):
        if k >= max_articles:
            return
        for para in article["text"].split("\n"):
            if len(para) > 80:  # skip headings, list items, captions
                yield para


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--lang", choices=sorted(WIKI), required=True)
    p.add_argument("--lines", type=int, default=300_000)
    p.add_argument("--out", required=True)
    p.add_argument("--charset-from", required=True, help="train manifest of the target model")
    p.add_argument("--protect", nargs="*", default=[], help="JSONL files whose text must not leak")
    p.add_argument("--max-articles", type=int, default=200_000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    rng = random.Random(args.seed)
    charset = charset_from(args.charset_from)
    protect = protected_ngrams(args.protect)
    print(f"{len(protect)} protected 6-grams; streaming Wikipedia ({args.lang})...", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w", encoding="utf-8") as f:  # written as it goes: Ctrl+C keeps what's done
        paras = wikipedia_paragraphs(args.lang, args.seed, args.max_articles)
        for line in select(paras, charset, protect, args.lines, rng, args.lang):
            f.write(line + "\n")
            n += 1
            if n % 20_000 == 0:
                print(f"  {n:,} lines", flush=True)
    meta = {
        "lang": args.lang,
        "source": f"wikimedia/wikipedia {WIKI[args.lang]} (CC BY-SA 4.0)",
        "lines": n,
        "seed": args.seed,
        "max_articles": args.max_articles,
        "protected": args.protect,
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{n:,} lines -> {out}")


if __name__ == "__main__":
    main()
