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
import re
import unicodedata
from collections.abc import Iterable, Iterator
from pathlib import Path

WIKI = {"en": "20231101.en", "hi": "20231101.hi"}
NGRAM = 6
_WORD = re.compile(r"\w+", re.UNICODE)


def clean(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def ngrams(text: str, n: int = NGRAM) -> set[tuple[str, ...]]:
    words = _WORD.findall(text.lower())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def protected_ngrams(paths: Iterable[Path | str]) -> set[tuple[str, ...]]:
    """Word n-grams of every transcript in the given manifests / prompt files (JSONL, "text")."""
    grams: set[tuple[str, ...]] = set()
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    grams |= ngrams(clean(json.loads(line)["text"]))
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
) -> list[str]:
    out, seen = [], set()
    for para in paragraphs:
        for line in chunk(clean(para), rng):
            if line in seen or not set(line) <= charset:
                continue
            if protect and ngrams(line) & protect:
                continue
            seen.add(line)
            out.append(line)
            if len(out) >= n_lines:
                return out
    return out


def wikipedia_paragraphs(lang: str, seed: int = 0) -> Iterator[str]:
    """Streamed Wikipedia paragraphs (needs the `data` extra: datasets)."""
    from datasets import load_dataset

    ds = load_dataset("wikimedia/wikipedia", WIKI[lang], split="train", streaming=True)
    for article in ds.shuffle(seed=seed, buffer_size=10_000):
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
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    rng = random.Random(args.seed)
    lines = select(
        wikipedia_paragraphs(args.lang, args.seed),
        charset_from(args.charset_from),
        protected_ngrams(args.protect),
        args.lines,
        rng,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    meta = {
        "lang": args.lang,
        "source": f"wikimedia/wikipedia {WIKI[args.lang]} (CC BY-SA 4.0)",
        "lines": len(lines),
        "seed": args.seed,
        "protected": args.protect,
    }
    Path(args.out).with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{len(lines)} lines -> {args.out}")


if __name__ == "__main__":
    main()
