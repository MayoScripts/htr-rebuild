"""Find lines whose label does not say what the image shows.

Two readers trained apart rarely misread a whole word the same way. Where both contradict a
label and agree with each other, the label is suspect; where neither finds anything of it, the
crop is.

    python -m htr.data.audit --manifest data/x/train.jsonl \\
        --readings runs/a/x-train.jsonl runs/b/x-train.jsonl --out data/x/suspect.jsonl

Readings are predictions files (htr.recog.predict). Nothing is changed: the suspects are written
out, worst first, for a person to look at, and htr.data.mix --drop leaves them out of training.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from htr.data.manifest import read_manifest
from htr.eval.inspect import align
from htr.eval.metrics import edit_distance, normalize


def _bare(text: str) -> str:
    """Spacing and case set aside: both readers are weak there, and labels differ by habit."""
    return "".join(normalize(text).split()).lower()


def _far(a: str, b: str) -> float:
    return edit_distance(a, b) / max(len(a), len(b), 1)


def _by_word(words: list[str], reading: str) -> list[str]:
    """What a reader saw at each word of the label, and in the gaps: [gap, word, gap, ..., gap]."""
    slots = [""] * (2 * len(words) + 1)
    where = [2 * k + 1 for k, w in enumerate(words) for _ in w]  # slot of each label character
    done = 0
    for r, h in align("".join(words), reading):
        if r:
            slots[where[done]] += h
            done += 1
        elif 0 < done < len(where) and where[done - 1] == where[done]:
            slots[where[done]] += h  # inside a word
        else:
            slots[where[done] - 1 if done < len(where) else 2 * len(words)] += h
    return slots


def judge(label: str, first: str, second: str) -> tuple[str, float] | None:
    """Why the label is suspect and how strongly, or None.

    "label": the readers agree on another text. "missing": both read the same extra word.
    "word": both read the same other word, or nothing where the label has one.
    "image": neither finds the label in the image."""
    y, a, b = _bare(label), _bare(first), _bare(second)
    near, apart = min(_far(y, a), _far(y, b)), _far(a, b)
    edits = min(edit_distance(y, a), edit_distance(y, b))
    if edits >= 2 and near >= 0.2 and apart <= 0.4 * near:
        return "label", round(near - apart, 3)
    if near >= 0.65 and len(y) >= 4:
        return "image", round(near, 3)
    words = [w for w in (_bare(w) for w in label.split()) if w]
    seen = list(zip(_by_word(words, a), _by_word(words, b), strict=True))
    for p, q in seen[0::2]:
        if min(len(p), len(q)) >= 3 and _far(p, q) <= 0.34:
            return "missing", round(1 - _far(p, q), 3)
    for w, (p, q) in zip(words, seen[1::2], strict=True):
        if len(w) < 3:
            continue
        off = min(_far(w, p), _far(w, q))
        if off >= 0.6 and _far(p, q) <= 0.34:  # both empty counts as agreeing
            return "word", round(off - _far(p, q), 3)
    return None


def audit(manifest: Path, readings: list[Path]) -> list[dict]:
    texts = []
    for path in readings:
        rows = map(json.loads, filter(str.strip, path.read_text(encoding="utf-8").splitlines()))
        texts.append({r["id"]: r["text"] for r in rows})
    first, second = texts
    out = []
    for s in read_manifest(manifest):
        if s.id not in first or s.id not in second:
            raise ValueError(f"{s.id}: not read by both readers")
        found = judge(s.text, first[s.id], second[s.id])
        if found:
            why, score = found
            out.append(
                {
                    "id": s.id,
                    "why": why,
                    "score": score,
                    "label": s.text,
                    "readings": [first[s.id], second[s.id]],
                }
            )
    return sorted(out, key=lambda r: -r["score"])


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--readings", type=Path, nargs=2, required=True, metavar="PREDICTIONS")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    rows = audit(args.manifest, args.readings)
    args.out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    total = len(read_manifest(args.manifest))
    why = Counter(r["why"] for r in rows)
    print(f"{total} lines, {len(rows)} suspect: {dict(why.most_common())}")


if __name__ == "__main__":
    main()
