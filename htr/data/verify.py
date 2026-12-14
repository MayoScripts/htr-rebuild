"""Integrity check for an exported dataset (data/<name>/).

    uv run python -m htr.data.verify data/iam data/hindi

Checks: every manifest image exists and decodes; no orphan images; no empty or
untrimmed labels; labels already NFC-normalized; characters outside the
expected script; near-blank images; duplicate images within and across splits
(a cross-split duplicate is a train/test leak); size and text-overlap stats.
Writes <dataset>/VERIFY.json and exits non-zero if a hard check fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from htr.data.manifest import read_manifest

SPLITS = ("train", "val", "test")


def expected_char(c: str, script: str) -> bool:
    cp = ord(c)
    if script == "latin":
        return 0x20 <= cp <= 0x7E
    if script == "devanagari":
        # Devanagari block, ZWNJ/ZWJ, space, and hyphen (compounds like बहुत-बहुत)
        return 0x0900 <= cp <= 0x097F or cp in (0x200C, 0x200D) or c in " -"
    return True


def inspect_image(path: str) -> dict:
    try:
        with Image.open(path) as im:
            im.load()
            arr = np.asarray(im.convert("L"))
            return {
                "ok": True,
                "mode": im.mode,
                "w": im.width,
                "h": im.height,
                "std": float(arr.std()),
                "hash": hashlib.blake2b(
                    arr.tobytes() + bytes(str(arr.shape), "ascii"), digest_size=16
                ).hexdigest(),
            }
    except Exception as e:  # noqa: BLE001 - report any decode failure
        return {"ok": False, "error": repr(e)}


def verify(root: Path, workers: int = 8) -> dict:
    report: dict = {"dataset": str(root), "splits": {}, "failures": [], "warnings": [], "info": []}
    hash_splits: dict[str, set] = defaultdict(set)
    texts: dict[str, set] = {}

    for split in SPLITS:
        mpath = root / f"{split}.jsonl"
        if not mpath.exists():
            report["failures"].append(f"missing manifest {mpath.name}")
            continue
        samples = read_manifest(mpath)
        paths = [str(s.image_path(root)) for s in samples]
        with ProcessPoolExecutor(workers) as ex:
            infos = list(ex.map(inspect_image, paths, chunksize=256))

        bad = [s.id for s, i in zip(samples, infos, strict=True) if not i["ok"]]
        ok = [i for i in infos if i["ok"]]
        modes = Counter(i["mode"] for i in ok)
        blank = [s.id for s, i in zip(samples, infos, strict=True) if i["ok"] and i["std"] < 2.0]
        hashes = Counter(i["hash"] for i in ok)
        dup_within = sum(c - 1 for c in hashes.values() if c > 1)
        for h in hashes:
            hash_splits[h].add(split)

        on_disk = {
            p.name for ext in ("*.png", "*.jpg") for p in (root / "images" / split).glob(ext)
        }
        listed = {Path(s.image).name for s in samples}
        orphans = sorted(on_disk - listed)

        empty = [s.id for s in samples if not s.text.strip()]
        untrimmed = [s.id for s in samples if s.text != s.text.strip()]
        not_nfc = [s.id for s in samples if unicodedata.normalize("NFC", s.text) != s.text]
        script = samples[0].script if samples else ""
        odd_chars = Counter(c for s in samples for c in s.text if not expected_char(c, script))
        texts[split] = {s.text for s in samples}

        ws, hs = [i["w"] for i in ok], [i["h"] for i in ok]
        report["splits"][split] = {
            "n": len(samples),
            "decode_failures": len(bad),
            "orphan_images": len(orphans),
            "modes": dict(modes),
            "width": [min(ws), int(statistics.median(ws)), max(ws)] if ws else None,
            "height": [min(hs), int(statistics.median(hs)), max(hs)] if hs else None,
            "near_blank": len(blank),
            "duplicate_images_within_split": dup_within,
            "empty_labels": len(empty),
            "untrimmed_labels": len(untrimmed),
            "non_nfc_labels": len(not_nfc),
            "unexpected_chars": {
                f"U+{ord(c):04X} {unicodedata.name(c, '?')}": n
                for c, n in odd_chars.most_common(20)
            },
            "examples": {
                "near_blank": blank[:5],
                "non_nfc": not_nfc[:5],
                "decode_failures": bad[:5],
            },
        }
        if bad:
            report["failures"].append(f"{split}: {len(bad)} images fail to decode")
        if orphans:
            report["failures"].append(f"{split}: {len(orphans)} orphan images not in manifest")
        if empty:
            report["failures"].append(f"{split}: {len(empty)} empty labels")
        if blank:
            report["warnings"].append(f"{split}: {len(blank)} near-blank images")
        if not_nfc:
            report["info"].append(
                f"{split}: {len(not_nfc)} labels not NFC (handled: training + scorer normalize)"
            )
        if odd_chars:
            report["warnings"].append(
                f"{split}: {sum(odd_chars.values())} chars outside expected script"
            )

    leaks = Counter(tuple(sorted(s)) for s in hash_splits.values() if len(s) > 1)
    report["cross_split_duplicate_images"] = {"+".join(k): v for k, v in leaks.items()}
    if any("test" in k for k in leaks):
        report["failures"].append(f"train/val/test image leak: {dict(leaks)}")
    if "train" in texts and "test" in texts:
        test = texts["test"]
        report["test_labels_also_in_train"] = round(
            len(test & texts["train"]) / max(len(test), 1), 4
        )

    report["passed"] = not report["failures"]
    return report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("datasets", nargs="+")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args(argv)
    all_ok = True
    for d in args.datasets:
        root = Path(d)
        r = verify(root, args.workers)
        (root / "VERIFY.json").write_text(
            json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        status = "PASS" if r["passed"] else "FAIL"
        print(f"[{status}] {root}  failures={r['failures']}  warnings={r['warnings']}")
        for note in r["info"]:
            print(f"    info: {note}")
        all_ok &= r["passed"]
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
