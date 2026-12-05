"""Fetch the handwriting fonts used for synthetic lines: every Google Fonts family in the
Handwriting category (OFL / Apache-2.0 / UFL, from the google/fonts repo), minus the ones
vetoed by eye in font_veto.txt. Fonts are data: downloaded to data/fonts/, never committed.

    python -m htr.synth.fonts --out data/fonts
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path

RAW = "https://raw.githubusercontent.com/google/fonts/main"

META = "https://fonts.google.com/metadata/fonts"
# Not in the Handwriting category but handwritten-looking, and Devanagari is scarce.
EXTRA_DEVANAGARI = ["tillana", "yatraone"]
VETO = Path(__file__).with_name("font_veto.txt")  # reviewed by eye: nobody writes like these


def dirname(family: str) -> str:
    """google/fonts directory name: 'Patrick Hand SC' -> 'patricksc'-style lowercase, no spaces."""
    return re.sub(r"[^a-z0-9]", "", family.lower())


def vetoed() -> set[str]:
    if not VETO.exists():
        return set()
    lines = VETO.read_text(encoding="utf-8").splitlines()
    return {ln.split("#")[0].strip() for ln in lines if ln.split("#")[0].strip()}


def handwriting_families(subset: str) -> list[str]:
    """Every Google Fonts family in the Handwriting category that covers the given subset."""
    meta = json.loads(_get(META) or b"{}")
    fams = meta.get("familyMetadataList", [])
    names = [
        dirname(f["family"])
        for f in fams
        if f.get("category") == "Handwriting" and subset in f.get("subsets", [])
    ]
    return sorted(set(names) - vetoed())


def _get(url: str) -> bytes | None:
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return r.read()
    except Exception:
        return None


def regular_file(meta: str) -> str | None:
    """The upright regular file named in a METADATA.pb (variable font first, else weight 400)."""
    files = re.findall(r'style: "normal"\s+weight: (\d+)\s+filename: "([^"]+)"', meta)
    if not files:
        return None
    for _, f in files:
        if "[" in f:  # variable font: covers every weight
            return f
    return min(files, key=lambda wf: abs(int(wf[0]) - 400))[1]


def fetch(families: list[str], out: Path) -> dict[str, str]:
    out.mkdir(parents=True, exist_ok=True)
    got = {}
    for fam in families:
        for lic in ("ofl", "apache", "ufl"):
            meta = _get(f"{RAW}/{lic}/{fam}/METADATA.pb")
            if meta is None:
                continue
            name = regular_file(meta.decode("utf-8"))
            data = name and _get(f"{RAW}/{lic}/{fam}/{name}")
            if data:
                (out / f"{fam}.ttf").write_bytes(data)
                got[fam] = lic
            break
    return got


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", default="data/fonts")
    args = p.parse_args(argv)
    out = Path(args.out)
    latin = handwriting_families("latin")
    deva = sorted(set(handwriting_families("devanagari") + EXTRA_DEVANAGARI) - vetoed())
    report = {"latin": fetch(latin, out / "latin"), "devanagari": fetch(deva, out / "devanagari")}
    report["missing"] = sorted(set(latin + deva) - set(report["latin"]) - set(report["devanagari"]))
    (out / "FONTS.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"latin {len(report['latin'])}, devanagari {len(report['devanagari'])}, "
        f"missing {len(report['missing'])}"
    )


if __name__ == "__main__":
    main()
