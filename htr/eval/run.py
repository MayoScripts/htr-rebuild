"""Score a predictions file against a dataset manifest.

    uv run python -m htr.eval.run --manifest data/iam/val.jsonl \
        --predictions runs/b0-iam/iam-val.jsonl --label "B0" --out runs/b0-iam/iam-val-score.json

Predictions: JSONL, one object per line: {"id": ..., "text": ..., "seconds": optional}.
Scores come twice: strict (cer, wer, exact_match) and punctuation-spacing-insensitive
(cer_ps, wer_ps, exact_match_ps), which compares IAM's tokenized style fairly with natural text.

The score also records the commit, and the checkpoint, batch size, padding and device from the
<predictions>.meta.json that htr.recog.predict writes ("prediction_run": null without one).

Time per sample is reported as mean, median and p90 over the predictions in file order, leaving
out the first batch: it pays for model warm-up.

A sample with no prediction counts as an empty prediction (a full miss) and is reported,
so a crashed or partial run can never look better than it is.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from htr.data.manifest import read_manifest
from htr.eval.metrics import score
from htr.provenance import git_state


def read_predictions(path: Path | str) -> dict[str, dict]:
    preds: dict[str, dict] = {}
    with Path(path).open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if "id" not in obj or "text" not in obj:
                raise ValueError(f"{path}:{lineno}: prediction needs 'id' and 'text'")
            if obj["id"] in preds:
                raise ValueError(f"{path}:{lineno}: duplicate prediction id {obj['id']!r}")
            preds[obj["id"]] = obj
    return preds


def timing(preds: dict[str, dict], warmup: int = 1) -> dict:
    """Seconds per sample, without the first ``warmup`` predictions (file order = run order)."""
    seconds = [p["seconds"] for p in preds.values() if "seconds" in p]
    if len(seconds) > warmup:
        seconds = seconds[warmup:]
    else:
        warmup = 0  # too few to drop any
    if not seconds:
        return dict.fromkeys(("seconds_per_sample", "seconds_p50", "seconds_p90"))
    return {
        "seconds_per_sample": sum(seconds) / len(seconds),
        "seconds_p50": float(np.percentile(seconds, 50)),
        "seconds_p90": float(np.percentile(seconds, 90)),
        "warmup_excluded": warmup,
    }


def evaluate(manifest: Path | str, predictions: Path | str, label: str = "") -> dict:
    samples = read_manifest(manifest)
    preds = read_predictions(predictions)

    sample_ids = {s.id for s in samples}
    unknown = sorted(set(preds) - sample_ids)
    if unknown:
        raise ValueError(
            f"{len(unknown)} predictions for ids not in the manifest, e.g. {unknown[:3]}"
        )

    meta_path = Path(f"{predictions}.meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None

    missing = [s.id for s in samples if s.id not in preds]
    refs = [s.text for s in samples]
    hyps = [preds[s.id]["text"] if s.id in preds else "" for s in samples]
    scores = score(refs, hyps)
    ps = score(refs, hyps, canonical=True)

    return {
        "label": label,
        "manifest": str(manifest),
        "predictions": str(predictions),
        **asdict(scores),
        "cer_ps": ps.cer,
        "wer_ps": ps.wer,
        "exact_match_ps": ps.exact_match,
        "missing_predictions": len(missing),
        **timing(preds, warmup=meta["batch_size"] if meta else 1),
        "scored_at": git_state(),
        "prediction_run": meta,
    }


def markdown_row(r: dict) -> str:
    sps = (
        f"{r['seconds_p50'] * 1000:.1f} / {r['seconds_p90'] * 1000:.1f} ms"
        if r["seconds_p50"] is not None
        else "-"
    )
    return (
        f"| {r['label'] or '-'} | {Path(r['manifest']).parent.name}/{Path(r['manifest']).stem} "
        f"| {r['n_samples']} | {r['cer'] * 100:.2f}% | {r['wer'] * 100:.2f}% "
        f"| {r['cer_ps'] * 100:.2f}% | {r['wer_ps'] * 100:.2f}% "
        f"| {r['exact_match'] * 100:.2f}% | {sps} | {r['missing_predictions']} |"
    )


MD_HEADER = (
    "| Model | Data | N | CER | WER | CER (ps) | WER (ps) | Exact | Time p50 / p90 | Missing |\n"
    "|---|---|---|---|---|---|---|---|---|---|"
)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--label", default="")
    p.add_argument("--out", help="write the full result as JSON here")
    args = p.parse_args(argv)

    r = evaluate(args.manifest, args.predictions, args.label)
    if r["missing_predictions"]:
        print(f"WARNING: {r['missing_predictions']} samples had no prediction (scored as empty)")
    if r["prediction_run"] is None:
        print(f"WARNING: no {args.predictions}.meta.json: checkpoint and batch size not recorded")
    print(MD_HEADER)
    print(markdown_row(r))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
