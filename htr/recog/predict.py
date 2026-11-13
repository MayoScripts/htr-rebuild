"""Run a trained recognizer over a manifest and write predictions for htr.eval.run.

    uv run python -m htr.recog.predict --ckpt runs/b0-iam/best.pt \
        --manifest data/iam/test.jsonl --out runs/b0-iam/iam-test.jsonl

Each line: {"id", "text", "confidence", "seconds"}. Seconds = model + decode time per
sample (batch time / batch size), excluding disk I/O.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from htr.recog.data import LineDataset, WidthBucketSampler, collate
from htr.recog.infer import decode_batch, load_checkpoint, pick_device, sync
from htr.recog.model import CRNN


@torch.no_grad()
def predict(
    ckpt: str,
    manifest: str,
    batch_size: int = 32,
    device_name: str = "auto",
    workers: int = 2,
    limit: int | None = None,
):
    device = pick_device(device_name)
    model, charset, cfg = load_checkpoint(ckpt, device)
    ds = LineDataset(manifest, charset, cfg["height"], limit=limit)
    dl = DataLoader(
        ds,
        batch_sampler=WidthBucketSampler(ds.widths, batch_size, shuffle=False),
        collate_fn=collate,
        num_workers=workers,
    )
    out = []
    for x, widths, _, _, ids in dl:
        sync(device)
        t0 = time.perf_counter()
        logits = model(x.to(device))
        texts, confs = decode_batch(logits, CRNN.output_lengths(widths), charset)
        sync(device)
        per = (time.perf_counter() - t0) / len(ids)
        out += [
            {"id": i, "text": t, "confidence": round(c, 4), "seconds": per}
            for i, t, c in zip(ids, texts, confs, strict=True)
        ]
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="auto")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=None, help="first N samples only (smoke tests)")
    args = p.parse_args(argv)
    preds = predict(
        args.ckpt, args.manifest, args.batch_size, args.device, args.workers, args.limit
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(pr, ensure_ascii=False) + "\n" for pr in preds)
    print(f"wrote {len(preds)} predictions -> {args.out}")


if __name__ == "__main__":
    main()
