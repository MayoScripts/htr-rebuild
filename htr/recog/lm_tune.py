"""Tune LM decoding weights (alpha, beta) on the validation set, never on test.

    uv run python -m htr.recog.lm_tune --ckpt runs/b0-iam/best.pt \
        --manifest data/iam/val.jsonl --lm runs/lm/iam-char6.json.gz \
        --out runs/b0-iam/lm-params.json

Runs the model once (batch size 1 and padding as in htr.recog.predict), caches per-line
log-probabilities, grid-searches alpha/beta with CTC beam search, and writes
{"alpha", "beta", "cer", "greedy_cer", "grid", "run"}. A manifest with test samples is refused.
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from htr.data.manifest import read_manifest
from htr.eval.metrics import score
from htr.provenance import provenance
from htr.recog.data import PAD_MULTIPLE, LineDataset, WidthBucketSampler, collate
from htr.recog.infer import (
    checkpoint_info,
    decode_batch,
    load_checkpoint,
    log_probs_batch,
    pad_tail,
    pick_device,
)
from htr.recog.lm import CharNGramLM, tune
from htr.recog.model import CRNN


@torch.no_grad()
def collect(
    ckpt: str,
    manifest: str,
    device_name: str = "auto",
    limit: int | None = None,
    pad_multiple: int = PAD_MULTIPLE,
    batch_size: int = 1,
):
    device = pick_device(device_name)
    model, charset, cfg = load_checkpoint(ckpt, device)
    ds = LineDataset(manifest, charset, cfg["height"], limit=limit, margin=cfg.get("margin", 0))
    dl = DataLoader(
        ds,
        batch_sampler=WidthBucketSampler(ds.widths, batch_size, shuffle=False),
        collate_fn=partial(collate, pad_multiple=pad_multiple, min_tail=pad_tail(cfg)),
        num_workers=0,
    )
    lps, refs, greedy = [], [], []
    for x, widths, _, _, ids in dl:
        logits = model(x.to(device), widths)
        lengths = CRNN.output_lengths(widths, model.width_stride)
        lps += log_probs_batch(logits, lengths)
        greedy += decode_batch(logits, lengths, charset)[0]
        refs += [ds.text_by_id[i] for i in ids]
    return lps, refs, greedy, charset


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument(
        "--manifest",
        required=True,
        action="append",
        help="validation manifest (never test); repeat it to tune on several sets at once: "
        "the pooled CER decides, and each set's CER is reported",
    )
    p.add_argument("--lm", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--beam", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument(
        "--pad-multiple",
        type=int,
        default=PAD_MULTIPLE,
        help="pad each line on the right to a multiple of N px, as training does (1 = off)",
    )
    p.add_argument("--device", default="auto")
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args(argv)
    for m in args.manifest:
        if any(s.split == "test" for s in read_manifest(m)):
            p.error(f"{m} holds test samples: tune on val")

    lps, refs, greedy, groups = [], [], [], []
    for m in args.manifest:
        lp_m, refs_m, greedy_m, charset = collect(
            args.ckpt, m, args.device, args.limit, args.pad_multiple, args.batch_size
        )
        lps += lp_m
        refs += refs_m
        greedy += greedy_m
        groups += [m] * len(refs_m)
    several = len(args.manifest) > 1
    best = tune(
        lps, refs, charset.chars, CharNGramLM.load(args.lm), beam_width=args.beam,
        groups=groups if several else None,
    )  # fmt: skip
    best["greedy_cer"] = score(refs, greedy).cer
    if several:
        best["greedy_by_group"] = {
            m: score(
                [r for r, g in zip(refs, groups, strict=True) if g == m],
                [h for h, g in zip(greedy, groups, strict=True) if g == m],
            ).cer
            for m in args.manifest
        }
    best["run"] = {
        **provenance(
            "htr.recog.lm_tune", sys.argv[1:] if argv is None else argv, pick_device(args.device)
        ),
        **checkpoint_info(args.ckpt),
        "manifest": args.manifest if several else args.manifest[0],
        "batch_size": args.batch_size,
        "pad_multiple": args.pad_multiple,
        "lm": args.lm,
        "beam": args.beam,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(best, indent=2), encoding="utf-8")
    print(
        f"greedy CER {best['greedy_cer'] * 100:.2f}% -> LM CER {best['cer'] * 100:.2f}% "
        f"(alpha={best['alpha']}, beta={best['beta']}) -> {args.out}"
    )


if __name__ == "__main__":
    main()
