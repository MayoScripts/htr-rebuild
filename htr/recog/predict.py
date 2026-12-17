"""Run a trained recognizer over a manifest and write predictions for htr.eval.run.

    uv run python -m htr.recog.predict --ckpt runs/b0-iam/best.pt \
        --manifest data/iam/val.jsonl --out runs/b0-iam/iam-val.jsonl

    # with a character n-gram LM (beam search); alpha/beta from htr.recog.lm_tune
    uv run python -m htr.recog.predict --ckpt runs/b0-iam/best.pt \
        --manifest data/iam/val.jsonl --out runs/b0-iam/iam-val-lm.jsonl \
        --lm runs/lm/iam-char6.json.gz --lm-params runs/b0-iam/lm-params.json

Batch size 1 is the default and the reporting protocol: the BiLSTM reads padding, so a line's
output depends on what it is batched with. Larger batches are faster but change some outputs.

Each line: {"id", "text", "confidence", "seconds"}. Seconds = model + decode time per
sample (batch time / batch size, beam search included), excluding disk I/O.
Next to it, <out>.meta.json records the checkpoint, manifest, batch size, padding, LM settings,
commit and device; htr.eval.run copies it into the score.
Confidence always comes from the greedy path (post-CTC mean, see infer.decode_batch).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from htr.provenance import provenance
from htr.recog.data import PAD_MULTIPLE, LineDataset, WidthBucketSampler, collate
from htr.recog.infer import (
    checkpoint_info,
    decode_batch,
    load_checkpoint,
    log_probs_batch,
    pad_tail,
    pick_device,
    sync,
)
from htr.recog.model import CRNN


@torch.no_grad()
def predict(
    ckpt: str,
    manifest: str,
    batch_size: int = 1,
    device_name: str = "auto",
    workers: int = 2,
    limit: int | None = None,
    lm_path: str | None = None,
    alpha: float = 0.5,
    beta: float = 1.0,
    beam: int = 16,
    save_logprobs: str | None = None,
    pad_multiple: int = PAD_MULTIPLE,
):
    """save_logprobs: also write each sample's (T, C) CTC log-probs as float16 to an .npz
    (keys = sample ids, plus "_charset"), for ensembling and offline decoding."""
    lm = None
    if lm_path:
        from htr.recog.lm import CharNGramLM, ctc_beam_search  # numpy-only, loaded on demand

        lm = CharNGramLM.load(lm_path)
    device = pick_device(device_name)
    model, charset, cfg = load_checkpoint(ckpt, device)
    ds = LineDataset(manifest, charset, cfg["height"], limit=limit, margin=cfg.get("margin", 0))
    dl = DataLoader(
        ds,
        batch_sampler=WidthBucketSampler(ds.widths, batch_size, shuffle=False),
        collate_fn=partial(collate, pad_multiple=pad_multiple, min_tail=pad_tail(cfg)),
        num_workers=workers,
    )
    out, saved = [], {}
    for x, widths, _, _, ids in dl:
        sync(device)
        t0 = time.perf_counter()
        logits = model(x.to(device), widths)
        lengths = CRNN.output_lengths(widths, model.width_stride)
        texts, confs = decode_batch(logits, lengths, charset)
        if lm is not None:
            texts = [
                ctc_beam_search(lp, charset.chars, lm, alpha=alpha, beta=beta, beam_width=beam)[0]
                for lp in log_probs_batch(logits, lengths)
            ]
        sync(device)
        per = (time.perf_counter() - t0) / len(ids)
        out += [
            {"id": i, "text": t, "confidence": round(c, 4), "seconds": per}
            for i, t, c in zip(ids, texts, confs, strict=True)
        ]
        if save_logprobs:
            for i, lp in zip(ids, log_probs_batch(logits, lengths), strict=True):
                saved[i] = lp.astype(np.float16)
    if save_logprobs:
        Path(save_logprobs).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_logprobs, _charset=np.array(charset.chars), **saved)
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument(
        "--pad-multiple",
        type=int,
        default=PAD_MULTIPLE,
        help="pad each line on the right to a multiple of N px, as training does (1 = off)",
    )
    p.add_argument("--device", default="auto")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=None, help="first N samples only (smoke tests)")
    p.add_argument("--lm", default=None, help="character n-gram LM (.json.gz) for beam search")
    p.add_argument(
        "--lm-params", default=None, help="JSON with tuned alpha/beta (htr.recog.lm_tune)"
    )
    p.add_argument("--alpha", type=float, default=0.5, help="LM weight")
    p.add_argument("--beta", type=float, default=1.0, help="per-character insertion bonus")
    p.add_argument("--beam", type=int, default=16)
    p.add_argument("--save-logprobs", default=None, help="also write per-frame log-probs (.npz)")
    args = p.parse_args(argv)
    if args.lm_params:
        tuned = json.loads(Path(args.lm_params).read_text(encoding="utf-8"))
        args.alpha, args.beta = tuned["alpha"], tuned["beta"]
    meta = {
        **provenance(
            "htr.recog.predict", sys.argv[1:] if argv is None else argv, pick_device(args.device)
        ),
        **checkpoint_info(args.ckpt),
        "manifest": args.manifest,
        "batch_size": args.batch_size,
        "pad_multiple": args.pad_multiple,
        "limit": args.limit,
    }
    if args.lm:
        meta["lm"] = {"path": args.lm, "alpha": args.alpha, "beta": args.beta, "beam": args.beam}
    preds = predict(
        args.ckpt,
        args.manifest,
        args.batch_size,
        args.device,
        args.workers,
        args.limit,
        lm_path=args.lm,
        alpha=args.alpha,
        beta=args.beta,
        beam=args.beam,
        save_logprobs=args.save_logprobs,
        pad_multiple=args.pad_multiple,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(pr, ensure_ascii=False) + "\n" for pr in preds)
    Path(f"{args.out}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {len(preds)} predictions -> {args.out}")


if __name__ == "__main__":
    main()
