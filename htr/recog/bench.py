"""Per-line recognition latency at batch 1: preprocessing, forward pass and greedy decode, timed apart.

The deployment target is an ARM CPU at batch 1, so that is the default. The gate for the
offline tool is p90 total < 200 ms/line.

    # on the machine with data/: export a seeded sample of val lines (PNG bytes + text) to one file
    uv run python -m htr.recog.bench --export-sample runs/bench/iam-val-200.npz \
        --manifest data/iam/val.jsonl --n 200

    # anywhere (no data/ needed): a trained checkpoint, or an untrained model of a given shape
    uv run python -m htr.recog.bench --sample iam-val-200.npz --ckpt best.pt --threads 4
    uv run python -m htr.recog.bench --sample iam-val-200.npz --width-stride 2 --json out.json

The sample keeps the original images, so the decode + resize cost is part of the timing,
as it would be in the tool. Untrained models get random weights: their output is noise but
their latency is the same as a trained model of that shape.
"""

from __future__ import annotations

import argparse
import io
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch

from htr.data.manifest import read_manifest
from htr.recog.charset import Charset
from htr.recog.data import PAD_MULTIPLE, collate, load_image
from htr.recog.infer import decode_batch, load_checkpoint, pad_tail, pick_device, sync
from htr.recog.model import CRNN

GATE_MS = 200.0


def export_sample(manifest: str, out: str, n: int = 200, seed: int = 0) -> int:
    """Write n seeded-random samples of a manifest (original image bytes, ids, texts) to one .npz."""
    root = Path(manifest).parent
    samples = read_manifest(manifest)
    pick = sorted(random.Random(seed).sample(range(len(samples)), min(n, len(samples))))
    ids, texts, blobs = [], [], []
    for i in pick:
        s = samples[i]
        ids.append(s.id)
        texts.append(s.text)
        blobs.append(np.frombuffer(s.image_path(root).read_bytes(), dtype=np.uint8))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(  # images as one byte buffer + offsets, so loading needs no pickle
        out,
        ids=np.array(ids),
        texts=np.array(texts),
        data=np.concatenate(blobs) if blobs else np.zeros(0, np.uint8),
        offsets=np.cumsum([0] + [len(b) for b in blobs]).astype(np.int64),
        source=np.array(str(manifest)),
    )
    return len(pick)


def load_sample(path: str) -> tuple[list[str], list[bytes]]:
    with np.load(path) as z:
        data, off = z["data"], z["offsets"]
        blobs = [data[off[k] : off[k + 1]].tobytes() for k in range(len(off) - 1)]
        return [str(i) for i in z["ids"]], blobs


def build_model(
    ckpt: str | None, width_stride: int, classes: int, device: torch.device
) -> tuple[CRNN, Charset, dict]:
    if ckpt:
        return load_checkpoint(ckpt, device)
    charset = Charset([chr(0x4E00 + k) for k in range(classes - 1)])  # placeholder symbols
    cfg = {"height": 64, "hidden": 256, "width_stride": width_stride, "margin": 0}
    model = CRNN(len(charset), height=64, hidden=256, width_stride=width_stride).to(device)
    model.eval()
    return model, charset, cfg


def _stats(ms: list[float]) -> dict:
    a = np.asarray(ms)
    return {
        "mean": float(a.mean()),
        "p50": float(np.percentile(a, 50)),
        "p90": float(np.percentile(a, 90)),
        "p99": float(np.percentile(a, 99)),
        "max": float(a.max()),
    }


@torch.no_grad()
def bench(
    sample: str,
    ckpt: str | None = None,
    width_stride: int = 4,
    classes: int = 80,
    device_name: str = "cpu",
    threads: int | None = None,
    warmup: int = 10,
    limit: int | None = None,
    pad_multiple: int = PAD_MULTIPLE,
) -> dict:
    if threads:
        torch.set_num_threads(threads)
    device = pick_device(device_name)
    model, charset, cfg = build_model(ckpt, width_stride, classes, device)
    ids, blobs = load_sample(sample)
    if limit:
        ids, blobs = ids[:limit], blobs[:limit]
    height, margin = cfg["height"], cfg.get("margin", 0)

    def run(blob: bytes) -> tuple[float, float, float, int]:
        t0 = time.perf_counter()
        arr = load_image(io.BytesIO(blob), height, margin=margin)
        item = (torch.from_numpy(arr), torch.empty(0, dtype=torch.long), "")
        x, widths, *_ = collate([item], pad_multiple, pad_tail(cfg))  # as htr.recog.predict
        x = x.to(device)
        sync(device)
        t1 = time.perf_counter()
        logits = model(x, widths)
        sync(device)
        t2 = time.perf_counter()
        lengths = CRNN.output_lengths(widths, model.width_stride)
        decode_batch(logits.cpu(), lengths, charset)
        t3 = time.perf_counter()
        return (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, arr.shape[1]

    for k in range(min(warmup, len(blobs))):  # warm allocator and kernels on real widths
        run(blobs[k])
    pre, fwd, dec, tot, line_widths = [], [], [], [], []
    t_all = time.perf_counter()
    for blob in blobs:
        a, b, c, w = run(blob)
        pre.append(a)
        fwd.append(b)
        dec.append(c)
        tot.append(a + b + c)
        line_widths.append(w)
    wall = time.perf_counter() - t_all
    total = _stats(tot)
    return {
        "model": ckpt or f"untrained CRNN, width stride {width_stride}",
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "width_stride": model.width_stride,
        "device": str(device),
        "threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "machine": f"{platform.system()} {platform.machine()} {platform.processor()}".strip(),
        "sample": str(sample),
        "lines": len(blobs),
        "warmup": min(warmup, len(blobs)),
        "pad_multiple": pad_multiple,
        "width_px": _stats(line_widths),
        "ms": {"pre": _stats(pre), "forward": _stats(fwd), "decode": _stats(dec), "total": total},
        "lines_per_s": len(blobs) / wall,
        "gate_ms": GATE_MS,
        "gate_pass": total["p90"] < GATE_MS,
    }


def format_report(r: dict) -> str:
    lines = [
        f"{r['model']}: {r['params_m']}M params, stride {r['width_stride']}, "
        f"{r['device']} x{r['threads']} threads, torch {r['torch']}, {r['machine']}",
        f"{r['lines']} lines from {r['sample']} (warmup {r['warmup']}, padded to x{r['pad_multiple']}), "
        f"width px mean {r['width_px']['mean']:.0f} / p90 {r['width_px']['p90']:.0f}",
        "| stage | mean | p50 | p90 | p99 | max |",
        "|---|---|---|---|---|---|",
    ]
    for stage, s in r["ms"].items():
        lines.append(
            f"| {stage} | {s['mean']:.1f} | {s['p50']:.1f} | {s['p90']:.1f} | "
            f"{s['p99']:.1f} | {s['max']:.1f} |"
        )
    verdict = "PASS" if r["gate_pass"] else "FAIL"
    lines.append(
        f"{r['lines_per_s']:.1f} lines/s; gate p90 total < {r['gate_ms']:.0f} ms: {verdict} "
        f"({r['ms']['total']['p90']:.1f} ms)"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--export-sample", default=None, help="write a sample .npz from --manifest, then exit"
    )
    p.add_argument("--manifest", default=None, help="source manifest for --export-sample")
    p.add_argument("--n", type=int, default=200, help="lines in the exported sample")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sample", default=None, help="sample .npz written by --export-sample")
    p.add_argument("--ckpt", default=None, help="trained checkpoint; omit for an untrained model")
    p.add_argument(
        "--width-stride", type=int, default=4, choices=(2, 4), help="untrained model only"
    )
    p.add_argument("--classes", type=int, default=80, help="untrained model only, incl. blank")
    p.add_argument("--device", default="cpu", help="cpu (deployment target), mps, cuda or auto")
    p.add_argument("--threads", type=int, default=None, help="torch intra-op threads")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--limit", type=int, default=None, help="first N lines of the sample only")
    p.add_argument(
        "--pad-multiple",
        type=int,
        default=PAD_MULTIPLE,
        help="pad each line on the right to a multiple of N px, as training does (1 = off)",
    )
    p.add_argument("--json", default=None, help="also write the full result as JSON")
    args = p.parse_args(argv)

    if args.export_sample:
        if not args.manifest:
            p.error("--export-sample needs --manifest")
        k = export_sample(args.manifest, args.export_sample, args.n, args.seed)
        size = Path(args.export_sample).stat().st_size / 1e6
        print(f"wrote {k} lines ({size:.1f} MB) -> {args.export_sample}")
        return
    if not args.sample:
        p.error("--sample is required (or --export-sample to make one)")
    r = bench(
        args.sample,
        args.ckpt,
        args.width_stride,
        args.classes,
        args.device,
        args.threads,
        args.warmup,
        args.limit,
        args.pad_multiple,
    )
    print(format_report(r))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(r, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
