"""Train the B0 CRNN-CTC recognizer.

    # smoke test, a few minutes on Apple silicon (MPS)
    uv run python -m htr.recog.train --data data/iam --name smoke-iam --limit 512 --epochs 3
    # full runs (CUDA)
    uv run python -m htr.recog.train --data data/iam --name b0-iam
    uv run python -m htr.recog.train --data data/hindi --name b0-hindi --batch-size 64
    # recipe v2: the BiLSTM never reads padding (outputs no longer depend on the batch, so
    # val during training scores as the reporting protocol does); the LR scheduler counts
    # progress as early stopping does; up to 150 epochs
    uv run python -m htr.recog.train --data data/mix-iam-gnhk --name crnn-iam-gnhk-v2 \
        --pack --sched-threshold 0.005 --epochs 150

Writes runs/<name>/: best.pt (last epoch to improve val CER by at least --min-delta),
last.pt (for --resume), charset.json,
config.json (arguments + commit, command, device, versions), metrics.jsonl (one line per epoch),
train.log, and launches.jsonl (one line per start or resume). With --probe also probes.jsonl
(every probe set by character, per epoch), best-probe.pt and its readings. htr.eval.inspect turns
all of it into one page, during training too.

A folder that already holds a run is never mixed with a new one: pass --resume to continue it
or --overwrite to move its files to old-<timestamp>/ and start again.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from htr.data.manifest import read_manifest
from htr.eval.inspect import probe_row
from htr.eval.metrics import score
from htr.provenance import describe, provenance
from htr.recog.charset import Charset
from htr.recog.data import PAD_MULTIPLE, LineDataset, WidthBucketSampler, collate
from htr.recog.infer import decode_batch, pick_device, sync
from htr.recog.model import CRNN, PACK_TAIL

GPU_SHARE = 0.8  # most of the card's memory this process may hold


def make_logger(path: Path):
    """print() that also appends to runs/<name>/train.log (readable while training)."""

    def log(msg: str) -> None:
        print(msg, flush=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}\n")

    return log


def prepare_run_dir(run: Path, resume: bool, overwrite: bool) -> bool:
    """Make the run folder safe to write to. Returns True if there is a run to resume."""
    run.mkdir(parents=True, exist_ok=True)
    if not any((run / f).exists() for f in ("metrics.jsonl", "last.pt", "best.pt")):
        return False  # nothing trained here yet: --resume then simply starts the run
    if resume:
        if not (run / "last.pt").exists():
            raise SystemExit(f"{run} already holds a run but no last.pt: cannot --resume")
        return True
    if not overwrite:
        raise SystemExit(f"{run} already holds a run: pass --resume or --overwrite")
    old = run / f"old-{time.strftime('%Y%m%d-%H%M%S')}"
    files = [f for f in run.iterdir() if not f.name.startswith("old-")]
    old.mkdir()
    for f in files:
        f.rename(old / f.name)
    return False


def ctc_loss_fn(device: torch.device):
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    def loss(logits, out_lens, targets, target_lens):
        log_probs = logits.float().log_softmax(2)
        if device.type == "mps":  # CTC isn't reliably implemented on MPS: compute on CPU
            log_probs, out_lens = log_probs.cpu(), out_lens.cpu()
        return ctc(log_probs, targets.cpu(), out_lens, target_lens.cpu())

    return loss


def ctc_min_frames(targets: torch.Tensor, tlens: torch.Tensor) -> torch.Tensor:
    """Fewest frames CTC needs per sample: label length + one blank per repeated neighbour."""
    out, k = [], 0
    for n in tlens.tolist():
        t = targets[k : k + n]
        out.append(n + int((t[1:] == t[:-1]).sum()))
        k += n
    return torch.tensor(out, dtype=torch.long)


@torch.no_grad()
def read_all(model, loader, charset, device) -> tuple[list[str], list[str], list[str]]:
    """(ids, references, readings) of every line in the loader."""
    model.eval()
    names, refs, hyps = [], [], []
    for x, widths, _, _, ids in loader:
        logits = model(x.to(device), widths)
        texts, _ = decode_batch(logits, CRNN.output_lengths(widths, model.width_stride), charset)
        hyps += texts
        refs += [loader.dataset.text_by_id[i] for i in ids]
        names += ids
    return names, refs, hyps


def evaluate(model, loader, charset, device) -> dict:
    _, refs, hyps = read_all(model, loader, charset, device)
    s = score(refs, hyps)
    return {"cer": s.cer, "wer": s.wer, "exact_match": s.exact_match}


def parse_probe(arg: str) -> list[str]:
    name, sep, path = arg.partition("=")
    if not (name and sep and path):
        raise argparse.ArgumentTypeError(f"expected NAME=MANIFEST, got {arg!r}")
    return [name, path]  # a list, as config.json gives it back


def end_process(code: int = 0) -> None:
    """End this Windows process now, without any cleanup. Call it once every file is closed.

    After training on CUDA, a normal exit aborts with 0xC0000409, so a finished run looks failed.
    os._exit aborts too: it skips Python's cleanup but not that of the loaded DLLs.
    TerminateProcess skips both. Loader workers notice that their parent is gone and exit.
    """
    import ctypes

    sys.stdout.flush()
    sys.stderr.flush()
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    kernel32.TerminateProcess(kernel32.GetCurrentProcess(), code)


def main(argv: list[str] | None = None, hard_exit: bool = False) -> None:
    """hard_exit: end the process right after the last log line (Windows command line only)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data", required=True, help="dataset dir with train/val.jsonl")
    p.add_argument("--name", required=True)
    p.add_argument("--out", default="runs")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--height", type=int, default=64)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument(
        "--patience", type=int, default=15, help="early stop after N epochs w/o val CER gain"
    )
    p.add_argument(
        "--workers",
        type=int,
        default=None,
        help="data-loading processes (default: half the CPU cores, max 8)",
    )
    p.add_argument(
        "--width-stride",
        type=int,
        choices=(2, 4),
        default=4,
        help="CNN width downsampling (4 = B0)",
    )
    p.add_argument("--margin", type=int, default=0, help="blank px added at both line ends")
    p.add_argument(
        "--train-fraction", type=float, default=None, help="random train subset; val stays whole"
    )
    p.add_argument(
        "--epoch-samples",
        type=int,
        default=None,
        help="samples per epoch (default: one pass); set it to the full train size when training on a "
        "--train-fraction subset so every run follows the same schedule",
    )
    p.add_argument("--limit", type=int, default=None, help="cap samples per split (smoke tests)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="continue from runs/<name>/last.pt")
    mode.add_argument(
        "--overwrite",
        action="store_true",
        help="start again in a used run folder; its files move to old-<timestamp>/",
    )
    p.add_argument(
        "--no-augment", action="store_true", help="disable training augmentation (ablation)"
    )
    p.add_argument(
        "--min-delta",
        type=float,
        default=0.005,
        help="relative val-CER gain needed to count as a new best (0.005 = 0.5%%)",
    )
    p.add_argument(
        "--pool", choices=["avg", "max"], default="avg", help="height collapse (B0: avg)"
    )
    p.add_argument("--ctc-shortcut", action="store_true", help="auxiliary CTC head on CNN features")
    p.add_argument(
        "--pack",
        action="store_true",
        help="recipe v2: the BiLSTM reads each line only to its true length (no padding), so "
        "outputs no longer depend on the batch; val then scores as the reporting protocol does",
    )
    p.add_argument(
        "--sched-threshold",
        type=float,
        default=1e-4,
        help="relative val-CER gain the LR scheduler counts as progress (v1: 1e-4, torch's "
        "default; recipe v2: 0.005, the same as --min-delta)",
    )
    p.add_argument(
        "--probe",
        type=parse_probe,
        action="append",
        default=[],
        metavar="NAME=MANIFEST",
        help="also read this set after every epoch and log it by character to probes.jsonl. Probes "
        "never steer the learning rate, early stopping or best.pt; the epoch with the lowest mean "
        "CER over them is kept as best-probe.pt",
    )
    p.add_argument(
        "--shortcut-weight", type=float, default=0.1, help="weight of the shortcut CTC loss"
    )
    args = p.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    if args.workers is None:
        args.workers = min(8, max(1, (os.cpu_count() or 4) // 2))
    if device.type == "cuda":
        # Off: autotuning re-ran for every new batch width and after every start or resume
        # (~20 min each; 1.9 h of B0+'s 4.3 h). B0 trained without it in 2.1 h.
        torch.backends.cudnn.benchmark = False
        # Lines of many widths leave the cache in pieces: it grew to 12 GB on a 6 GB card with 3.3 GB
        # in use, and Windows moved the rest to system RAM (epochs 2-9x slower, one hang). At the
        # cap PyTorch frees its unused pieces and goes on.
        torch.cuda.set_per_process_memory_fraction(GPU_SHARE)
    run = Path(args.out) / args.name
    resuming = prepare_run_dir(run, args.resume, args.overwrite)
    log = make_logger(run / "train.log")
    info = provenance("htr.recog.train", sys.argv[1:] if argv is None else argv, device)
    log(f"{describe(info)} | seed {args.seed}")
    with (run / "launches.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(info) + "\n")
    config = {**vars(args), "train_pad_multiple": PAD_MULTIPLE}
    data = Path(args.data)

    charset = Charset.from_texts(s.text for s in read_manifest(data / "train.jsonl"))
    if resuming and (run / "config.json").exists():
        # config.json keeps describing the original start; say what this launch does differently
        old = json.loads((run / "config.json").read_text(encoding="utf-8"))
        changed = [
            f"{k} {old[k]!r} -> {v!r}"
            for k, v in config.items()
            if k in old and old[k] != v and k not in ("resume", "overwrite")
        ]
        if changed:
            log(f"WARNING: resuming with changed arguments: {', '.join(changed)}")
    else:
        charset.save(run / "charset.json")
        (run / "config.json").write_text(
            json.dumps({**config, "provenance": info}, indent=2), encoding="utf-8"
        )

    train_ds = LineDataset(
        data / "train.jsonl",
        charset,
        args.height,
        train=True,
        limit=args.limit,
        augment=not args.no_augment,
        margin=args.margin,
        fraction=args.train_fraction,
        seed=args.seed,
    )
    val_ds = LineDataset(
        data / "val.jsonl", charset, args.height, limit=args.limit, margin=args.margin
    )
    tail = PACK_TAIL if args.pack else 0  # blank px after each line, see model.CRNN
    loader_kw = {
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.workers > 0,
    }
    train_dl = DataLoader(
        train_ds,
        batch_sampler=WidthBucketSampler(
            train_ds.widths, args.batch_size, True, args.seed, epoch_size=args.epoch_samples
        ),
        collate_fn=partial(collate, pad_multiple=PAD_MULTIPLE, min_tail=tail),
        **loader_kw,
    )
    val_dl = DataLoader(
        val_ds,
        batch_sampler=WidthBucketSampler(val_ds.widths, args.batch_size * 2, False),
        collate_fn=partial(collate, min_tail=tail),
        **loader_kw,
    )

    def eval_loader(ds):
        return DataLoader(
            ds,
            batch_sampler=WidthBucketSampler(ds.widths, args.batch_size * 2, False),
            collate_fn=partial(collate, min_tail=tail),
            num_workers=0,  # small sets: Windows takes longer to start workers than to read them
            pin_memory=device.type == "cuda",
        )

    probes = {
        name: eval_loader(
            LineDataset(path, charset, args.height, limit=args.limit, margin=args.margin)
        )
        for name, path in args.probe
    }
    # A fixed few training lines per dataset, read without augmentation: how well what was
    # trained on is known. Far below the probes' CER = learnt by heart.
    seen = {}
    if probes:
        groups: dict[str, list] = {}
        for s in train_ds.samples:
            groups.setdefault(s.source.split(" (")[0] or "train", []).append(s)
        for name, group in sorted(groups.items()):
            ds = LineDataset(data / "train.jsonl", charset, args.height, limit=1)
            ds.samples = random.Random(0).sample(group, min(150, len(group)))
            ds.margin = args.margin
            ds.widths = [ds._scaled_width(s) for s in ds.samples]
            ds.text_by_id = {s.id: s.text for s in ds.samples}
            seen[name] = eval_loader(ds)

    model = CRNN(
        len(charset),
        args.height,
        args.hidden,
        pool=args.pool,
        ctc_shortcut=args.ctc_shortcut,
        width_stride=args.width_stride,
        pack=args.pack,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=5, threshold=args.sched_threshold
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = ctc_loss_fn(device)
    start, best, stale, best_probe = 1, math.inf, 0, math.inf

    if resuming:
        ck = torch.load(run / "last.pt", map_location=device, weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if ck.get("scaler"):  # empty when the run was saved without CUDA
            scaler.load_state_dict(ck["scaler"])
        start, best, stale = ck["epoch"] + 1, ck["best"], ck["stale"]
        best_probe = ck.get("best_probe", math.inf)
        log(f"resumed from epoch {ck['epoch']} (best val CER {best:.4f})")
        if stale >= args.patience:
            # no return here: the end of main exits cleanly on Windows after CUDA
            log(f"run already early-stopped (no improvement for {stale} epochs); nothing to do")
            start = args.epochs + 1
        # fresh randomness for the remaining epochs, instead of replaying epoch 1's order
        random.seed(args.seed + start)
        np.random.seed(args.seed + start)
        torch.manual_seed(args.seed + start)
        train_dl.batch_sampler.rng.seed(args.seed + start)

    n_params = sum(p.numel() for p in model.parameters())
    log(
        f"device={device} params={n_params / 1e6:.2f}M classes={len(charset)} "
        f"train={len(train_ds)} val={len(val_ds)} workers={args.workers}"
    )

    for epoch in range(start, args.epochs + 1):
        model.train()
        t0 = time.time()
        total = torch.zeros((), device=device)  # summed on-device: no CPU-GPU sync per batch
        grad = torch.zeros((), device=device)
        n, steps, data_wait, infeasible = 0, 0, 0.0, 0
        t_fetch = time.perf_counter()
        for x, widths, targets, tlens, _ in train_dl:
            data_wait += time.perf_counter() - t_fetch  # time the loop sat waiting for a batch
            x = x.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits, aux = model(x, widths, return_shortcut=True)
            out_lens = CRNN.output_lengths(widths, model.width_stride)
            infeasible += int((out_lens < ctc_min_frames(targets, tlens)).sum())
            loss = loss_fn(logits, out_lens, targets, tlens)
            if aux is not None:
                loss = loss + args.shortcut_weight * loss_fn(aux, out_lens, targets, tlens)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            grad += torch.nan_to_num(norm.detach(), nan=0.0, posinf=0.0, neginf=0.0)
            steps += 1
            scaler.step(opt)
            scaler.update()
            total += loss.detach().to(device) * x.shape[0]
            n += x.shape[0]
            t_fetch = time.perf_counter()
        sync(device)
        train_seconds = time.time() - t0

        t_val = time.time()
        val = evaluate(model, val_dl, charset, device)
        val_seconds = time.time() - t_val
        sched.step(val["cer"])
        t_probe, probe_cer, probe_reads = time.time(), {}, {}
        for name, dl in probes.items():
            ids, refs, hyps = read_all(model, dl, charset, device)
            found = probe_row(refs, hyps)
            probe_cer[name], probe_reads[name] = found["cer"], (ids, hyps)
            with (run / "probes.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"epoch": epoch, "probe": name, **found}) + "\n")
        known = {k: evaluate(model, dl, charset, device)["cer"] for k, dl in seen.items()}
        row = {
            "epoch": epoch,
            "train_loss": total.item() / max(n, 1),
            **{f"val_{k}": v for k, v in val.items()},
            "lr": opt.param_groups[0]["lr"],
            "seconds": round(time.time() - t0, 1),
            "train_seconds": round(train_seconds, 1),
            "val_seconds": round(val_seconds, 1),
            "data_wait_pct": round(100 * data_wait / max(train_seconds, 1e-9), 1),
            "samples_per_sec": round(n / max(train_seconds, 1e-9), 1),
            "ctc_infeasible": infeasible,  # lines too narrow for their label: zero loss, no gradient
            "grad_norm": round(grad.item() / max(steps, 1), 3),  # before clipping at 5
            "amp_scale": scaler.get_scale(),
        }
        if device.type == "cuda":
            row["gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            row["gpu_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        if probes:
            row["probe_cer"], row["train_cer_by_source"] = probe_cer, known
            row["probe_seconds"] = round(time.time() - t_probe, 1)
        with (run / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

        checkpoint = {
            "model": model.state_dict(),
            "charset": charset.chars,
            "config": config,
            "provenance": info,
            "epoch": epoch,
            "val_cer": val["cer"],
        }

        # A new best must beat the old one by min_delta (relative): stops one-character noise
        # wins from resetting early stopping and replacing a checkpoint that's just as good.
        improved = val["cer"] < best * (1 - args.min_delta)
        if improved:
            best, stale = val["cer"], 0
            torch.save(checkpoint, run / "best.pt")
        else:
            stale += 1
        mean_probe = sum(probe_cer.values()) / len(probe_cer) if probe_cer else math.inf
        if mean_probe < best_probe:
            best_probe = mean_probe
            torch.save({**checkpoint, "probe_cer": probe_cer}, run / "best-probe.pt")
            for name, (ids, hyps) in probe_reads.items():
                with (run / f"probe-{name}.jsonl").open("w", encoding="utf-8") as f:
                    for i, text in zip(ids, hyps, strict=True):
                        f.write(json.dumps({"id": i, "text": text}, ensure_ascii=False) + "\n")
        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "best": best,
                "stale": stale,
                "best_probe": best_probe,
            },
            run / "last.pt",
        )
        log(
            f"epoch {epoch:3d}  loss {row['train_loss']:.3f}  val CER {val['cer'] * 100:6.2f}%  "
            f"WER {val['wer'] * 100:6.2f}%  lr {row['lr']:.1e}  {row['seconds']}s "
            f"(train {row['train_seconds']}s, val {row['val_seconds']}s, "
            f"data-wait {row['data_wait_pct']}%, {row['samples_per_sec']:.0f} samples/s)"
            f"{'  *best' if improved else ''}"
        )
        if probe_cer:
            sets = "  ".join(f"{k} {v * 100:.2f}%" for k, v in probe_cer.items())
            log(
                f"           probes: {sets}  (seen lines: "
                + ", ".join(f"{k} {v * 100:.1f}%" for k, v in known.items())
                + ")"
            )
        if stale >= args.patience:
            log(f"early stop: no val CER improvement for {args.patience} epochs")
            break

    log(f"best val CER {best * 100:.2f}% -> {run / 'best.pt'}")

    if hard_exit and sys.platform == "win32":
        end_process()
    del train_dl, val_dl
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(hard_exit=True)
