"""Device selection, checkpoint loading and CTC decoding shared by train and predict."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from htr.recog.charset import Charset
from htr.recog.model import CRNN, PACK_TAIL


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(device: torch.device) -> None:
    """Wait for queued GPU work, so wall-clock timings are honest."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def decode_batch(logits: torch.Tensor, lengths: torch.Tensor, charset: Charset):
    """Greedy CTC decode. Returns (texts, confidences).

    Confidence = mean max-probability over the frames that *emit* a character (argmax is
    not blank and not a repeat of the previous frame), which tracks recognition quality
    better than averaging all frames, since blank frames are almost always confident
    (Tarride et al. 2024). Empty predictions fall back to the all-frame mean.
    """
    probs = logits.float().softmax(2)  # (T, B, C)
    best_p, best_i = probs.max(2)
    texts, confs = [], []
    for b in range(logits.shape[1]):
        n = int(lengths[b])
        ids, ps = best_i[:n, b], best_p[:n, b]
        texts.append(charset.decode_greedy(ids.tolist()))
        prev = torch.cat([ids.new_full((1,), -1), ids[:-1]])
        emit = (ids != 0) & (ids != prev)
        confs.append(float(ps[emit].mean() if emit.any() else ps.mean()))
    return texts, confs


def log_probs_batch(logits: torch.Tensor, lengths: torch.Tensor) -> list:
    """Per-sample (T_b, C) float32 numpy log-probabilities, for beam search / LM decoding."""
    lp = logits.float().log_softmax(2).cpu().numpy()
    return [lp[: int(lengths[b]), b, :] for b in range(lp.shape[1])]


def checkpoint_info(path: Path | str) -> dict:
    """Which weights these are: file hash, epoch and the commit that trained them."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    return {
        "checkpoint": Path(path).as_posix(),
        "checkpoint_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16],
        "checkpoint_epoch": ckpt.get("epoch"),
        # None: trained before checkpoints recorded it
        "trained_at_commit": ckpt.get("provenance", {}).get("commit"),
    }


def pad_tail(cfg: dict) -> int:
    """Blank px every line needs after it for this checkpoint (0 unless it packs)."""
    return PACK_TAIL if cfg.get("pack", False) else 0


def load_checkpoint(path: Path | str, device: torch.device):
    # weights_only: a checkpoint is a pickle, and a full unpickle runs arbitrary code.
    ckpt = torch.load(path, map_location=device, weights_only=True)
    charset = Charset(ckpt["charset"])
    cfg = ckpt["config"]
    model = CRNN(
        len(charset),
        height=cfg["height"],
        hidden=cfg["hidden"],
        pool=cfg.get("pool", "avg"),  # older checkpoints (B0) predate these options
        ctc_shortcut=cfg.get("ctc_shortcut", False),
        width_stride=cfg.get("width_stride", 4),
        pack=cfg.get("pack", False),  # recipe v2; v1 checkpoints read padding
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, charset, cfg
