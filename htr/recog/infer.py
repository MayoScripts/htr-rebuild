"""Device selection, checkpoint loading and CTC decoding shared by train and predict."""

from __future__ import annotations

from pathlib import Path

import torch

from htr.recog.charset import Charset
from htr.recog.model import CRNN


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
    """Greedy CTC decode. Returns (texts, confidences); confidence = mean max-prob per frame."""
    probs = logits.float().softmax(2)  # (T, B, C)
    best_p, best_i = probs.max(2)
    texts, confs = [], []
    for b in range(logits.shape[1]):
        n = int(lengths[b])
        texts.append(charset.decode_greedy(best_i[:n, b].tolist()))
        confs.append(float(best_p[:n, b].mean()))
    return texts, confs


def load_checkpoint(path: Path | str, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    charset = Charset(ckpt["charset"])
    cfg = ckpt["config"]
    model = CRNN(len(charset), height=cfg["height"], hidden=cfg["hidden"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, charset, cfg
