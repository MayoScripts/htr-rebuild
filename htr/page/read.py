"""Read a page: find its lines (htr.page.lines or htr.page.detect), recognize each, join them in
reading order."""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from htr.eval.page import reading_order
from htr.page.lines import LineParams, find_lines
from htr.recog.data import PAD_MULTIPLE, prepare_image
from htr.recog.infer import (
    decode_batch,
    load_checkpoint,
    log_probs_batch,
    pad_tail,
    pick_device,
    sync,
)
from htr.recog.model import CRNN


def load_page(path: Path | str, mode: str = "L") -> np.ndarray:
    """uint8, grayscale unless mode is "RGB"; EXIF rotation applied (as the photo is displayed)."""
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert(mode))


def cut_quad(gray: np.ndarray, quad) -> np.ndarray:
    """The slanted rectangle (corners clockwise from top left) as an upright crop."""
    import cv2

    (x0, y0), (x1, y1), _, (x3, y3) = quad
    w = max(8, round(float(np.hypot(x1 - x0, y1 - y0))))
    h = max(8, round(float(np.hypot(x3 - x0, y3 - y0))))
    src = np.float32([[x0, y0], [x1, y1], [x3, y3]])
    m = cv2.getAffineTransform(np.float32([[0, 0], [w, 0], [0, h]]), src)
    return cv2.warpAffine(
        gray, m, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderValue=255
    )


class PageReader:
    def __init__(
        self,
        ckpt: str,
        device: str = "cpu",
        params: LineParams | None = None,
        lm: str | None = None,
        alpha: float = 0.5,
        beta: float = 1.0,
        beam: int = 16,
        pad_multiple: int = PAD_MULTIPLE,
        detector=None,
    ):
        """detector: a htr.page.detect.TextDetector; None finds lines with htr.page.lines."""
        self.device = pick_device(device)
        self.model, self.charset, self.cfg = load_checkpoint(ckpt, self.device)
        self.params = params or LineParams()
        self.detector = detector
        self.pad_multiple = pad_multiple
        self.lm = None
        if lm:
            from htr.recog.lm import CharNGramLM

            self.lm = CharNGramLM.load(lm)
        self.alpha, self.beta, self.beam = alpha, beta, beam

    def settings(self) -> dict:
        return {
            "line_params": asdict(self.detector.params if self.detector else self.params),
            "line_finder": self.detector.name if self.detector else "classical",
            "pad_multiple": self.pad_multiple,
            "batch_size": 1,
            "lm": {"alpha": self.alpha, "beta": self.beta, "beam": self.beam} if self.lm else None,
        }

    @torch.no_grad()
    def recognize(self, crop: np.ndarray) -> tuple[str, float, float]:
        """One line at batch 1, padded right to a multiple of pad_multiple px (the reporting
        protocol). Returns (text, model seconds, decode seconds)."""
        h, margin = self.cfg["height"], self.cfg.get("margin", 0)
        arr = prepare_image(Image.fromarray(crop), h, margin=margin)
        w = arr.shape[1]
        padded = -(-(w + pad_tail(self.cfg)) // self.pad_multiple) * self.pad_multiple
        x = torch.zeros(1, 1, h, padded)
        x[0, 0, :, :w] = torch.from_numpy(arr)
        sync(self.device)
        t = time.perf_counter()
        logits = self.model(x.to(self.device), torch.tensor([w]))
        sync(self.device)
        t_model = time.perf_counter() - t
        t = time.perf_counter()
        lengths = CRNN.output_lengths(torch.tensor([w]), self.model.width_stride)
        text = decode_batch(logits, lengths, self.charset)[0][0]
        if self.lm is not None:
            from htr.recog.lm import ctc_beam_search

            lp = log_probs_batch(logits, lengths)[0]
            text = ctc_beam_search(
                lp, self.charset.chars, self.lm, alpha=self.alpha, beta=self.beta,
                beam_width=self.beam,
            )[0]  # fmt: skip
        return text, t_model, time.perf_counter() - t

    def read_given_lines(self, path: Path | str, quads: list[list[list[float]]]) -> dict:
        """Oracle: recognize the given lines (slanted quads, in reading order) instead of finding
        them. Shows how much of the page error is the line finder's."""
        t0 = time.perf_counter()
        gray = load_page(path)
        return self._read_quads(gray, quads, {"load": time.perf_counter() - t0}, t0)

    def _read_quads(self, gray: np.ndarray, quads: list, secs: dict, t0: float) -> dict:
        secs["recognition"] = secs["decode"] = 0.0
        lines = []
        for q in quads:
            text, t_model, t_decode = self.recognize(cut_quad(gray, q))
            secs["recognition"] += t_model
            secs["decode"] += t_decode
            xs, ys = [pt[0] for pt in q], [pt[1] for pt in q]
            lines.append({"box": [min(xs), min(ys), max(xs), max(ys)], "text": text})
        secs["total"] = time.perf_counter() - t0
        text = "\n".join(ln["text"] for ln in lines if ln["text"].strip())
        return {"text": text, "lines": lines, "angle": 0.0, "seconds": secs}

    def read(self, path: Path | str, keep_debug: bool = False) -> dict:
        t0 = time.perf_counter()
        if self.detector:
            rgb = load_page(path, "RGB")
            gray = np.asarray(Image.fromarray(rgb).convert("L"))
            secs = {"load": time.perf_counter() - t0}
            t = time.perf_counter()
            quads = self.detector(rgb)
            secs["detector"] = time.perf_counter() - t
            out = self._read_quads(gray, quads, secs, t0)
            return {**out, "_gray": gray} if keep_debug else out
        gray = load_page(path)
        secs = {"load": time.perf_counter() - t0}
        found = find_lines(gray, self.params, keep_debug=keep_debug)
        secs.update(found.seconds)
        boxes = [ln.levelled for ln in found.lines]
        order = reading_order(boxes)  # the page is level now: no slope to remove
        secs["recognition"] = secs["decode"] = 0.0
        lines = []
        for i in order:
            ln = found.lines[i]
            text, t_model, t_decode = self.recognize(ln.crop)
            secs["recognition"] += t_model
            secs["decode"] += t_decode
            lines.append({"box": [round(v, 1) for v in ln.box], "text": text})
        secs["total"] = time.perf_counter() - t0
        out = {
            "text": "\n".join(ln["text"] for ln in lines if ln["text"].strip()),
            "lines": lines,
            "angle": found.angle,
            "seconds": secs,
        }
        if keep_debug:
            out["_found"] = found
            out["_order"] = order
            out["_gray"] = gray
        return out
