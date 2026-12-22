"""Find a page's lines with PP-OCRv6's text detector (Apache-2.0), run through ONNX Runtime.

The model marks the core of every text line; each core is boxed and grown back to the line's size
(DB post-processing). Weights come from PaddlePaddle's own ONNX release on Hugging Face at a pinned
revision, on first use. The classical finder (htr.page.lines) needs no download and stays the default.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from htr.eval.page import reading_order

MODELS = {  # name -> (repository, revision)
    "v6-small": (
        "PaddlePaddle/PP-OCRv6_small_det_onnx",
        "28fe5895c24fd108c19eb3e8479f4ab385fbfc62",
    ),
    "v6-medium": (
        "PaddlePaddle/PP-OCRv6_medium_det_onnx",
        "61323801669c338b7891481ec7bac61ce31b576a",
    ),
}
# channel order BGR, as the model was trained
MEAN = np.float32([0.406, 0.456, 0.485])
STD = np.float32([0.225, 0.224, 0.229])


@dataclass
class DetectParams:
    side: int = 960  # the photo's long side is shrunk to this many px
    pixel: float = 0.2  # a pixel is text above this probability
    box: float = 0.45  # a box is kept above this mean probability
    grow: float = 1.4  # how far a core is grown back, relative to its area / perimeter
    pad_along: float = 0.2  # extra crop at the line's ends, in line heights
    pad_across: float = 0.1  # extra crop above and below, in line heights


def corners(box: np.ndarray) -> np.ndarray:
    """A rectangle's corners, clockwise from top left."""
    by_x = box[np.argsort(box[:, 0], kind="stable")]
    left, right = (side[np.argsort(side[:, 1], kind="stable")] for side in (by_x[:2], by_x[2:]))
    return np.array([left[0], right[0], right[1], left[1]], dtype=float)


def model_input(rgb: np.ndarray, side: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    scale = min(1.0, side / max(h, w))
    size = [max(32, round(int(v * scale) / 32) * 32) for v in (w, h)]
    x = cv2.resize(rgb[:, :, ::-1], size).astype(np.float32) / 255
    return ((x - MEAN) / STD).transpose(2, 0, 1)[None]


def quads_from_map(prob: np.ndarray, size: tuple[int, int], p: DetectParams) -> list[np.ndarray]:
    """Line boxes in page pixels from the model's (H, W) probability map; size = page (w, h)."""
    ph, pw = prob.shape
    mask = (prob > p.pixel).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for contour in contours:
        centre, (a, b), angle = cv2.minAreaRect(contour)
        if min(a, b) < 3:
            continue
        core = corners(cv2.boxPoints((centre, (a, b), angle)))
        x0, y0 = np.clip(np.floor(core.min(0)).astype(int), 0, [pw - 1, ph - 1])
        x1, y1 = np.clip(np.ceil(core.max(0)).astype(int), 0, [pw - 1, ph - 1])
        inside = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
        cv2.fillPoly(inside, [(core - [x0, y0]).astype(np.int32)], 1)
        if cv2.mean(prob[y0 : y1 + 1, x0 : x1 + 1], inside)[0] < p.box:
            continue
        d = a * b * p.grow / (2 * (a + b))
        quad = corners(cv2.boxPoints((centre, (a + 2 * d, b + 2 * d), angle)))
        out.append(np.clip(quad / [pw, ph], 0, 1) * size)
    return out


def order_quads(quads: list[np.ndarray]) -> list[int]:
    """Reading order (htr.eval.page.reading_order), with the page's slope from the longer boxes."""
    if not quads:
        return []
    along = [q[1] - q[0] for q in quads]
    heights = [float(np.hypot(*(q[3] - q[0]))) for q in quads]
    slopes = [
        u[1] / u[0]
        for u, h in zip(along, heights, strict=True)
        if np.hypot(*u) > 3 * h and u[0] > 1
    ]
    return reading_order(
        [[*q.min(0), *q.max(0)] for q in quads],
        float(np.median(slopes)) if slopes else 0.0,
        [tuple(q.mean(0)) for q in quads],
        heights,
    )


def pad_quad(q: np.ndarray, along: float, across: float) -> np.ndarray:
    u, v = q[1] - q[0], q[3] - q[0]
    height = float(np.hypot(*v))
    u = u / max(float(np.hypot(*u)), 1e-6) * height * along
    v = v * across
    return np.array([q[0] - u - v, q[1] + u - v, q[2] + u + v, q[3] - u + v])


class TextDetector:
    def __init__(
        self, name: str = "v6-medium", params: DetectParams | None = None, threads: int = 0
    ):
        """name: a key of MODELS, or the path of an ONNX file. threads: 0 = ONNX Runtime's choice."""
        import onnxruntime as ort

        self.name, self.params = name, params or DetectParams()
        path = name
        if name in MODELS:
            from huggingface_hub import hf_hub_download

            repo, revision = MODELS[name]
            path = hf_hub_download(repo, "inference.onnx", revision=revision)
        elif not Path(name).is_file():
            raise ValueError(f"unknown detector {name!r}: use {', '.join(MODELS)} or an ONNX file")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        # idle threads that keep spinning halve the speed of any other model in the process
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def __call__(self, rgb: np.ndarray) -> list[np.ndarray]:
        """The lines of an RGB page in reading order, as quads to crop (padded, page pixels)."""
        x = model_input(rgb, self.params.side)
        prob = self.session.run(None, {self.session.get_inputs()[0].name: x})[0][0, 0]
        h, w = rgb.shape[:2]
        quads = quads_from_map(prob, (w, h), self.params)
        p = self.params
        return [pad_quad(quads[i], p.pad_along, p.pad_across) for i in order_quads(quads)]
