"""Datasets and batching for line/word recognition."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset, Sampler

from htr.data.manifest import Sample, read_manifest
from htr.recog.charset import Charset

PAD_MULTIPLE = 32


def augment(im: Image.Image, rng: random.Random) -> Image.Image:
    """Random training-time distortions on a grayscale image (dark ink on white paper).

    Each applies independently with its own probability: slant (shear), small rotation,
    stroke thickening/thinning, and blur. Geometry expands the canvas so no ink is cut off.
    """
    paper = int(np.percentile(np.asarray(im), 90))  # fill new corners with this image's paper tone
    if rng.random() < 0.5:  # slant: horizontal shear, about +-17 degrees
        s = rng.uniform(-0.3, 0.3)
        extra = int(abs(s) * im.height)
        c = -s * im.height if s > 0 else 0.0
        im = im.transform(
            (im.width + extra, im.height),
            Image.AFFINE,
            (1, s, c, 0, 1, 0),
            resample=Image.BILINEAR,
            fillcolor=paper,
        )
    if rng.random() < 0.3:  # small rotation
        im = im.rotate(
            rng.uniform(-1.5, 1.5), resample=Image.BILINEAR, expand=True, fillcolor=paper
        )
    if rng.random() < 0.3:  # stroke width: MinFilter thickens dark ink, MaxFilter thins it
        im = im.filter(ImageFilter.MinFilter(3) if rng.random() < 0.5 else ImageFilter.MaxFilter(3))
    if rng.random() < 0.2:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    return im


def load_image(
    path: Path | str,
    height: int,
    rng: random.Random | None = None,
    max_width: int = 4096,
    margin: int = 0,
) -> np.ndarray:
    """Grayscale -> (augment if rng given) -> resize to fixed height -> invert (ink ~1, paper ~0)."""
    with Image.open(path) as im:
        return prepare_image(im, height, rng, max_width, margin)


def prepare_image(
    im: Image.Image,
    height: int,
    rng: random.Random | None = None,
    max_width: int = 4096,
    margin: int = 0,
) -> np.ndarray:
    """load_image for an image already in memory (a line cut from a page)."""
    im = im.convert("L")
    stretch = 1.0
    if rng is not None:
        # Shrink before augmenting: filters on full-res scans (Hindi ~290 px tall) cost
        # ~3.5x more CPU and starved the GPU. 2x target height keeps strokes detailed.
        aug_h = 2 * height
        if im.height > aug_h:
            im = im.resize((max(8, round(im.width * aug_h / im.height)), aug_h), Image.BOX)
        im = augment(im, rng)
        stretch = rng.uniform(0.8, 1.2)  # horizontal stretch
    w = max(8, min(max_width, round(im.width * height / im.height * stretch)))
    im = im.resize((w, height), Image.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    if rng is not None:
        if rng.random() < 0.5:  # contrast / brightness
            arr = (arr - 0.5) * rng.uniform(0.7, 1.2) + 0.5 + rng.uniform(-0.1, 0.1)
        if rng.random() < 0.3:  # sensor noise
            noise = np.random.default_rng(rng.getrandbits(32)).normal(0, 0.03, arr.shape)
            arr = arr + noise.astype(np.float32)
        arr = np.clip(arr, 0.0, 1.0)
    arr = 1.0 - arr
    if margin:  # blank columns at both ends, so the first/last character get their own frames
        arr = np.pad(arr, ((0, 0), (margin, margin)))
    return arr


class LineDataset(Dataset):
    def __init__(
        self,
        manifest: Path | str,
        charset: Charset,
        height: int = 64,
        train: bool = False,
        limit: int | None = None,
        augment: bool | None = None,
        margin: int = 0,
        fraction: float | None = None,
        seed: int = 0,
    ):
        """fraction: keep a seeded random subset of the samples (learning curves)."""
        self.root = Path(manifest).parent
        self.samples: list[Sample] = read_manifest(manifest)[:limit]
        if fraction is not None:
            if not 0 < fraction <= 1:
                raise ValueError("fraction must be in (0, 1]")
            k = max(1, round(len(self.samples) * fraction))
            keep = sorted(random.Random(seed).sample(range(len(self.samples)), k))
            self.samples = [self.samples[i] for i in keep]
        self.margin = margin
        self.charset, self.height, self.train = charset, height, train
        self.augment = train if augment is None else augment  # augment train data by default
        self.widths = [self._scaled_width(s) for s in self.samples]
        self.text_by_id = {s.id: s.text for s in self.samples}

    def _scaled_width(self, s: Sample) -> int:
        with Image.open(s.image_path(self.root)) as im:  # header only, no decode
            return round(im.width * self.height / im.height) + 2 * self.margin

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        s = self.samples[i]
        rng = random.Random(random.getrandbits(64)) if self.augment else None
        img = load_image(s.image_path(self.root), self.height, rng, margin=self.margin)
        return (
            torch.from_numpy(img),
            torch.tensor(self.charset.encode(s.text), dtype=torch.long),
            s.id,
        )


def collate(batch, pad_multiple: int = 1, min_tail: int = 0):
    """Pad images to the widest in the batch (paper = 0 after inversion).

    Training rounds the width up to a multiple of PAD_MULTIPLE so cuDNN sees fewer distinct
    shapes. The BiLSTM reads that blank tail, so a model trained this way expects one: predict,
    lm_tune and bench pad the same way. A model trained with --pack reads only its true length
    and needs min_tail blank px after the widest line (model.PACK_TAIL), so that every line in
    the batch has at least that much. The returned widths are always the true ones.
    """
    imgs, labels, ids = zip(*batch, strict=True)
    h = imgs[0].shape[0]
    w = max(im.shape[1] for im in imgs) + min_tail
    w = -(-w // pad_multiple) * pad_multiple
    x = torch.zeros(len(imgs), 1, h, w)
    for k, im in enumerate(imgs):
        x[k, 0, :, : im.shape[1]] = im
    widths = torch.tensor([im.shape[1] for im in imgs], dtype=torch.long)
    targets = torch.cat(labels) if labels else torch.empty(0, dtype=torch.long)
    target_lengths = torch.tensor([len(lab) for lab in labels], dtype=torch.long)
    return x, widths, targets, target_lengths, list(ids)


class WidthBucketSampler(Sampler):
    """Batches of similar-width samples (less padding); batch order shuffled per epoch."""

    def __init__(
        self,
        widths: list[int],
        batch_size: int,
        shuffle: bool = True,
        seed: int = 0,
        epoch_size: int | None = None,
    ):
        """epoch_size: samples per epoch (default: one pass). Larger than the dataset = the data
        repeated, so a subset trains on the same schedule (steps per epoch) as the full set."""
        self.widths, self.batch_size, self.shuffle = widths, batch_size, shuffle
        self.epoch_size = epoch_size
        self.rng = random.Random(seed)

    def _batches(self) -> list[list[int]]:
        n = len(self.widths)
        reps = -(-self.epoch_size // n) if self.epoch_size else 1
        order = [i for _ in range(reps) for i in range(n)]
        if self.shuffle:  # jitter so buckets differ between epochs
            self.rng.shuffle(order)
            order.sort(key=lambda i: self.widths[i] * self.rng.uniform(0.9, 1.1))
        else:
            order.sort(key=lambda i: self.widths[i])
        batches = [order[k : k + self.batch_size] for k in range(0, len(order), self.batch_size)]
        if self.shuffle:
            self.rng.shuffle(batches)
        return batches[: len(self)]

    def __iter__(self):
        return iter(self._batches())

    def __len__(self) -> int:
        return -(-(self.epoch_size or len(self.widths)) // self.batch_size)
