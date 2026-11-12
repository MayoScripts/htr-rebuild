"""Datasets and batching for line/word recognition."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler

from htr.data.manifest import Sample, read_manifest
from htr.recog.charset import Charset


def load_image(
    path: Path | str, height: int, stretch: float = 1.0, max_width: int = 4096
) -> np.ndarray:
    """Grayscale -> resize to fixed height (keep aspect) -> invert so ink ~1, paper ~0."""
    with Image.open(path) as im:
        im = im.convert("L")
        w = max(8, min(max_width, round(im.width * height / im.height * stretch)))
        im = im.resize((w, height), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    return 1.0 - arr


class LineDataset(Dataset):
    def __init__(
        self,
        manifest: Path | str,
        charset: Charset,
        height: int = 64,
        train: bool = False,
        limit: int | None = None,
    ):
        self.root = Path(manifest).parent
        self.samples: list[Sample] = read_manifest(manifest)[:limit]
        self.charset, self.height, self.train = charset, height, train
        self.widths = [self._scaled_width(s) for s in self.samples]
        self.text_by_id = {s.id: s.text for s in self.samples}

    def _scaled_width(self, s: Sample) -> int:
        with Image.open(s.image_path(self.root)) as im:  # header only, no decode
            return round(im.width * self.height / im.height)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        s = self.samples[i]
        stretch = random.uniform(0.8, 1.2) if self.train else 1.0
        img = load_image(s.image_path(self.root), self.height, stretch)
        return (
            torch.from_numpy(img),
            torch.tensor(self.charset.encode(s.text), dtype=torch.long),
            s.id,
        )


def collate(batch):
    """Pad images to the widest in the batch (paper = 0 after inversion)."""
    imgs, labels, ids = zip(*batch)
    h, w = imgs[0].shape[0], max(im.shape[1] for im in imgs)
    x = torch.zeros(len(imgs), 1, h, w)
    for k, im in enumerate(imgs):
        x[k, 0, :, : im.shape[1]] = im
    widths = torch.tensor([im.shape[1] for im in imgs], dtype=torch.long)
    targets = torch.cat(labels) if labels else torch.empty(0, dtype=torch.long)
    target_lengths = torch.tensor([len(lab) for lab in labels], dtype=torch.long)
    return x, widths, targets, target_lengths, list(ids)


class WidthBucketSampler(Sampler):
    """Batches of similar-width samples (less padding); batch order shuffled per epoch."""

    def __init__(self, widths: list[int], batch_size: int, shuffle: bool = True, seed: int = 0):
        self.widths, self.batch_size, self.shuffle = widths, batch_size, shuffle
        self.rng = random.Random(seed)

    def _batches(self) -> list[list[int]]:
        order = list(range(len(self.widths)))
        if self.shuffle:  # jitter so buckets differ between epochs
            self.rng.shuffle(order)
            order.sort(key=lambda i: self.widths[i] * self.rng.uniform(0.9, 1.1))
        else:
            order.sort(key=lambda i: self.widths[i])
        batches = [order[k : k + self.batch_size] for k in range(0, len(order), self.batch_size)]
        if self.shuffle:
            self.rng.shuffle(batches)
        return batches

    def __iter__(self):
        return iter(self._batches())

    def __len__(self) -> int:
        return (len(self.widths) + self.batch_size - 1) // self.batch_size
