"""B0: CRNN-CTC. Same family as the 2023 legacy model (CNN -> BiLSTM -> CTC), rebuilt in PyTorch.

Input (B, 1, 64, W) -> CNN downsamples height to 1 and width by 4 -> 2-layer BiLSTM
-> per-timestep class logits (T = W/4, B, C).
"""

from __future__ import annotations

import torch
from torch import nn

WIDTH_STRIDE = 4


def _block(cin: int, cout: int, pool: tuple[int, int] | None) -> list[nn.Module]:
    layers: list[nn.Module] = [
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.LeakyReLU(0.01, inplace=True),
    ]
    if pool:
        layers.append(nn.MaxPool2d(pool, pool))
    return layers


class CRNN(nn.Module):
    def __init__(self, n_classes: int, height: int = 64, hidden: int = 256, dropout: float = 0.25):
        super().__init__()
        if height % 32:
            raise ValueError("height must be a multiple of 32")
        self.cnn = nn.Sequential(
            *_block(1, 64, (2, 2)),  # H/2,  W/2
            *_block(64, 128, (2, 2)),  # H/4,  W/4
            *_block(128, 256, None),
            *_block(256, 256, (2, 1)),  # H/8
            *_block(256, 512, None),
            *_block(512, 512, (2, 1)),  # H/16
            *_block(512, 512, (2, 1)),  # H/32
        )
        self.collapse = nn.AdaptiveAvgPool2d((1, None))  # remaining height -> 1
        self.rnn = nn.LSTM(512, hidden, num_layers=2, bidirectional=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(2 * hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.collapse(self.cnn(x)).squeeze(2)  # (B, 512, T)
        f = f.permute(2, 0, 1)  # (T, B, 512)
        f, _ = self.rnn(f)
        return self.head(self.dropout(f))  # (T, B, C) logits

    @staticmethod
    def output_lengths(widths: torch.Tensor) -> torch.Tensor:
        return torch.div(widths, WIDTH_STRIDE, rounding_mode="floor").clamp(min=1)
