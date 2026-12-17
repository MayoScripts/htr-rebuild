"""B0: CRNN-CTC. Same family as the 2023 legacy model (CNN -> BiLSTM -> CTC), rebuilt in PyTorch.

Input (B, 1, 64, W) -> CNN downsamples height to 1 and width by 4 -> 2-layer BiLSTM
-> per-timestep class logits (T = W/stride, B, C). Stride 4 is B0; stride 2 (--width-stride 2)
gives dense handwriting twice the CTC frames.
"""

from __future__ import annotations

import torch
from torch import nn

WIDTH_STRIDE = 4
PACK_TAIL = 32  # blank px a packing model needs after each line (see CRNN)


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
    def __init__(
        self,
        n_classes: int,
        height: int = 64,
        hidden: int = 256,
        dropout: float = 0.25,
        pool: str = "avg",
        ctc_shortcut: bool = False,
        width_stride: int = WIDTH_STRIDE,
        pack: bool = False,
    ):
        """pool: how the CNN's remaining height is collapsed ("avg" = B0, "max" = best practice).
        ctc_shortcut: extra 1D-conv CTC head on the CNN features, used only as a training
        signal (Retsinas et al. 2022); costs nothing at inference.
        width_stride: CNN width downsampling, 4 (B0) or 2 (keeps the second pool from halving width).
        pack: the BiLSTM reads each line only up to its true length (pass widths to forward), so
        a line's output does not depend on the padding after it or the batch it is in. With it,
        each line needs PACK_TAIL blank px after it (collate's min_tail): the CNN's last frames
        see that far right (measured: up to 5 frames differ without it, none with 32 px)."""
        super().__init__()
        if pool not in ("avg", "max"):
            raise ValueError("pool must be 'avg' or 'max'")
        if height % 32:
            raise ValueError("height must be a multiple of 32")
        if width_stride not in (2, 4):
            raise ValueError("width_stride must be 2 or 4")
        self.width_stride = width_stride
        self.pack = pack
        pool2 = (2, 2) if width_stride == 4 else (2, 1)  # stride 2: keep W/2 from here on
        self.cnn = nn.Sequential(
            *_block(1, 64, (2, 2)),  # H/2,  W/2
            *_block(64, 128, pool2),  # H/4,  W/4 (W/2 at stride 2)
            *_block(128, 256, None),
            *_block(256, 256, (2, 1)),  # H/8
            *_block(256, 512, None),
            *_block(512, 512, (2, 1)),  # H/16
            *_block(512, 512, (2, 1)),  # H/32
        )
        self.pool = pool
        self.collapse = (  # remaining height -> 1
            nn.AdaptiveAvgPool2d((1, None)) if pool == "avg" else nn.AdaptiveMaxPool2d((1, None))
        )
        self.shortcut = (
            nn.Conv1d(512, n_classes, kernel_size=3, padding=1) if ctc_shortcut else None
        )
        self.rnn = nn.LSTM(512, hidden, num_layers=2, bidirectional=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(2 * hidden, n_classes)

    def forward(
        self, x: torch.Tensor, widths: torch.Tensor | None = None, return_shortcut: bool = False
    ):
        """Returns (T, B, C) logits; with return_shortcut=True also the shortcut logits (or None).
        widths: true image widths, used when the model packs (see __init__); frames past a
        line's end then come out as the head's bias, and decoding ignores them anyway."""
        f = self.collapse(self.cnn(x)).squeeze(2)  # (B, 512, T)
        aux = None
        if return_shortcut and self.shortcut is not None:
            aux = self.shortcut(f).permute(2, 0, 1)  # (T, B, C)
        seq = f.permute(2, 0, 1)  # (T, B, 512)
        if self.pack and widths is not None:
            t = seq.shape[0]
            lengths = self.output_lengths(widths.cpu(), self.width_stride).clamp(max=t)
            packed = nn.utils.rnn.pack_padded_sequence(seq, lengths, enforce_sorted=False)
            g, _ = self.rnn(packed)
            g, _ = nn.utils.rnn.pad_packed_sequence(g, total_length=t)
        else:
            g, _ = self.rnn(seq)  # (T, B, 2H)
        out = self.head(self.dropout(g))
        return (out, aux) if return_shortcut else out

    @staticmethod
    def output_lengths(widths: torch.Tensor, stride: int = WIDTH_STRIDE) -> torch.Tensor:
        return torch.div(widths, stride, rounding_mode="floor").clamp(min=1)
