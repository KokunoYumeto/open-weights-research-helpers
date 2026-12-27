r"""DPI-independent 2-channel + geometry micro-CNN architecture for historical math glyphs.

Generalizes Claude Opus 5.6's Gauss table-audit 3-fold digit CNN (`digits_net.py`, ~510K params)
to work across arbitrary scan DPIs (150-600 DPI) and context-sensitive math confusables
(`v` vs `\nu`, `w` vs `\omega`, `0` vs `o`, `1` vs `I` vs `l`, `\Gamma` vs `I'`, `\delta` vs `\partial`,
`é` vs `è`, `u` vs `n`, and multi-publisher numerical tables).

Inputs:
  x   : float32 tensor [B, 2, 40, 40] in [0, 1]
        ch 0 = isolated connected-component glyph bitmap at page-normalized scale
        ch 1 = unmasked local inverted-grayscale context window (2.5 * med_h square)
               showing baseline, neighboring glyphs, accents, primes, and subscripts
  geo : float32 tensor [B, 6] (DPI-independent, normalized by page median letter height med_h):
        [w/med_h, h/med_h, w/max(h,1), (top-line_y0)/line_h, (bot-line_y0)/line_h, ink_mean]

License: CC0 1.0 Universal (Public Domain Dedication).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ContextGlyphNet(nn.Module):
    """5-conv + BatchNorm + 6-float page-normalized geometry micro-CNN (~510K params, ~2.05 MB)."""

    def __init__(self, n_classes: int, in_channels: int = 2, n_geo: int = 6, dropout: float = 0.25):
        super().__init__()
        self.n_classes = n_classes
        self.in_channels = in_channels
        self.n_geo = n_geo
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 20x20
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 10x10
            nn.Conv2d(64, 96, 3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 5x5 -> 96*25 = 2400
        )
        self.head = nn.Sequential(
            nn.Linear(96 * 25 + n_geo, 160),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(160, n_classes),
        )

    def forward(self, x: torch.Tensor, geo: torch.Tensor) -> torch.Tensor:
        feat = self.conv(x).flatten(1)
        return self.head(torch.cat([feat, geo], dim=1))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
