"""
Group-normalized lightweight radar-crop CNN for the Sensors rebuild.

Same footprint as TinyRadarCNN, but GroupNorm replaces BatchNorm: batch
statistics of non-IID, detection-filtered local buffers differ across clients,
and averaging BatchNorm running statistics in FedAvg is a known confounder.
GroupNorm removes that confounder so accuracy differences are attributable to
the local objective (the quantity under study), not to normalization drift.

The `width` multiplier scales every channel count by a common factor and the
`dropout` argument exposes the head's regularization strength. Both exist for
the capacity/regularization study: importance weighting is known to lose its
effect as a network gains the capacity to fit its training sample, and to
regain it under stronger regularization, so capacity and regularization have
to be swept rather than fixed. Defaults reproduce the original network
exactly (16/32/64 channels, dropout 0.2, 25,699 trainable parameters).
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _chan(base: int, width: float) -> int:
    """Scaled channel count, rounded to a multiple of 8 so that the GroupNorm
    group count below always divides it."""
    return max(8, int(round(base * width / 8.0)) * 8)


def _groups(ch: int) -> int:
    """Baseline convention: one group per 4 channels, capped at 8 groups.
    Reproduces 4/8/8 groups for the 16/32/64-channel default network."""
    return min(8, max(1, ch // 4))


class RadarCNNGN(nn.Module):
    def __init__(self, in_ch: int = 1, num_classes: int = 3,
                 width: float = 1.0, dropout: float = 0.2):
        super().__init__()
        c1, c2, c3 = _chan(16, width), _chan(32, width), _chan(64, width)
        ch = _chan(32, width)
        self.width = width
        self.channels = (c1, c2, c3, ch)
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, c1, 3, padding=1), nn.GroupNorm(_groups(c1), c1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, 3, padding=1), nn.GroupNorm(_groups(c2), c2), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(c2, c3, 3, padding=1), nn.GroupNorm(_groups(c3), c3), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c3, ch), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(ch, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    for w in (0.5, 1.0, 2.0, 4.0):
        m = RadarCNNGN(width=w)
        print(f"width {w:>4}: channels {m.channels}  "
              f"P = {count_parameters(m)} trainable params")
    m = RadarCNNGN()
    print("forward:", tuple(m(torch.randn(4, 1, 32, 32)).shape))
