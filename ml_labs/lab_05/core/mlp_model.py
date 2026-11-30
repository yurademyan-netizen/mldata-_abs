"""Архітектура MLP для ЛР4 (та сама використовується в ЛР5)."""
import torch
from torch import nn


class ActivityMLP(nn.Module):
    """12 ознак → Dense 32 + ReLU → Dense 16 + ReLU → Dense K (logits)."""

    def __init__(self, n_features=12, n_classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
