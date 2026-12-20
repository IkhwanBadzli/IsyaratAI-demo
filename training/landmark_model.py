"""LandmarkMLP: small MLP over body-relative landmark features, trained from random weights."""

from __future__ import annotations

from torch import nn


class LandmarkMLP(nn.Module):
    def __init__(self, n_in: int, n_classes: int, hidden=(256, 128), dropout: float = 0.3):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
