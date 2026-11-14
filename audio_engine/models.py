"""PyTorch architectures: Custom 2-D CNN, ResNet transfer learning, Transformer-CNN hybrid."""
from __future__ import annotations

import logging
import math
import os

import torch
import torch.nn as nn

from . import config as C

logger = logging.getLogger(__name__)


class CustomCNN2D(nn.Module):
    """4 conv blocks over the Mel spectrogram (1 x N_MELS x frames)."""

    def __init__(self, n_classes: int = 2, dropout: float = 0.3):
        super().__init__()

        def block(i: int, o: int) -> nn.Sequential:
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                                 nn.ReLU(inplace=True), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64), block(64, 128))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


def make_resnet(arch: str = "resnet18", pretrained: bool = True, n_classes: int = 2) -> nn.Module:
    """ImageNet backbone adapted to 1-channel spectrograms (conv1 weights summed over RGB)."""
    from torchvision import models

    ctor = getattr(models, arch)
    try:
        model = ctor(weights="DEFAULT" if pretrained else None)
    except Exception as exc:  # no internet -> random init, clearly logged
        logger.warning("Could not download pretrained %s weights (%s). Using random init.", arch, exc)
        model = ctor(weights=None)
    old = model.conv1
    new = nn.Conv2d(1, old.out_channels, kernel_size=old.kernel_size, stride=old.stride,
                    padding=old.padding, bias=False)
    with torch.no_grad():
        new.weight.copy_(old.weight.sum(dim=1, keepdim=True))
    model.conv1 = new
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, n_classes))
    return model


def _sinusoidal(max_len: int, d_model: int) -> torch.Tensor:
    pe = torch.zeros(max_len, d_model)
    pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class TransformerCNN(nn.Module):
    """CNN stem (local texture of B1/B2) -> Transformer encoder over time (temporal structure)."""

    def __init__(self, n_mels: int = C.N_MELS, n_classes: int = 2, d_model: int = 128,
                 nhead: int = 4, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d((2, 2)),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d((2, 1)),
        )
        self.proj = nn.Linear(64 * (n_mels // 4), d_model)
        self.register_buffer("pe", _sinusoidal(512, d_model), persistent=False)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=256, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x):
        x = self.stem(x)                                   # (N, C, F, T)
        n, c, f, t = x.shape
        x = x.permute(0, 3, 1, 2).reshape(n, t, c * f)     # (N, T, C*F)
        x = self.proj(x) + self.pe[:t].unsqueeze(0)
        x = self.encoder(x)
        return self.head(self.norm(x.mean(dim=1)))


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    if name == "cnn_custom":
        return CustomCNN2D()
    if name == "resnet_transfer":
        return make_resnet(os.getenv("RESNET_ARCH", "resnet18"), pretrained)
    if name == "transformer_cnn":
        return TransformerCNN()
    raise ValueError(f"unknown model {name}")

