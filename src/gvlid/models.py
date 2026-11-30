"""Model builders. Pretrained checkpoints are named exactly in the configs (timm ids on the Hugging Face hub)."""
from __future__ import annotations

import timm
import torch
from torch import nn

from .classes import NUM_CLASSES


class SimpleCNN(nn.Module):
    """Small CNN trained from scratch: 4 blocks of [conv-BN-ReLU] x2 + max-pool, global average pool, linear.

    The first convolution has stride 2, so the network works at 112 px from the start and stays cheaper than
    ResNet-18 (about 0.65 GMACs, 1.2 M parameters at 224 px).
    """

    def __init__(self, num_classes: int = NUM_CLASSES, widths=(32, 64, 128, 256), dropout: float = 0.3):
        super().__init__()
        layers, c_in = [], 3
        for k, w in enumerate(widths):
            stride = 2 if k == 0 else 1
            layers += [nn.Conv2d(c_in, w, 3, stride=stride, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                       nn.Conv2d(w, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
            c_in = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(c_in, num_classes))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def build_model(model_cfg: dict, pretrained: bool | None = None) -> nn.Module:
    """model_cfg: {name, timm_id, pretrained}. `pretrained` overrides the config (False for offline smoke tests)."""
    use_pretrained = model_cfg.get("pretrained", False) if pretrained is None else pretrained
    if model_cfg["name"] == "simple_cnn":
        return SimpleCNN(NUM_CLASSES, **model_cfg.get("kwargs", {}))
    return timm.create_model(model_cfg["timm_id"], pretrained=use_pretrained, num_classes=NUM_CLASSES)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """No weight decay on biases and normalisation parameters (1-D tensors)."""
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (no_decay if p.ndim <= 1 else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
