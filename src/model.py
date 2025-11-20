"""Model definition for uterine horn detection and endometrium measurements."""
from __future__ import annotations

from typing import Dict

import torch
from torch import nn
from torchvision import models


PREDICTION_VECTOR_SIZE = 10  # 4 (left bbox) + 4 (right bbox) + 1 (endometrium) + 1 (luminal diameter)


class UterineMeasurementModel(nn.Module):
    """Regressor predicting uterine horn bounding boxes and endometrium metrics."""

    def __init__(self, backbone: str = "resnet18", pretrained: bool = False):
        super().__init__()
        self.backbone = self._build_backbone(backbone, pretrained)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.head = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(256, PREDICTION_VECTOR_SIZE),
        )

    @staticmethod
    def _build_backbone(name: str, pretrained: bool) -> nn.Module:
        if name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            return models.resnet18(weights=weights)
        if name == "resnet34":
            weights = models.ResNet34_Weights.DEFAULT if pretrained else None
            return models.resnet34(weights=weights)
        raise ValueError(f"Unsupported backbone: {name}")

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.backbone(images)
        predictions = self.head(features)
        return {
            "uterine_horn_left_bbox": predictions[:, 0:4],
            "uterine_horn_right_bbox": predictions[:, 4:8],
            "endometrium_thickness_mm": predictions[:, 8:9],
            "luminal_diameter_mm": predictions[:, 9:10],
        }
