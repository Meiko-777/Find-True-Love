from __future__ import annotations

import torch
from torch import nn


class FaceRegressor(nn.Module):
    def __init__(self, backbone_name: str = "tf_efficientnet_b0.ns_jft_in1k", pretrained: bool = True):
        super().__init__()
        import timm

        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        in_features = int(self.backbone.num_features)
        self.head = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(0.2),
            nn.Linear(in_features, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features).squeeze(1)
