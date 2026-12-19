"""Model construction."""
import torch.nn as nn
from torchvision import models


def build_model(num_classes: int, backbone: str = "mobilenet_v3_small", freeze_backbone: bool = True):
    if backbone != "mobilenet_v3_small":
        raise ValueError(f"Unsupported backbone: {backbone}")  # TODO: add efficientnet_b0
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    if freeze_backbone:
        for p in model.features.parameters():
            p.requires_grad = False
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model
