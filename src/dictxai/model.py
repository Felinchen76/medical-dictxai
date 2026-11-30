"""CNN classifier for BloodMNIST."""

from pathlib import Path

import torch
from torch import nn


def conv_block(in_channels: int, out_channels: int, pool: bool = True) -> nn.Sequential:
    layers = [
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
    ]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class BloodMNISTClassifier(nn.Module):
    """Small CNN: four conv blocks, global average pooling, one linear layer.

    Expects images in [0, 1] with shape (N, 3, H, W) and returns raw logits.
    For 64 x 64 input the last feature map (`features[-1]`, the Grad-CAM target) is 8 x 8.
    """

    def __init__(
        self,
        mean=(0.0, 0.0, 0.0),
        std=(1.0, 1.0, 1.0),
        num_classes: int = 8,
        channels=(32, 64, 128, 128),
        dropout: float = 0.3,
    ):
        super().__init__()
        self.config = {"num_classes": num_classes, "channels": list(channels), "dropout": dropout}
        # Buffers are saved in the checkpoint but not trained.
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

        c1, c2, c3, c4 = channels
        self.features = nn.Sequential(
            conv_block(3, c1),  # 32 x 32
            conv_block(c1, c2),  # 16 x 16
            conv_block(c2, c3),  # 8 x 8
            conv_block(c3, c4, pool=False),  # 8 x 8
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(c4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.std
        x = self.features(x)
        x = torch.flatten(self.pool(x), 1)
        return self.classifier(self.dropout(x))


def load_model(checkpoint_path: str | Path, device: str | torch.device = "cpu"):
    """Rebuild the model from a checkpoint and return it in eval mode."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = BloodMNISTClassifier(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["state_dict"])  # also restores mean and std
    return model.to(device).eval()
