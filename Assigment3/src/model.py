"""Small 3D CNN with one residual block for 28-cubed CT patches."""
import torch
from torch import nn


class ResidualBlock3D(nn.Module):
    """Two 3x3x3 convolutions plus identity/projection shortcut."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
        )
        # When channel counts change, a 1x1x1 convolution aligns shortcut shape.
        self.shortcut = (nn.Identity() if in_channels == out_channels else
                         nn.Sequential(nn.Conv3d(in_channels, out_channels, 1, bias=False),
                                       nn.BatchNorm3d(out_channels)))
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.activation(self.main(x) + self.shortcut(x))


class NoduleCNN3D(nn.Module):
    """Binary classifier returning one raw logit per volume (no sigmoid here)."""
    def __init__(self, dropout=0.35):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(8), nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2),  # 28^3 -> 14^3
        )
        self.residual = ResidualBlock3D(8, 16)
        self.pool = nn.MaxPool3d(kernel_size=2)  # 14^3 -> 7^3
        self.features = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(32), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d(1),  # Each channel summarized as one value.
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(32, 1))

    def forward(self, x):
        x = self.stem(x)       # (N,1,28,28,28) -> (N,8,14,14,14)
        x = self.residual(x)    # (N,8,14,14,14) -> (N,16,14,14,14)
        x = self.pool(x)        # -> (N,16,7,7,7)
        x = self.features(x)    # -> (N,32,1,1,1)
        return self.classifier(x).squeeze(1)  # (N,)


def trainable_parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
