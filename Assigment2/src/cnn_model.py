"""Small educational 1D CNN for (batch, channels, time) EMG windows.

PyTorch is optional and deliberately not included in the core requirements.
"""
try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover - depends on optional installation
    raise ImportError("Install the optional deep-learning dependency: pip install torch") from exc


class EMGConv1D(nn.Module):
    """Baseline CNN: temporal convolutions followed by global average pooling."""
    def __init__(self, channels: int = 16, classes: int = 7):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(channels, 32, kernel_size=9, padding=4),
            nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 96, kernel_size=5, padding=2),
            nn.BatchNorm1d(96), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(96, classes)

    def forward(self, x):
        """Input (batch, 16, samples); output unnormalized class logits."""
        return self.classifier(self.features(x).squeeze(-1))
