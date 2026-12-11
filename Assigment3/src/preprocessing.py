"""Preprocessing shared by training and inference."""
import numpy as np
import torch

PREPROCESSING_CONFIG = {
    "input_shape_dhw": [28, 28, 28],
    "channels": 1,
    "normalization": "uint8 intensity / 255.0",
    "tensor_layout": "N,C,D,H,W",
}


def prepare_volumes(images: np.ndarray) -> torch.Tensor:
    """Convert MedMNIST NDHWC (N,D,H,W,1) uint8 volumes to NCDHW float32 in [0,1]."""
    images = np.asarray(images)
    # The MedMNIST 3D archive commonly omits the singleton channel: (N,D,H,W).
    # Inference may also supply one unbatched (D,H,W) or (D,H,W,C) volume.
    if images.ndim == 3:
        images = images[None, ..., None]
    elif images.ndim == 4 and images.shape == (28, 28, 28, 1):
        images = images[None, ...]
    elif images.ndim == 4 and images.shape[1:] == (28, 28, 28):
        images = images[..., None]
    if images.ndim != 5:
        raise ValueError(f"Expected (N,D,H,W) or (N,D,H,W,C), received {images.shape}")
    if images.shape[-1] != 1 or images.shape[1:4] != (28, 28, 28):
        raise ValueError(f"Expected 28x28x28 grayscale volumes, received {images.shape}")
    if not np.isfinite(images).all():
        raise ValueError("Input contains NaN or infinite values")
    # MedMNIST stores unsigned 8-bit intensities. Dividing by 255 maps them to [0,1].
    tensor = torch.as_tensor(images, dtype=torch.float32).permute(0, 4, 1, 2, 3)
    return tensor / 255.0


def prepare_labels(labels: np.ndarray) -> torch.Tensor:
    """Convert MedMNIST (N,1) labels to float32 (N,) for BCEWithLogitsLoss."""
    labels = np.asarray(labels).reshape(-1)
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must contain only binary values 0 and 1")
    return torch.as_tensor(labels, dtype=torch.float32)
