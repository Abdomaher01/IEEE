"""Load the official MedMNIST NoduleMNIST3D splits."""
from medmnist import INFO
from medmnist import NoduleMNIST3D
from pathlib import Path


def load_splits(root=None, download=True):
    """Return official train, validation, test datasets without redistributing samples."""
    # Anchor the cache within this project even when launched from another directory.
    root = Path(root) if root is not None else Path(__file__).resolve().parents[3] / "data" / "Assigment3" / "raw"
    root.mkdir(parents=True, exist_ok=True)
    datasets = {
        split: NoduleMNIST3D(split=split, root=str(root), download=download, as_rgb=False)
        for split in ("train", "val", "test")
    }
    return datasets, INFO["nodulemnist3d"]
