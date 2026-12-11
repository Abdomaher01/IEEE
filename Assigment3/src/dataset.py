"""Load the official MedMNIST NoduleMNIST3D splits."""
import hashlib
from urllib.request import urlretrieve
from medmnist import INFO
from medmnist import NoduleMNIST3D
from pathlib import Path


def load_splits(root=None, download=True):
    """Return official train, validation, test datasets without redistributing samples."""
    # Anchor the cache within this project even when launched from another directory.
    root = Path(root) if root is not None else Path(__file__).resolve().parents[3] / "data" / "Assigment3" / "raw"
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "nodulemnist3d.npz"
    if not archive.exists() and download:
        # Use stdlib urllib rather than MedMNIST's downloader, which imports torchvision.
        # This also works when torch and torchvision binaries are mismatched.
        temporary_archive = archive.with_suffix(".npz.part")
        try:
            urlretrieve(INFO["nodulemnist3d"]["url"], temporary_archive)
            expected_md5 = INFO["nodulemnist3d"]["MD5"]
            digest = hashlib.md5(temporary_archive.read_bytes()).hexdigest()
            if digest != expected_md5:
                raise ValueError(f"Dataset checksum mismatch: expected {expected_md5}, got {digest}")
            temporary_archive.replace(archive)
        finally:
            temporary_archive.unlink(missing_ok=True)
    datasets = {
        # The archive is ensured above; disabling the internal downloader avoids torchvision.
        split: NoduleMNIST3D(split=split, root=str(root), download=False, as_rgb=False)
        for split in ("train", "val", "test")
    }
    return datasets, INFO["nodulemnist3d"]
