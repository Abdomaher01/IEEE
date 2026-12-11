"""Measure and visualize the official splits without moving samples between splits."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from dataset import load_splits


def main():
    out = Path("../../data/Assigment3/results"); out.mkdir(parents=True, exist_ok=True)
    data, _ = load_splits()
    names = {0: "Benign", 1: "Malignant"}
    rows, seen = [], {}
    for split, ds in data.items():
        images = ds.imgs
        labels = np.asarray(ds.labels).reshape(-1).astype(int)
        counts = np.bincount(labels, minlength=2)
        flat = images.reshape(len(images), -1)
        # Compare raw byte strings so duplicate detection is exact (not hash-only).
        hashes = [row.tobytes() for row in flat]
        rows.append({"split": split, "samples": len(images), "benign": int(counts[0]),
                     "malignant": int(counts[1]), "benign_pct": 100*counts[0]/len(labels),
                     "malignant_pct": 100*counts[1]/len(labels), "shape": str(images.shape),
                     "dtype": str(images.dtype), "minimum": int(images.min()),
                     "maximum": int(images.max()), "finite": bool(np.isfinite(images).all()),
                     "within_split_duplicate_count": len(images)-len(set(hashes))})
        seen[split] = set(hashes)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "dataset_summary.csv", index=False)
    cross = {f"{a}_vs_{b}_exact_duplicates": len(seen[a] & seen[b])
             for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    with open(out / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump({"splits": rows, "cross_split_exact_duplicates": cross,
                   "interpretation": "Exact array duplicates only; patient overlap cannot be checked from this interface."}, f, indent=2)

    fig, ax = plt.subplots(figsize=(7, 4))
    summary.set_index("split")[["benign", "malignant"]].plot(kind="bar", ax=ax, rot=0)
    ax.set(title="NoduleMNIST3D class distribution", ylabel="Volumes", xlabel="Official split")
    fig.tight_layout(); fig.savefig(out / "class_distribution.png", dpi=160); plt.close(fig)

    train = data["train"]
    labels = np.asarray(train.labels).reshape(-1).astype(int)
    fig, axes = plt.subplots(2, 3, figsize=(9, 6))
    for row, label in enumerate((0, 1)):
        volume = train.imgs[np.flatnonzero(labels == label)[0]]
        for ax, image, plane in zip(axes[row], (volume[14], volume[:,14,:], volume[:,:,14]),
                                    ("Axial", "Coronal", "Sagittal")):
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"{names[label]} - {plane}"); ax.axis("off")
    fig.tight_layout(); fig.savefig(out / "representative_slices.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for split, ds in data.items():
        values = ds.imgs.reshape(-1)
        # Histogram uses all voxel values but limits no data; discrete 8-bit bins.
        ax.hist(values, bins=np.arange(257)-0.5, density=True, histtype="step", label=split)
    ax.set(xlabel="Stored voxel intensity", ylabel="Fraction", title="Intensity distributions by split")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "intensity_distribution.png", dpi=160); plt.close(fig)
    print(summary.to_string(index=False)); print("cross-split exact duplicates:", cross)


if __name__ == "__main__": main()
