"""Train an optional basic 1D CNN with participant-independent validation.

Example: python -m src.train_cnn --data ../../data/Assigment2/GRABMyo --epochs 10
The fixed Session 3 assignment test set is unavailable locally, so the script
uses a participant-grouped validation subset of Session 1 and labels it clearly.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from .cnn_model import EMGConv1D
from .data_loader import GESTURES, discover_trials, read_forearm
from .signal_processing import preprocess_trial


def make_windows(root: Path, window_size: int = 512, step_size: int = 2048):
    """Make 0.25 s windows one second apart and retain participant IDs.

    The one-second step limits memory use while keeping trial windows separate.
    Window length and step are explicit so students can change the latency and
    overlap trade-off without changing the grouped participant split.
    """
    table, _ = discover_trials(root)
    # Keep the optional CNN within the same Session 1-only analysis as the
    # notebook; do not include other sessions if they are later added locally.
    table = table[(table.has_data) & (table.partition == "train") & (table.session == 1)]
    windows, labels, participants = [], [], []
    for row in table.itertuples():
        x = preprocess_trial(read_forearm(row.record_path)).astype(np.float32)
        for start in range(0, len(x) - window_size + 1, step_size):
            # CNN convention is (channels, time); labels remain trial labels.
            windows.append(x[start:start + window_size].T)
            labels.append(int(row.gesture) - 11)
            participants.append(int(row.participant))
    return np.stack(windows), np.asarray(labels), np.asarray(participants)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("../../data/Assigment2/GRABMyo"))
    parser.add_argument("--output", type=Path, default=Path("../../data/Assigment2/models/emg_cnn.pt"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    torch.manual_seed(42)
    np.random.seed(42)
    x, y, groups = make_windows(args.data)
    # Hold out the highest participant IDs for validation. Entire participants
    # stay together, so overlapping windows cannot leak across the split.
    validation_people = sorted(np.unique(groups))[-max(1, round(len(np.unique(groups)) * 0.2)):]
    is_val = np.isin(groups, validation_people)
    if len(np.unique(y[~is_val])) != len(GESTURES) or len(np.unique(y[is_val])) != len(GESTURES):
        raise ValueError("Both participant partitions must contain all seven gestures")
    # Per-channel standardization parameters are estimated from training data
    # only. Axis 0 combines windows and axis 2 combines samples in time.
    mean = x[~is_val].mean(axis=(0, 2), keepdims=True)
    scale = x[~is_val].std(axis=(0, 2), keepdims=True)
    scale[scale < 1e-8] = 1.0
    x = (x - mean) / scale
    train_ds = TensorDataset(torch.from_numpy(x[~is_val]), torch.from_numpy(y[~is_val]).long())
    val_x = torch.from_numpy(x[is_val])
    val_y = y[is_val]
    val_y_tensor = torch.from_numpy(val_y).long()
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EMGConv1D(channels=16, classes=7).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()
    history = []
    for epoch in range(args.epochs):
        model.train()
        total_loss, correct, count = 0.0, 0, 0
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = loss_fn(logits, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_y)
            correct += int((logits.argmax(1) == batch_y).sum().item())
            count += len(batch_y)
        model.eval()
        with torch.no_grad():
            val_logits_tensor = model(val_x.to(device))
            val_loss = float(loss_fn(val_logits_tensor, val_y_tensor.to(device)).item())
            val_logits = val_logits_tensor.cpu().numpy()
        pred = val_logits.argmax(axis=1)
        history.append({"epoch": epoch + 1, "train_loss": total_loss / count,
                        "validation_loss": val_loss,
                        "train_accuracy": correct / count,
                        "validation_accuracy": float(accuracy_score(val_y, pred)),
                        "validation_macro_f1": float(f1_score(val_y, pred, average="macro"))})
        print(history[-1])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.cpu().state_dict(), "channel_mean": mean.reshape(-1),
                "channel_scale": scale.reshape(-1), "gesture_ids": list(GESTURES),
                "window_samples": 512, "step_samples": 2048,
                "validation_participants": validation_people, "history": history,
                "note": "Session 1 grouped validation only; this is not the assignment's Session 3 test."}, args.output)
    import pandas as pd
    import matplotlib.pyplot as plt

    results_dir = Path("../../data/Assigment2/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    history_frame = pd.DataFrame(history)
    history_frame.to_csv(results_dir / "emg_cnn_training_history.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(history_frame.epoch, history_frame.train_loss, marker="o", label="Training")
    axes[0].plot(history_frame.epoch, history_frame.validation_loss, marker="o", label="Validation")
    axes[0].set(xlabel="Epoch", ylabel="Cross-entropy loss", title="CNN loss")
    axes[0].legend(frameon=False)
    axes[1].plot(history_frame.epoch, history_frame.train_accuracy, marker="o", label="Training")
    axes[1].plot(history_frame.epoch, history_frame.validation_accuracy, marker="o", label="Validation")
    axes[1].set(xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1.05), title="CNN accuracy")
    axes[1].legend(frameon=False)
    fig.suptitle("Participant-grouped Session 1 validation (not Session 3 test)")
    fig.tight_layout()
    fig.savefig(results_dir / "emg_cnn_training_curves.png", dpi=160)
    plt.close(fig)
    print(f"Saved CNN to {args.output}; history and curves to {results_dir}")


if __name__ == "__main__":
    main()
