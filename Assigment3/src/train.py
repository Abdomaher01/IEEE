"""Train baseline and class-weighted 3D CNN experiments; select by validation ROC-AUC."""
import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from dataset import load_splits
from model import NoduleCNN3D, trainable_parameter_count
from preprocessing import prepare_labels, prepare_volumes


def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


class TrainingVolumes(Dataset):
    """In-memory dataset; conservative flips/noise are applied only on training reads."""
    def __init__(self, images, labels, augment=False):
        self.images, self.labels, self.augment = images, labels, augment

    def __len__(self): return len(self.labels)

    def __getitem__(self, index):
        volume, label = self.images[index].clone(), self.labels[index]
        if self.augment:
            # Flip in-plane axes independently; do not flip through the slice/depth axis.
            if torch.rand(()) < 0.5: volume = volume.flip(-1)
            if torch.rand(()) < 0.5: volume = volume.flip(-2)
            # Mild intensity jitter/noise preserves the normalized intensity range.
            volume = (volume * torch.empty(()).uniform_(0.95, 1.05)
                      + torch.empty(()).uniform_(-0.02, 0.02)
                      + torch.randn_like(volume) * 0.01).clamp_(0, 1)
        return volume, label


def make_loader(images, labels, batch_size, shuffle, augment=False, workers=2):
    # Tensors stay cached in RAM; workers prepare a couple of batches ahead of the GPU/CPU loop.
    options = {"batch_size": batch_size, "shuffle": shuffle, "num_workers": workers}
    if workers > 0:
        options.update(prefetch_factor=2, persistent_workers=True)
    return DataLoader(TrainingVolumes(images, labels, augment), **options)


@torch.no_grad()
def epoch_pass(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    scores, targets = [], []
    for volumes, labels in loader:
        volumes, labels = volumes.to(device), labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
            # Enable autograd only for training; the decorator is overridden below by enable_grad.
            with torch.enable_grad():
                logits = model(volumes)
                loss = loss_fn(logits, labels)
                loss.backward()
                optimizer.step()
        else:
            logits = model(volumes)
            loss = loss_fn(logits, labels)
        probabilities = torch.sigmoid(logits)
        total_loss += loss.item() * len(labels)
        correct += ((probabilities >= 0.5) == labels.bool()).sum().item()
        count += len(labels)
        scores.extend(probabilities.detach().cpu().tolist())
        targets.extend(labels.detach().cpu().tolist())
    return {"loss": total_loss / count, "accuracy": correct / count,
            "scores": scores, "targets": targets}


def fit_one(name, train_loader, val_loader, device, output_dir,
            epochs, patience, learning_rate, positive_weight=None):
    model = NoduleCNN3D().to(device)
    pos_weight = (torch.tensor([positive_weight], device=device) if positive_weight else None)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    history, best_auc, best_state, stale = [], -float("inf"), None, 0

    from sklearn.metrics import roc_auc_score
    for epoch in range(1, epochs + 1):
        tr = epoch_pass(model, train_loader, loss_fn, device, optimizer)
        va = epoch_pass(model, val_loader, loss_fn, device)
        auc = roc_auc_score(va["targets"], va["scores"])
        scheduler.step(auc)
        row = {"epoch": epoch, "train_loss": tr["loss"], "train_accuracy": tr["accuracy"],
               "val_loss": va["loss"], "val_accuracy": va["accuracy"], "val_roc_auc": auc,
               "learning_rate": optimizer.param_groups[0]["lr"]}
        history.append(row)
        print(f"{name} epoch {epoch:02d}: loss {tr['loss']:.4f}/{va['loss']:.4f}; val AUC {auc:.3f}", flush=True)
        if auc > best_auc:
            best_auc, best_state, stale = auc, copy.deepcopy(model.state_dict()), 0
            torch.save({"model_state": best_state, "experiment": name}, output_dir / f"{name}_best.pt")
        else:
            stale += 1
        if stale >= patience:
            print(f"Early stopping after {epoch} epochs")
            break
    model.load_state_dict(best_state)
    with open(output_dir / f"{name}_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    return model, history, best_auc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4,
                        help="CPU threads; limiting this avoids oversubscription on high-core Windows hosts")
    parser.add_argument("--workers", type=int, default=2,
                        help="loader workers; each prefetches two batches (use 0 if multiprocessing is unavailable)")
    args = parser.parse_args()
    torch.set_num_threads(max(1, args.threads))
    seed_everything(args.seed)
    out = Path("../../data/Assigment3/models"); out.mkdir(parents=True, exist_ok=True)
    raw, _ = load_splits()
    x_train, y_train = prepare_volumes(raw["train"].imgs), prepare_labels(raw["train"].labels)
    x_val, y_val = prepare_volumes(raw["val"].imgs), prepare_labels(raw["val"].labels)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; trainable parameters: {trainable_parameter_count(NoduleCNN3D()):,}")
    train_loader = make_loader(x_train, y_train, args.batch_size, True, augment=True, workers=args.workers)
    val_loader = make_loader(x_val, y_val, args.batch_size, False, augment=False, workers=args.workers)
    # BCEWithLogitsLoss(pos_weight=N_negative/N_positive) increases the penalty on missed positives.
    counts = torch.bincount(y_train.long(), minlength=2)
    weight = counts[0].item() / max(counts[1].item(), 1)
    results = {}
    for name, pos_weight in (("baseline", None), ("class_weighted", weight)):
        # Reset model initialization and sample-order RNGs. Persistent workers keep their
        # own augmentation RNG streams, so each experiment still sees fresh perturbations.
        seed_everything(args.seed)
        model, history, auc = fit_one(name, train_loader, val_loader, device, out,
                                      args.epochs, args.patience, args.learning_rate, pos_weight)
        results[name] = {"best_val_roc_auc": auc, "epochs_run": len(history),
                         "pos_weight": pos_weight}
    selected = max(results, key=lambda key: results[key]["best_val_roc_auc"])
    torch.save({"model_state": torch.load(out / f"{selected}_best.pt", map_location="cpu",
                                           weights_only=False)["model_state"],
                "experiment": selected}, out / "best_model.pt")
    with open(out / "experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump({"selected": selected, "experiments": results, "device": str(device),
                   "train_class_counts": counts.tolist()}, f, indent=2)
    print(f"Selected {selected} by validation ROC-AUC. No test data was used for selection.")


if __name__ == "__main__": main()
