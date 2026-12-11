"""Validation threshold selection followed by one independent test evaluation."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             average_precision_score, roc_curve, precision_recall_curve)

from dataset import load_splits
from model import NoduleCNN3D
from preprocessing import prepare_labels, prepare_volumes, PREPROCESSING_CONFIG


@torch.no_grad()
def scores_for(model, images, device):
    model.eval()
    return torch.sigmoid(model(images.to(device))).cpu().numpy()


def metrics(y, scores, threshold):
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": float(threshold), "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "sensitivity_recall": recall_score(y, pred, zero_division=0),
            "specificity": tn / (tn + fp) if tn + fp else float("nan"),
            "f1": f1_score(y, pred, zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(y, pred),
            "roc_auc": roc_auc_score(y, scores), "pr_auc_average_precision": average_precision_score(y, scores),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def main():
    result_dir = Path("../../data/Assigment3/results"); result_dir.mkdir(parents=True, exist_ok=True)
    raw, _ = load_splits()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load("../../data/Assigment3/models/best_model.pt", map_location=device, weights_only=False)
    model = NoduleCNN3D().to(device); model.load_state_dict(checkpoint["model_state"])
    y_val = prepare_labels(raw["val"].labels).numpy().astype(int)
    val_scores = scores_for(model, prepare_volumes(raw["val"].imgs), device)
    # Select threshold solely on validation balanced accuracy; ties favor threshold nearest 0.5.
    thresholds = np.linspace(0.05, 0.95, 91)
    table = pd.DataFrame([metrics(y_val, val_scores, t) for t in thresholds])
    best_score = table["balanced_accuracy"].max()
    candidates = table[table["balanced_accuracy"] == best_score]
    selected_threshold = float(candidates.iloc[(candidates.threshold - 0.5).abs().argmin()].threshold)
    table.to_csv(result_dir / "validation_thresholds.csv", index=False)

    # Only after architecture, checkpoint, and threshold are fixed do we inspect test labels.
    y_test = prepare_labels(raw["test"].labels).numpy().astype(int)
    test_scores = scores_for(model, prepare_volumes(raw["test"].imgs), device)
    test_metrics = metrics(y_test, test_scores, selected_threshold)
    test_metrics.update({"selected_experiment": checkpoint["experiment"],
                         "validation_threshold_criterion": "maximum balanced accuracy"})
    with open(result_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)
    with open("../../data/Assigment3/models/inference_config.json", "w", encoding="utf-8") as f:
        json.dump({"threshold": selected_threshold, "class_names": {"0": "benign", "1": "malignant"},
                   "preprocessing": PREPROCESSING_CONFIG,
                   "checkpoint": "best_model.pt", "experiment": checkpoint["experiment"]}, f, indent=2)

    cm = confusion_matrix(y_test, (test_scores >= selected_threshold).astype(int), labels=[0, 1])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Benign", "Malignant"],
                yticklabels=["Benign", "Malignant"], ax=axes[0])
    axes[0].set(xlabel="Predicted", ylabel="Actual", title="Test confusion matrix")
    fpr, tpr, _ = roc_curve(y_test, test_scores); axes[1].plot(fpr, tpr, label=f"AUC={test_metrics['roc_auc']:.3f}")
    axes[1].plot([0, 1], [0, 1], "--", color="gray"); axes[1].set(xlabel="False positive rate", ylabel="Sensitivity", title="ROC")
    precision, recall, _ = precision_recall_curve(y_test, test_scores)
    axes[2].plot(recall, precision, label=f"AP={test_metrics['pr_auc_average_precision']:.3f}")
    axes[2].set(xlabel="Recall", ylabel="Precision", title="Precision-recall")
    for ax in axes[1:]: ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(result_dir / "test_evaluation.png", dpi=160); plt.close(fig)
    print(json.dumps(test_metrics, indent=2))


if __name__ == "__main__": main()
