"""Predict a GRABMyo trial using a model produced by train_baseline.py."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np

from .data_loader import read_forearm
from .features import extract_trial_features


def predict_record(record_path: str | Path, model_path: str | Path = "../../data/Assigment2/models/logistic_regression.joblib"):
    bundle = joblib.load(model_path)
    signal_matrix = read_forearm(record_path, sampling_rate=bundle["sampling_rate"])
    feature_row = extract_trial_features(signal_matrix, fs=bundle["sampling_rate"])
    feature_vector = np.asarray([[feature_row[key] for key in bundle["features"]]], dtype=float)
    model = bundle["model"]
    class_id = int(model.predict(feature_vector)[0])
    probabilities = model.predict_proba(feature_vector)[0]
    return {
        "gesture_id": class_id,
        "gesture": bundle["gesture_names"][class_id],
        "probabilities": {bundle["gesture_names"][int(label)]: float(prob)
                          for label, prob in zip(model.classes_, probabilities)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path, help="Path to WFDB record without .hea/.dat suffix")
    parser.add_argument("--model", type=Path, default=Path("../../data/Assigment2/models/logistic_regression.joblib"))
    args = parser.parse_args()
    result = predict_record(args.record, args.model)
    print(f"Predicted gesture: {result['gesture']} (ID {result['gesture_id']})")
    print("Class probabilities:")
    for label, value in sorted(result["probabilities"].items(), key=lambda pair: -pair[1]):
        print(f"  {label:24s} {value:.3f}")


if __name__ == "__main__":
    main()
