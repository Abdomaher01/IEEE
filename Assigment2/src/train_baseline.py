"""Fit and save the assignment's selected trial-feature Logistic Regression."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("../../data/Assigment2/cache_grabmyo/trial_features_v3.csv"))
    parser.add_argument("--output", type=Path, default=Path("../../data/Assigment2/models/logistic_regression.joblib"))
    args = parser.parse_args()
    frame = pd.read_csv(args.features)
    # This project deliberately trains from Session 1 only. Session 2/3 are
    # outside the downloaded-data scope, even if copied into the raw folder.
    train = frame[frame["partition"].eq("train") & frame["session"].eq(1)].copy()
    features = [name for name in frame.columns if name.startswith("F")]
    if len(features) != 256:
        raise ValueError(f"Expected 256 feature columns; found {len(features)}")
    if train.empty:
        raise ValueError("No training trials were found in the feature table")
    participants = set(train["participant"].astype(int))
    if not participants.issubset(set(range(1, 34))) or set(train["session"].astype(int)) != {1}:
        raise ValueError("Expected only Session 1 training trials from participants 1-33")
    model = Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced", random_state=42)),
    ])
    model.fit(train[features].to_numpy(float), train["gesture"].to_numpy(int))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": features, "gesture_names": {
        11: "Wrist Extension", 12: "Wrist Flexion", 13: "Forearm Supination",
        14: "Forearm Pronation", 15: "Hand Open", 16: "Hand Close", 17: "Rest",
    }, "sampling_rate": 2048, "channels": [f"F{i}" for i in range(1, 17)],
       "training_participants": sorted(participants),
       "training_sessions": sorted(set(train["session"].astype(int))),
       "evaluation_note": "Fit on available training data only; no Session 3 test trials are local."}, args.output)
    print(f"Saved fit model to {args.output} ({len(train)} trials, {len(features)} features).")
    print("This final fit is for inference; use participant-grouped CV results for performance claims.")


if __name__ == "__main__":
    main()
