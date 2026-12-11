"""GRABMyo WFDB discovery and reading helpers.

The assignment uses one whole five-second trial per example. This module keeps
trial identifiers beside the samples so participant/session separation remains
possible throughout analysis.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd

GESTURES = {
    11: "Wrist Extension", 12: "Wrist Flexion", 13: "Forearm Supination",
    14: "Forearm Pronation", 15: "Hand Open", 16: "Hand Close", 17: "Rest",
}
CHANNELS = tuple(f"F{i}" for i in range(1, 17))
FILENAME = re.compile(
    r"session(?P<session>[1-3])_participant(?P<participant>\d+)_"
    r"gesture(?P<gesture>\d+)_trial(?P<trial>\d+)$", re.I
)


@dataclass(frozen=True)
class Trial:
    """Metadata and headerless WFDB record path for one trial."""
    path: Path
    session: int
    participant: int
    gesture: int
    trial: int

    @property
    def partition(self) -> str:
        if 1 <= self.participant <= 33 and self.session in (1, 2):
            return "train"
        if 34 <= self.participant <= 43 and self.session == 3:
            return "test"
        return "excluded"


def discover_trials(root: str | Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Inventory selected headers and note missing/orphan paired data files."""
    root = Path(root)
    rows = []
    # Project scope is intentionally fixed to the downloaded Session 1 data.
    # Keep this explicit so adding Session2/3 locally cannot alter discovery.
    for header in sorted(root.glob("Session1/session*_participant*/session*_participant*_gesture*_trial*.hea")):
        match = FILENAME.fullmatch(header.stem)
        if not match:
            continue
        ids = {key: int(value) for key, value in match.groupdict().items()}
        if ids["gesture"] not in GESTURES or not 1 <= ids["trial"] <= 7:
            continue
        rows.append({**ids, "gesture_name": GESTURES[ids["gesture"]],
                     "partition": Trial(header.with_suffix(""), **ids).partition,
                     "header_path": str(header), "record_path": str(header.with_suffix("")),
                     "has_data": header.with_suffix(".dat").is_file()})
    table = pd.DataFrame(rows)
    data_stems = {p.stem.lower() for p in root.glob("Session1/session*_participant*/session*_participant*_gesture*_trial*.dat")}
    header_stems = {p.stem.lower() for p in root.glob("Session1/session*_participant*/session*_participant*_gesture*_trial*.hea")}
    counts = {
        "selected_headers": len(table),
        "complete_pairs": int(table["has_data"].sum()) if len(table) else 0,
        "missing_dat": int((~table["has_data"]).sum()) if len(table) else 0,
        "orphan_dat": len(data_stems - header_stems),
        "duplicate_keys": int(table.duplicated(["session", "participant", "gesture", "trial"]).sum()) if len(table) else 0,
    }
    return table, counts


def read_forearm(record_path: str | Path, sampling_rate: int = 2048) -> np.ndarray:
    """Read only F1-F16 from a GRABMyo WFDB record; return (samples, channels)."""
    try:
        import wfdb
    except ImportError as exc:
        raise ImportError("Install project dependencies first: pip install -r requirements.txt") from exc
    record = wfdb.rdrecord(str(record_path), channels=list(range(16)))
    x = np.asarray(record.p_signal, dtype=np.float64)
    if tuple(record.sig_name or ()) != CHANNELS:
        raise ValueError(f"Expected channels {CHANNELS}; found {record.sig_name}")
    if record.fs != sampling_rate:
        raise ValueError(f"Expected {sampling_rate} Hz; found {record.fs}")
    if x.shape != (10_240, 16) or not np.isfinite(x).all():
        raise ValueError(f"Expected 10,240 x 16 finite samples; found {x.shape}")
    return x
