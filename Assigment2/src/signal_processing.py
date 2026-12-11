"""Transparent signal-processing operations for a single GRABMyo trial."""
from __future__ import annotations

import numpy as np
from scipy import signal


def design_bandpass(fs: float = 2048.0, low_hz: float = 20.0, high_hz: float = 450.0, order: int = 4):
    """Return Butterworth second-order-section coefficients.

    SOS groups the filter into stable biquads. The cutoffs are below Nyquist
    (fs/2=1024 Hz) and follow the device's stated 10-450 Hz passband, with a
    20 Hz high-pass corner to reduce low-frequency motion artifact.
    """
    if not 0 < low_hz < high_hz < fs / 2:
        raise ValueError("Require 0 < low_hz < high_hz < Nyquist frequency")
    return signal.butter(order, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")


def preprocess_trial(samples: np.ndarray, fs: float = 2048.0, edge_seconds: float = 0.10) -> np.ndarray:
    """Zero-phase bandpass filter and trim edge transients.

    Input/output shape is (time samples, 16 channels). This offline operation
    uses future samples and therefore is not itself a real-time filter.
    """
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 16 or not np.isfinite(x).all():
        raise ValueError("Expected a finite (samples, 16) signal matrix")
    sos = design_bandpass(fs=fs)
    filtered = signal.sosfiltfilt(sos, x, axis=0)
    # int() matches the assignment notebook's 204-sample trim at 2048 Hz.
    edge = int(edge_seconds * fs)
    if edge < 0 or 2 * edge >= len(filtered):
        raise ValueError("Edge trim must be non-negative and shorter than the trial")
    return filtered[edge:len(filtered) - edge if edge else None]


def welch_psd(samples: np.ndarray, fs: float = 2048.0, nperseg: int = 2048):
    """Return frequency (Hz) and power spectral density (signal-units²/Hz)."""
    return signal.welch(np.asarray(samples), fs=fs, nperseg=nperseg, axis=0)
