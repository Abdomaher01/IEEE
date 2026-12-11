"""Trial-level time, frequency, and time-frequency EMG features."""
from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.integrate import trapezoid

from .signal_processing import preprocess_trial


def extract_trial_features(raw: np.ndarray, fs: float = 2048.0) -> dict[str, float]:
    """Create 16 features per channel (256 total) from one 16-channel trial.

    These definitions mirror the submitted assignment notebook. Features are
    trial summaries, not window summaries, as required by the assignment PDF.
    """
    import pywt

    x = preprocess_trial(raw, fs=fs)
    eps = np.finfo(float).eps
    rms_all = np.sqrt(np.mean(x * x, axis=0))
    rms_total = rms_all.sum()
    result: dict[str, float] = {}
    for ch in range(16):
        v = x[:, ch]
        prefix = f"F{ch + 1}_"
        diff = np.diff(v)
        threshold = max(1e-12, 0.01 * float(np.std(v)))
        result[prefix + "MAV"] = float(np.mean(np.abs(v)))
        result[prefix + "RMS"] = float(rms_all[ch])
        result[prefix + "RelRMS"] = float(rms_all[ch] / rms_total) if rms_total > eps else 0.0
        result[prefix + "Variance"] = float(np.var(v, ddof=1))
        result[prefix + "WL"] = float(np.sum(np.abs(diff)))
        result[prefix + "ZC"] = float(np.sum((v[:-1] * v[1:] < 0) & (np.abs(diff) >= threshold)))
        d1, d2 = diff[:-1], diff[1:]
        result[prefix + "SSC"] = float(np.sum((d1 * d2 < 0) & (np.abs(d1) >= threshold) & (np.abs(d2) >= threshold)))
        # Keep the notebook's 1024-sample Welch segments so cached features and
        # modular inference use the same frequency-bin spacing (2 Hz).
        freq, psd = signal.welch(v, fs=fs, nperseg=min(1024, len(v)))
        power = float(trapezoid(psd, freq))
        result[prefix + "SpectralPower"] = power
        if power > eps:
            result[prefix + "MeanFreq"] = float(trapezoid(freq * psd, freq) / power)
            result[prefix + "MedianFreq"] = float(freq[min(np.searchsorted(np.cumsum(psd), psd.sum() / 2), len(freq) - 1)])
            result[prefix + "PeakFreq"] = float(freq[np.argmax(psd)])
        else:
            result[prefix + "MeanFreq"] = result[prefix + "MedianFreq"] = result[prefix + "PeakFreq"] = 0.0
        coeffs = pywt.wavedec(v, "db4", level=4)
        # wavedec returns [cA4, cD4, cD3, cD2, cD1]; reverse details so the
        # named D1..D4 columns match PyWavelets' actual decomposition levels.
        detail_coeffs_d1_to_d4 = coeffs[1:][::-1]
        energies = np.asarray([np.sum(c * c) for c in detail_coeffs_d1_to_d4], dtype=float)
        total = energies.sum()
        probs = energies / total if total > eps else np.zeros_like(energies)
        for level, energy in enumerate(energies, 1):
            result[prefix + f"DWT_D{level}_Energy"] = float(energy)
        result[prefix + "DWT_Entropy"] = float(-np.sum(probs * np.log2(probs + eps)))
    if len(result) != 256 or not np.isfinite(list(result.values())).all():
        raise ValueError("Feature extraction did not produce 256 finite values")
    return result
