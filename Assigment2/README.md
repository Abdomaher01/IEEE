# GRABMyo EMG Gesture Recognition

IEEE EMBS CUSB · AI Committee · Session 2 Assignment: a reproducible, trial-level machine-learning pipeline for seven forearm/hand gestures using **GRABMyo v1.1.0**.

## Dataset & Scope

- **Source:** [PhysioNet GRABMyo v1.1.0](https://physionet.org/content/grabmyo/1.1.0/) — Pradhan, A., He, J. & Jiang, N., *Scientific Data* 9, 733 (2022).
- **Channels used:** **16 forearm channels (`F1–F16`, columns 1–16)** ONLY; wrist (`W1–W12`) and unused (`U1–U4`) channels are excluded.
- **Gestures used (7 classes, IDs `11–17`):** Wrist Extension (`11`), Wrist Flexion (`12`), Forearm Supination (`13`), Forearm Pronation (`14`), Hand Open (`15`), Hand Close (`16`), and Rest (`17`). Finger gestures `1–10` are ignored.
- **Local data scope:** The downloaded raw dataset is intentionally **Session1 only**, under `../../data/Assigment2/GRABMyo/Session1/`, covering participants `1–30` (`1,462` selected headers, **`1,450` complete `.hea + .dat` paired trials** across all 7 gestures; participants `1–29` have `49/49` trials each, participant `30` has `29/49` complete `.dat` pairs and `12` headers missing `.dat`). No Session2 or Session3 files are included or used.
- **Honest evaluation protocol:** The assignment’s official unseen-day test uses participants `34–43` in Session3 and cannot be run with the downloaded Session1-only dataset. The notebook and scripts are explicitly scoped to Session1; results are **5-fold nested GroupKFold OOF estimates across participants within Session1**, not unseen-day test results. Adding other session folders will not silently expand training or alter this analysis.

---

## Session 1-only Stage-by-Stage Pipeline Summary

1. **Stage 1 — Data Loading and Metadata:**
   - Discovered all WFDB headers and `.dat` files under `../../data/Assigment2/GRABMyo/`, parsed `(session, participant, gesture, trial)`, filtered to gestures `11–17`, and verified `0` orphan `.dat` files and `0` duplicate trial keys.
   - Verified `1,450` complete usable recordings (`210` Wrist Extension, `210` Wrist Flexion, `210` Forearm Supination, `209` Forearm Pronation, `205` Hand Open, `203` Hand Close, `203` Rest).
2. **Stage 2 — Exploratory Data Analysis (Training Data Only):**
   - Visualized raw time-domain waveforms (`F1–F4`) for all 7 gestures, comparative Welch PSDs (`0–600 Hz` and `0–150 Hz` zoom), and a `Wrist Extension` spectrogram (`F1`).
   - Verified zero NaNs, negligible DC offset (`≤ 0.00037 mV`), `98.5%–99.5%` active-gesture power inside `20–450 Hz`, a pre-existing **`60 Hz` notch** (recorded in Waterloo, Canada; **no `50 Hz` interference**), and ~`2.6×–2.9×` inter-subject amplitude scaling variation.
3. **Stage 3 — Preprocessing & Normalization:**
   - Applied a **4th-order zero-phase Butterworth bandpass filter (`20–450 Hz`, `sosfiltfilt`)** tailored to the `EMG-USB2+` hardware (`2048 Hz`, `10–450 Hz` analog passband), omitted any spurious `50 Hz` notch, and trimmed **`100 ms`** (`204` samples) from both ends (`10,240 → 9,832` samples).
   - Verified before/after time-domain and PSD attenuation (`<20 Hz` drift and `>450 Hz` roll-off suppressed by >4 orders of magnitude above `500 Hz`).
   - Preserved physiological amplitude contrast by avoiding per-trial waveform z-scoring, while adding within-trial `RelRMS` and nesting `StandardScaler` inside CV pipelines for Logistic Regression and SVM.
4. **Stage 4 — Feature Extraction (`256` Features per Trial):**
   - Extracted **16 features × 16 forearm channels = 256 finite features** per trial (`0` missing/NaN, `0` WFDB read failures, cached in `../../data/Assigment2/cache_grabmyo/trial_features_v3.csv`):
     - **Time-domain (7):** `MAV`, `RMS`, `RelRMS` (channel RMS divided by sum across F1–F16), `Variance`, `WL`, `ZC`, `SSC`.
     - **Frequency-domain via Welch PSD (4):** `MeanFreq`, `MedianFreq`, `PeakFreq`, `SpectralPower`.
     - **Time–frequency via 4-level `db4` DWT (5):** `DWT_D1..D4_Energy` and normalized Shannon `DWT_Entropy`.
   - Verified on an artificial sinusoidal signal (`256` finite outputs) and inspected training-only RMS/MPF class distributions.
5. **Stage 5 — Train / Test Split & Leakage Prevention:**
   - Limited the analysis to Session1 participants `1–30`, asserted the Session 1-only boundary and unique trial keys, and confirmed that the official Session3 test is unavailable (`1,450` analysis trials; `0` test trials).
6. **Stage 6 — Classification (5-Fold Participant-Grouped CV):**
   - Verified `0` participant overlap across all 5 `GroupKFold` folds (`24` train / `6` validation participants per fold).
   - Tuned **Logistic Regression**, **SVM (RBF)**, and **Random Forest** via `GridSearchCV(scoring="f1_macro")`, benchmarked against a `DummyClassifier(strategy="most_frequent")` baseline (`CV Macro F1 = 0.0362`).
7. **Stage 7 — Unseen-Participant Evaluation (5-Fold Nested GroupKFold OOF):**
   - Evaluated every participant strictly out-of-sample (nested `5 × 4` `GroupKFold`) for overall Accuracy, Macro Precision, Macro Recall, Macro F1, confusion matrices, per-class F1, and per-participant accuracy across all `30` participants (`0` read failures).

---

## Results

### Cross-Validation & Unseen-Participant Nested OOF Summary (`1,450` Trials, `30` Participants, Session 1)

| Model | Best CV Params | 5-Fold CV Macro F1 (Mean ± Std) | Nested OOF Accuracy | Nested OOF Macro Precision | Nested OOF Macro Recall | Nested OOF Macro F1 | Fixed Session 3 Test (`P34–43`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Baseline (Majority)** | `strategy=most_frequent` | `0.0362 ± 0.0009` | — | — | — | — | Not on disk |
| **Logistic Regression** | `C=0.1` | **`0.8634 ± 0.0373`** | **`0.8628`** | **`0.8663`** | **`0.8631`** | **`0.8640`** | Not on disk |
| **SVM (RBF)** | `C=5.0, gamma=0.001` | `0.8566 ± 0.0340` | `0.8448` | `0.8472` | `0.8451` | `0.8458` | Not on disk |
| **Random Forest** | `n_estimators=400, max_features='sqrt', min_samples_leaf=3` | `0.8161 ± 0.0564` | `0.8034` | `0.8081` | `0.8037` | `0.8050` | Not on disk |

### Per-Class Nested OOF F1-Score

| Gesture | Logistic Regression | SVM (RBF) | Random Forest |
|---|---:|---:|---:|
| Wrist Extension | **0.9635** | 0.9596 | 0.9216 |
| Rest | 0.9307 | **0.9455** | 0.9265 |
| Hand Close | **0.8894** | 0.8488 | 0.8512 |
| Forearm Supination | **0.8670** | 0.8483 | 0.7990 |
| Wrist Flexion | **0.8544** | 0.8486 | 0.8136 |
| Hand Open | 0.8082 | **0.8127** | 0.7488 |
| Forearm Pronation | **0.7346** | 0.6573 | 0.5741 |

- **Per-participant accuracy (`30` unseen participants):** Logistic Regression achieved `0.8646 ± 0.1143` (median `0.8980`, min `0.6122` on P24, max `1.0000` on P3, P7, P9, P30).

---

## Setup and Re-execution

Run commands from the `Assigment2/` directory (the folder containing this README). The notebook and scripts read only `../../data/Assigment2/GRABMyo/Session1`. The raw Session1 files remain in their existing shared data location; derived features, models, and results are written to `../../data/Assigment2/`.

```bash
python -m venv .venv
# Linux / WSL:
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter lab
```

Execute the notebook headlessly from `Assigment2/`:

```bash
jupyter nbconvert --to notebook --execute --inplace EMG_Gesture_Recognition.ipynb
```

Set `GRABMYO_ROOT` if the Session1 dataset resides somewhere else. The notebook only searches its `Session1/` subfolder. Remove `../../data/Assigment2/cache_grabmyo/trial_features_v3.csv` only if recomputing features after modifying preprocessing or feature definitions.

## Additional project files

- [EMG_Gesture_Recognition.ipynb](EMG_Gesture_Recognition.ipynb) is the executed assignment notebook with visible output figures, metrics, and explicit handling of missing Session 2/3 data.
- [LEARNING_GUIDE.md](LEARNING_GUIDE.md) teaches EMG physiology, sampling, Fourier analysis, filters, features, grouped evaluation, an optional CNN, streaming concepts, and self-check questions.
- [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) summarizes the methodology, actual local results, and limitations.
- `src/data_loader.py`, `src/signal_processing.py`, and `src/features.py` provide reusable implementations of WFDB discovery/loading, filtering, and feature extraction.
- `src/train_baseline.py` fits the selected Logistic Regression on the available training trials and saves `../../data/Assigment2/models/logistic_regression.joblib`. It fits a final inference model; use the notebook's cross-validation results for performance claims.
- `src/predict.py` loads a WFDB trial and reports the predicted gesture and probabilities. Invoke it as `python -m src.predict ../../data/Assigment2/GRABMyo/Session1/session1_participant1/session1_participant1_gesture11_trial1` after training the model.
- `src/cnn_model.py` and `src/train_cnn.py` are an optional PyTorch extension. It reads Session1 only and holds out participants 25–30 for grouped validation. Install with `pip install -r requirements-cnn.txt` (or install a CPU-only PyTorch build for a CPU machine), then use `python -m src.train_cnn --data ../../data/Assigment2/GRABMyo`. The checkpoint is saved under `../../data/Assigment2/models/`; its history CSV and training/validation plots go under `../../data/Assigment2/results/`. Its validation is within-day only, not the unavailable Session3 test.
- The trained CNN validation accuracy peaked at `0.7847` with macro F1 `0.7784` at epoch 2. The saved epoch 3 checkpoint had lower validation loss (`0.6595`), as detailed in [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md).

Install `requirements.txt` into your project environment before rerunning. PyTorch is optional and intentionally excluded from the core install because it is large. The notebook was freshly executed from this folder; all cells completed without recorded errors. The separate modules were syntax-checked and exercised on a real GRABMyo trial.
