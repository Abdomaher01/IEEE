# EMG Gesture Recognition: Technical Report

**IEEE EMBS CUSB AI Committee — Session 2 assignment**  
**Dataset:** GRABMyo v1.1.0  
**Scope:** Session1-only data; seven gesture classes; 16 forearm channels; participant-grouped learning.

## 1. Objective

Build a reproducible EMG gesture classifier and explain the signal processing, trial-level features, leakage controls, model selection, and evaluation. The assignment's intended final test asks for new participants (34–43) on a new recording day (Session 3). Accuracy is secondary to a sound method and clear interpretation.

## 2. Dataset and availability

GRABMyo contains recordings from 43 participants, three sessions on different days, 17 gestures, and seven repetitions per gesture. A trial contains 10,240 samples at 2,048 Hz in 32 columns. The model uses only forearm channels F1–F16 and gesture IDs 11–17: Wrist Extension, Wrist Flexion, Forearm Supination, Forearm Pronation, Hand Open, Hand Close, and Rest. A complete participant-session has 49 selected trials.

The downloaded raw dataset contains Session1 only, for participants 1–30; the notebook and training scripts explicitly ignore any other session folder. It has 1,462 selected headers and 1,450 paired recordings; participants 1–29 have 49 complete recordings each and participant 30 has 29. Twelve selected headers lack `.dat` files. No Session 2 or Session 3 recordings are present. As a result, the prescribed 3,234-trial train set and 490-trial test set cannot be assembled. The fixed test is reported as unavailable; nested Session 1 participant-grouped evaluation is a clearly labeled substitute analysis.

## 3. Signal processing

WFDB headers confirm the signal names, sample rate, sample count, and physical unit (mV). Four channels are inspected in time-domain plots; Welch PSD and a spectrogram are used to examine frequency content. Signal means are near zero, and active gesture power is concentrated in the device band. The source documentation identifies an EMG-USB2+ system with an analog 10–450 Hz passband, recorded at Waterloo, Canada.

The digital preprocessing uses a fourth-order Butterworth band-pass from 20 to 450 Hz, implemented as second-order sections and applied with forward-backward filtering. The 20 Hz lower edge attenuates slow movement artifact; the upper edge follows the hardware passband. The recording already shows 60 Hz mains suppression, so no additional 50 Hz notch is applied. The first and last 100 ms are trimmed to reduce filter transients. Per-trial waveform z-scoring is avoided because it would remove contraction intensity information. Relative RMS features describe channel shares; StandardScaler is fit within each cross-validation pipeline.

## 4. Trial features

Each filtered trial contributes 16 features per channel across 16 forearm channels (256 values total): MAV, RMS, relative RMS, variance, waveform length, zero crossings, slope sign changes, Welch mean/median/peak frequency, integrated spectral power, four detail-band wavelet energies, and wavelet entropy. The feature CSV has 1,450 rows and 256 finite measurements per row. Its metadata preserves participant, session, gesture, trial, and partition. Feature extraction is trial-level, matching the assignment.

## 5. Split and model selection

The assignment’s official partition (participants 1–33, Sessions 1–2 for training; participants 34–43, Session3 for testing) cannot be assembled with the downloaded data. The analysis is explicitly restricted to Session1 participants 1–30; all 1,450 usable rows are used as the training pool for grouped validation, and there are zero official test rows. There are no duplicate trial keys. Five-fold GroupKFold keeps all trials of a participant together. Logistic Regression and RBF SVM use a StandardScaler inside their pipelines; Random Forest uses no scaling. Grid search optimizes macro F1. A majority classifier is included as a baseline. Nested GroupKFold estimates out-of-participant predictions on the available 30 participants without reusing each held-out participant during tuning.

## 6. Results on available Session 1 data

These are nested participant-held-out Session 1 results, not the assignment's Session 3 test results.

| Model | Group CV macro F1, mean ± SD | Nested OOF accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Majority baseline | 0.0362 ± 0.0009 | — | — | — | — |
| Logistic Regression | 0.8634 ± 0.0373 | 0.8628 | 0.8663 | 0.8631 | 0.8640 |
| RBF SVM | 0.8566 ± 0.0340 | 0.8448 | 0.8472 | 0.8451 | 0.8458 |
| Random Forest | 0.8161 ± 0.0564 | 0.8034 | 0.8081 | 0.8037 | 0.8050 |

Logistic Regression performed best on the nested Session 1 grouped evaluation. Its per-class F1 was highest for Wrist Extension (0.9635) and lowest for Forearm Pronation (0.7346). The classifier often confused pronation with Hand Open and Wrist Flexion. The per-participant LR accuracy averaged 0.8646 (SD 0.1143), with median 0.8980, minimum 0.6122, and maximum 1.0000. Variation across participants shows why a single pooled score is not enough. The tuned Random Forest used 400 trees, square-root feature sampling, and a minimum leaf size of 3; its training-fold macro F1 was 0.9959, indicating that even this regularized forest fit the training participants very closely.

## 7. Optional CNN baseline

A small three-layer 1D CNN was trained on 0.25-second windows sampled one second apart from each five-second trial. It was validated on held-out participants 25–30 from Session 1; the training participants were 1–24. Normalization statistics were fit on training windows only. This is an educational within-day, cross-participant validation experiment and is not the fixed Session 3 assignment test.

| Epoch | Training loss | Validation loss | Training accuracy | Validation accuracy | Validation macro F1 |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.2759 | 1.1897 | 0.6209 | 0.5511 | 0.5289 |
| 2 | 0.7326 | 0.6939 | 0.8029 | 0.7847 | 0.7784 |
| 3 | 0.5431 | 0.6595 | 0.8588 | 0.7766 | 0.7696 |

The checkpoint, normalization parameters, and window configuration are saved under `../../data/Assigment2/models/emg_cnn.pt`. The epoch history and learning curves are under `../../data/Assigment2/results/`. Validation accuracy peaked at epoch 2; the checkpoint is from epoch 3, which had the lowest validation loss in this three-epoch run. A longer, prespecified schedule and the actual Session 3 test data are needed for a final comparison.

## 8. Limitations and conclusion

The principal limitation is that only Session1 was downloaded; Session2/3 and the official held-out test are not used. The available estimates measure generalization to unseen participants within Session 1, not robustness to a new recording day. Participant 30 is incomplete, modest class-count differences remain, and the selected filter/features are engineering choices that should be reassessed using training data if the project scope changes and additional days are explicitly acquired. Cross-validation results do not establish clinical utility or real-time readiness.

The notebook demonstrates a defensible preprocessing and evaluation pipeline and favors Logistic Regression among the three classical models. The corrected DWT feature labels are in the `D1` through `D4` order returned by the explicit reversal of PyWavelets' `[D4, D3, D2, D1]` detail coefficients; the report metrics above correspond to the final notebook rerun. The official Session 3 test is outside this Session1-only run and remains unreported. See [LEARNING_GUIDE.md](LEARNING_GUIDE.md) for equations and teaching notes, and [README.md](README.md) for setup and commands.

## Dataset reference

Pradhan, A., He, J. & Jiang, N. “Multi-day dataset of forearm and wrist electromyogram for hand gesture recognition and biometrics.” *Scientific Data* 9, 733 (2022). [GRABMyo v1.1.0](https://physionet.org/content/grabmyo/1.1.0/).
