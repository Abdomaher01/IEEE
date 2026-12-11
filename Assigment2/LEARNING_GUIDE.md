# EMG learning guide: from electrode to prediction

This guide complements the executed assignment notebook. It explains the ideas behind the notebook and points to small reusable implementations in `src/`. The graded assignment uses whole trials; windowing and the CNN are optional extensions and must not replace the required trial-level evaluation.

## Project question and data flow

The input is one five-second surface EMG trial from 16 forearm electrodes, stored as a WFDB record. The target is one of seven gesture labels. The pipeline turns each trial into a 256-number feature vector, learns a mapping from vectors to labels, and measures performance with participants held out as groups. The output is a predicted gesture and class probabilities. A real prosthetic controller would need additional calibration, safety checks, and low-latency acquisition work; this offline dataset alone does not establish clinical or device performance.

```text
WFDB trial (10,240 x 32) -> F1-F16 (10,240 x 16) -> filter -> trial features (256)
      -> participant-grouped model selection -> held-out participant prediction
```

## Stage 1 — EMG physiology and measurement

Electromyography measures voltage changes associated with muscle-fiber depolarization. A motor neuron and the muscle fibers it activates form a motor unit. During a voluntary contraction, the nervous system recruits motor units and changes their firing rates. Surface electrodes observe the superposition of many motor-unit action potentials after they pass through tissue. The resulting signal is noisy and stochastic because individual units fire asynchronously; it is non-stationary because recruitment, force, fatigue, and arm posture change over time.

Surface EMG is non-invasive and samples a broad volume of muscle. Intramuscular EMG uses a needle or wire near individual fibers and has a more local view. Neither electrode type directly measures force. Amplitude often rises with activation, but electrode placement, skin impedance, tissue thickness, fatigue, motion, and cross-talk also change the recorded amplitude.

The voltage is represented as samples `x[n]`. At sampling rate `fs`, sample `n` corresponds to time `t[n] = n/fs`; here `fs = 2048 Hz` and `dt = 1/fs = 0.4883 ms`. Each five-second trial has `N = 5*2048 = 10,240` samples. A channel is one electrode location, not a gesture. WFDB headers identify channels and physical units; this dataset reports mV.

**Common contaminants:** movement/cable artifact is strongest at low frequencies; mains interference appears near the local grid frequency; electrode motion changes baseline; amplifier noise and cross-talk add unwanted components. A saturated/clipped waveform cannot be repaired by filtering.

**Check yourself:** Why can a larger RMS value indicate stronger contraction without being a calibrated force measurement? What does the time axis show that a class label does not?

## Stage 2 — Dataset and trial labels

GRABMyo v1.1.0 records 43 participants on three different days, with seven trials for each of 17 gestures per person/session. A record is a 10,240-by-32 matrix at 2048 Hz. The assignment selects gestures 11–17: Wrist Extension, Wrist Flexion, Forearm Supination, Forearm Pronation, Hand Open, Hand Close, and Rest. Only channels F1–F16 (one-based columns 1–16) may be used; wrist and unused columns are excluded. Each trial file's name provides session, participant, gesture, and repetition.

The expected complete set is 49 trials per participant-session (7 gestures x 7 repetitions). The assignment's fixed training set is participants 1–33 in Sessions 1 and 2; its final test set is participants 34–43 in Session 3. Participants 1–33 in Session 3 and participants 34–43 in Sessions 1–2 are excluded. These rules make both identity and day novel in the final test.

**Local inventory:** The downloaded raw folder contains Session1 only for participants 1–30; the notebook and scripts are fixed to this scope. Among selected gesture headers, 1,450 of 1,462 have a paired data file. Participants 1–29 have 49 complete trials each; participant 30 has 29. Session 2 and Session 3 are absent. Therefore the assignment test cannot be run locally. The notebook reports participant-held-out Session 1 cross-validation instead, clearly labeled as a substitute analysis, not as the required unseen-day test.

**Check yourself:** Why does a random trial split make the task easier than a participant split? What changes between recording days even when a person repeats the same gesture?

## Stage 3 — Sampling, amplitude, and spectra

An analog voltage is continuous in time. An ADC samples it at discrete instants. The Nyquist-Shannon condition says a band-limited signal with maximum frequency `fmax` needs `fs > 2*fmax` for ideal reconstruction. At 2048 Hz, the Nyquist frequency is 1024 Hz. Components above Nyquist fold into lower frequencies (aliasing); filtering after digitization cannot undo that folding. Quantization maps voltages to finite digital levels and contributes quantization error.

For a sinusoid `x(t)=A cos(2*pi*f*t + phi)`, `A` is amplitude, `f` is cycles per second, period is `T=1/f`, and `phi` is phase. RMS is `sqrt((1/N) sum x[n]^2)`; for a zero-mean sinusoid it is `A/sqrt(2)`. RMS summarizes signal magnitude and relates to electrical power into a fixed load, but sEMG RMS is not a direct force scale.

The DFT represents finite samples as sinusoids:

`X[k] = sum(n=0..N-1) x[n] exp(-j 2*pi*k*n/N)`

The FFT computes the same DFT efficiently. For real-valued data, positive frequencies run from 0 to `fs/2`; bin spacing is approximately `fs/N`. Windowing and short segments trade frequency resolution for time localization. A power spectral density (PSD) estimates power per hertz. Welch's method averages spectra from overlapping segments to reduce variance. The notebook uses Welch PSD and a spectrogram to examine real trials.

**Check yourself:** At 2048 Hz and 2048 samples, what is the DFT bin spacing? Why does an FFT peak not itself say which muscle produced that frequency?

## Stage 4 — Filtering and preprocessing

The device documentation gives an analog passband of about 10–450 Hz. The notebook uses a digital fourth-order Butterworth band-pass from 20 to 450 Hz: the 20 Hz high-pass edge reduces slow movement/baseline artifact, and the upper edge respects the recorded system band. A Butterworth response is smooth in its passband. A fourth-order design has a steeper transition than a lower-order design, at the cost of more phase and transient behavior.

SciPy's `butter(..., output="sos")` returns second-order-section coefficients. Each section is a stable biquad implementation of the overall transfer function. `sosfiltfilt` filters forward and backward. The two phase shifts cancel, so peaks are not shifted in time, while effective magnitude attenuation is applied in both passes. It is an offline operation because the backward pass needs future samples. Startup and ending transients are trimmed by 100 ms (204 samples) at each edge, leaving 9,832 samples (4.80 s).

The recording site was in Waterloo, Canada; the data show a pre-existing 60 Hz notch. The assignment notebook does not add a 50 Hz notch: that frequency has no observed interference spike here, and removing it could suppress physiological content. The choice is based on the supplied device/site evidence and PSD plots, not on a universal EMG recipe.

Filtering changes frequency content. Normalization rescales values; standardization subtracts a mean and divides by a standard deviation. The model pipeline fits `StandardScaler` only on each training fold. Per-trial waveform z-scoring is avoided because it would erase contraction intensity. `RelRMS` retains the distribution of activity across electrodes while reducing overall scale variation. Rectification takes absolute values, often before smoothing for an envelope; it is not required for the feature pipeline. Smoothing reduces rapid variation but can hide timing detail.

**Check yourself:** Why is a 50 Hz notch not justified just because 50 Hz mains exists in some countries? Why must a scaler be fitted separately inside each cross-validation training fold?

## Stage 5 — Segmentation and window trade-offs

The assignment treats the five-second trial as one labeled observation. If a continuous recording is divided into windows, a window of `L` samples lasts `L/fs` seconds, and a step of `S` samples creates overlap `1-S/L`. Short windows reduce decision latency but estimate spectra less precisely and may not capture a stable gesture. Long windows improve statistical stability but respond more slowly. Window labels must follow the corresponding trial's gesture, participant, and session metadata.

Overlapping windows are strongly correlated. If windows from the same trial or person are randomly split between training and test, the model can recognize person-specific patterns rather than generalize. Always split participants first, then form windows within each partition. The optional CNN script uses 512-sample (0.25 s) windows spaced one second apart and participant-grouped validation (participants 25–30 held out).

**Check yourself:** How many seconds does a 1024-sample window represent at 2048 Hz? Why should overlap not increase the nominal number of independent participants?

## Stage 6 — Features and their meaning

Each channel gets the following time-domain summaries for samples `x[1..N]`:

- **MAV:** `(1/N) sum |x[n]|`; average absolute voltage, a robust activity summary.
- **RMS:** `sqrt((1/N) sum x[n]^2)`; emphasizes larger excursions and is sensitive to contraction intensity.
- **RelRMS:** `RMS_c / sum_k RMS_k`; describes the spatial share of activity for channel `c`, with scale information intentionally removed.
- **Variance:** `(1/(N-1)) sum (x[n]-mean(x))^2`; amplitude dispersion.
- **Waveform length:** `sum |x[n+1]-x[n]|`; cumulative signal change, influenced by both amplitude and frequency.
- **Zero crossings:** count adjacent sign changes above a small difference threshold; a rough frequency/complexity proxy sensitive to noise.
- **Slope sign changes:** count reversals in first-difference direction above threshold; also noise sensitive.

Frequency summaries from a PSD `P(f)` include integrated power `integral P(f) df`, mean frequency `integral fP(f)df / integral P(f)df`, median frequency (the frequency dividing total spectral power in half), and peak frequency (largest PSD bin). The four-level `db4` discrete wavelet transform produces detail coefficients at multiple scales. Detail-band energies summarize activity across scales, and Shannon entropy `-sum p_i log2(p_i)` describes how dispersed the detail energy is. Here 7 time + 4 frequency + 5 wavelet features per channel produce `16*16 = 256` values per trial.

**Check yourself:** Which feature most directly retains overall activation magnitude? Why are ZC and SSC affected by noise? What does an increase in spectral entropy suggest about energy distribution?

## Stage 7 — Models and validation

The feature matrix `X` has shape `(trials, 256)`; the target vector `y` contains one of seven gesture IDs per trial. Logistic Regression learns linear class scores and is interpretable as a regularized baseline. RBF Support Vector Machine makes smooth nonlinear boundaries using distances in standardized feature space. Random Forest averages decision trees and can model interactions without scaling, but deep trees can fit participant-specific quirks. A majority `DummyClassifier` provides a simple reference.

The assignment selects hyperparameters using `GroupKFold` with participant ID as the group. `GridSearchCV` optimizes macro F1, which calculates F1 separately for each class and averages the seven values equally. Macro averaging prevents a frequent class from dominating the score. Standardization is in the model pipeline so each fold learns its mean and standard deviation using that fold's training data only.

An inner grouped CV selects hyperparameters; an outer grouped CV estimates performance. The notebook uses nested grouped out-of-fold evaluation because the true final test files are missing. This estimates new-participant performance within the available day. It does not estimate new-day generalization.

**Check yourself:** Why does macro F1 differ from accuracy? What does nesting hyperparameter selection inside the outer fold protect against?

## Stage 8 — Metrics and error analysis

For a class, `precision = TP/(TP+FP)`, `recall = TP/(TP+FN)`, and `F1 = 2*precision*recall/(precision+recall)`. Accuracy is `(number correct)/(number total)`. The confusion matrix has true classes in rows and predicted classes in columns in the notebook display. Per-class F1 shows which gestures are difficult; per-participant accuracy reveals variability hidden by an overall mean. ROC-AUC is most naturally binary; multiclass AUC needs a defined one-vs-rest or one-vs-one averaging rule and probability scores.

Overfitting means training performance exceeds performance on unseen groups; underfitting means the model cannot capture useful patterns even on training data. The Random Forest's perfect training-fold score alongside a weaker validation score is a sign of overfit. Confusion between pronation, hand opening, and wrist flexion may reflect overlapping muscle recruitment, but confusion alone cannot prove a physiological cause.

## Stage 9 — Optional CNN foundations

The optional PyTorch baseline consumes a tensor shaped `(batch, channels, samples)`, for example `(64, 16, 512)`. A `Conv1d` kernel slides over time and learns local temporal patterns; output channels are learned feature maps. For the implemented input, the shape progresses as `(B,16,512) -> (B,32,512) -> (B,32,256) -> (B,64,256) -> (B,64,128) -> (B,96,128) -> (B,96,1) -> (B,7)`. Batch normalization stabilizes intermediate scales, ReLU applies `max(0,x)`, and max pooling halves time resolution. Adaptive average pooling reduces the final sequence to one value per feature map; a linear layer returns seven logits. The network has 50,919 trainable parameters. Cross entropy compares logits with integer class labels, and Adam updates the weights by backpropagation. The saved window contains 512 samples (0.25 s), so replace 512 in the example if you change the script configuration.

The model uses train-only channel mean and standard deviation. The optional script reserves whole participants for validation and saves the checkpoint plus normalization parameters. It records training and validation loss, accuracy, and macro F1, and saves learning curves. Its quarter-second windows are sampled one second apart to limit memory. It does not claim an assignment test score: the fixed Session 3 test partition is unavailable. Training/evaluating this extension requires installing PyTorch separately.

**Check yourself:** Why does a Conv1d input put channels before time? Why must train-only normalization be saved beside the model for inference?

## Stage 10 — Offline versus real-time use

An offline pipeline can use the full trial and `sosfiltfilt`. A real-time system receives samples in a stream, appends them to a buffer, applies causal filtering, waits until a window is complete, computes features or CNN logits, then emits a gesture. A causal filter has phase delay and state; it cannot look ahead. A 0.5 s window already imposes at least 0.5 s observation delay, plus compute and communication. The supplied data support simulated streaming, not a claim of hardware operation.

## Stage 11 — Extensions, introduced one at a time

Window length and overlap change latency and sample correlation. Feature selection may reduce noise and computation but must be nested inside grouped validation. PCA rotates correlated features into variance-ranked components; it is not a gesture-aware selector and must be fitted inside each fold. Class weights penalize errors on less represented classes. Transfer/domain adaptation can address session or participant shifts but needs a clearly defined adaptation protocol. More complex CNNs, CNN-LSTM, and transformers should be compared against the simple baseline only after a valid held-out protocol is available.

## Stage 12 — Reproducibility and responsible conclusions

Record data version, selected channels, label mapping, filter settings, feature definitions, participant partition, random seeds, library versions, and the exact evaluation mode. Never call Session 1 cross-validation the Session 3 test. The notebook and README preserve this distinction. This project remains Session1-only. The current results describe participant-held-out validation within that day, not cross-session or unseen-day performance.

### Dataset citation

Pradhan, A., He, J. & Jiang, N. “Multi-day dataset of forearm and wrist electromyogram for hand gesture recognition and biometrics.” *Scientific Data* 9, 733 (2022). [GRABMyo on PhysioNet](https://physionet.org/content/grabmyo/1.1.0/).
