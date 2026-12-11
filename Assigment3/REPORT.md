# Project report: 3D CT lung nodule classification

## Objective and dataset

The assignment asks for a binary 3D medical-image classifier using NoduleMNIST3D: label 0 is benign and label 1 is malignant. Each input is a grayscale 28×28×28 voxel volume. The prescribed official split is train 1,158, validation 165, and test 310 (1,633 total). Measured class frequencies, dtype, intensity range, duplicate checks and final performance are recorded below and in the generated notebook/output files.

Initial archive inspection found benign/malignant counts of 863/295 in train, 123/42 in validation, and 246/64 in test. The training positive fraction is 25.5%; the negative-to-positive ratio is about 2.93:1, so class imbalance is present. All three splits contain `uint8` data over the observed range 0–255, with shapes `(N,28,28,28)` and no non-finite values. Exact duplicate counts within each split were zero. The project exploration script checks exact duplicates across splits as well; this cannot determine patient overlap.

## Methodology

Volumes are converted from the MedMNIST array layout to PyTorch `N,C,D,H,W`, cast to float32 and scaled by 255. Labels are flattened to one binary target per volume. The training pipeline shuffles and batches data, caches the small tensors in memory, and applies conservative in-plane reflection plus mild intensity/noise perturbations only during training.

The baseline model uses Conv3D, BatchNorm3D, ReLU, 3D max pooling, one residual block, adaptive global average pooling, dropout and a one-logit linear output (24,745 trainable parameters). The residual shortcut is an identity when shapes agree and a 1×1×1 projection if channel counts differ. `BCEWithLogitsLoss` is used for numerical stability. AdamW, ReduceLROnPlateau and validation-based early stopping are used.

Two required experiments are compared: standard BCE and positive-class weighted BCE with `pos_weight=N_negative/N_positive`. Experiment selection uses validation ROC-AUC. After selecting the checkpoint, a classification threshold is chosen on validation balanced accuracy, with ties resolved toward 0.5. The test set is then evaluated once at that fixed threshold.

## Results

The model was trained on CPU using seed 42, batch size 16, AdamW at learning rate 0.001, four CPU threads, and two persistent data-loader workers prefetching two batches each. Training-only augmentation used in-plane flips and mild intensity/noise changes. The baseline ran for 20 epochs and achieved validation ROC-AUC 0.8461; class weighting early-stopped after 17 epochs with validation ROC-AUC 0.8438. The unweighted baseline was selected using validation ROC-AUC. This is a single-run comparison and the validation set is small.

The validation threshold maximizing balanced accuracy (with ties resolved toward 0.5) was 0.49. With this fixed threshold, independent test results were:

| Metric | Test result |
| --- | ---: |
| Accuracy | 0.832 |
| Precision | 0.607 |
| Sensitivity / recall | 0.531 |
| Specificity | 0.911 |
| F1 | 0.567 |
| Balanced accuracy | 0.721 |
| ROC-AUC | 0.881 |
| PR-AUC (average precision) | 0.696 |
| Confusion matrix (TN, FP, FN, TP) | 224, 22, 30, 34 |

The chosen threshold identifies 34 of 64 malignant test nodules (30 false negatives), with 22 false positives among 246 benign nodules. It favors specificity over sensitivity at this validation-selected operating point; lowering the threshold can increase sensitivity while raising false positives. These metrics describe this benchmark split only and should not be interpreted as clinical performance. The generated `../../data/Assigment3/models/experiment_summary.json`, training histories, `../../data/Assigment3/results/test_metrics.json`, and `../../data/Assigment3/results/test_evaluation.png` are the machine-readable and visual records.

## Interpretation and limitations

Accuracy alone is inadequate when class frequencies differ. Sensitivity measures malignant nodules detected; specificity measures benign nodules correctly identified; precision describes the fraction of malignant predictions that are correct. The confusion matrix and precision-recall curve make false-negative and false-positive tradeoffs visible. The threshold chosen by balanced accuracy weights sensitivity and specificity equally, but is not a clinical operating point.

The benchmark is small and downsampled. Exact array duplicate checks found no duplicates within or across splits, but the simple dataset interface provides no patient identifiers, so patient-level split integrity cannot be verified. Results have substantial sampling uncertainty and cannot be generalized to raw clinical CT. The model is for education only and is not clinically validated.

## Reproducibility artifacts

The selected model state is saved as `../../data/Assigment3/models/best_model.pt`; threshold and preprocessing metadata are saved in `../../data/Assigment3/models/inference_config.json`. `src/predict.py` demonstrates reloading and prediction on a compatible `.npy` volume. The notebook also checks prediction consistency after reloading.
