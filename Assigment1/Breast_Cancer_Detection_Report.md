# IEEE Engineering in Medicine and Biology Society (EMBS) — AI Track
# Project Report: Breast Cancer Detection Using Machine Learning

---

## Executive Summary

Breast cancer detection is a high-stakes clinical classification problem where diagnostic errors carry asymmetric clinical penalties. This project presents an end-to-end Machine Learning pipeline utilizing the **Wisconsin Diagnostic Breast Cancer (WDBC)** dataset to classify fine needle aspirate (FNA) biopsies into **Benign ($0$)** or **Malignant ($1$)**. 

Strict data leakage prevention practices were implemented by partitioning data into an $80\%$ stratified training set ($N=455$) and a $20\%$ held-out test set ($N=114$) prior to fitting any data transformations. Severe multicollinearity among nuclear size dimensions ($\text{radius}$, $\text{perimeter}$, $\text{area}$) was remediated by retaining $\text{radius}$ and discarding mathematically redundant geometric powers, stabilizing the logistic regression solver.

While the baseline Logistic Regression model ($\theta = 0.50$) achieved an accuracy of $95.61\%$ and an ROC-AUC of $0.9931$, it produced **$4$ False Negatives** ($\text{Recall} = 90.48\%$). In oncology, False Negatives represent undetected malignancies that can lead to cancer progression and mortality. By conducting out-of-fold cross-validated threshold optimization, an optimal clinical operating threshold of **$\theta = 0.35$** was identified, which:
- **Halved False Negatives** from $4$ down to $2$ ($\text{Recall}$ increased to **$95.24\%$**).
- **Increased overall test accuracy** to **$96.49\%$**.
- **Increased the F1-score** to **$95.24\%$**, with only a single additional False Positive ($\text{Precision} = 95.24\%$).
- For high-sensitivity screening environments, a lower threshold ($\theta = 0.15$) captured **$97.62\%$** of malignancies ($1$ False Negative out of $42$ cancer cases).

Feature importance and Odds Ratio analysis revealed that extreme nuclear radius ($\text{radius\_worst}$, $\text{OR} = 3.20$), boundary indentation frequency ($\text{concave points\_mean}$, $\text{OR} = 2.37$), and chromatin texture irregularity ($\text{texture\_worst}$, $\text{OR} = 2.31$) are the primary morphological drivers of malignancy.

---

## 1. Introduction & Clinical Background

Breast cancer is one of the leading causes of cancer mortality among women globally. Early and accurate detection drastically improves clinical outcomes, elevating 5-year relative survival rates above $90\%$. Fine Needle Aspirate (FNA) biopsy is an established, minimally invasive diagnostic procedure wherein cell samples are extracted from a suspicious breast mass via a thin needle, placed on a glass slide, stained, and digitally imaged.

The objective of this assignment is to develop, evaluate, and interpret a machine learning classification pipeline to differentiate between **Benign** (non-cancerous, localized) and **Malignant** (cancerous, invasive) lesions, while addressing:
1. Strict prevention of data leakage.
2. Clinical interpretability of morphological features.
3. Asymmetric error costs (False Negatives vs. False Positives).
4. Decision threshold optimization for clinical deployment.

---

## 2. Dataset Overview & Morphological Semantics

The Wisconsin Diagnostic Breast Cancer (WDBC) dataset consists of $569$ patient biopsy records. Features describe morphological characteristics of cell nuclei digitized from FNA microscopic images.

### 2.1 Feature Decomposition
Ten real-valued geometric characteristics are computed for each individual cell nucleus:
1. **Radius**: Mean distance from the nuclear center to boundary contour points.
2. **Texture**: Standard deviation of gray-scale pixel intensities (chromatin distribution uniformity).
3. **Perimeter**: Total outer boundary contour length.
4. **Area**: Enclosed two-dimensional surface area within the nuclear contour.
5. **Smoothness**: Local variation in radial lengths (boundary regularity).
6. **Compactness**: $\frac{\text{Perimeter}^2}{\text{Area}} - 1.0$ (shape irregularity).
7. **Concavity**: Severity and depth of concave boundary indentations.
8. **Concave points**: Number of discrete concave indentations along the nuclear perimeter.
9. **Symmetry**: Nuclear symmetry across principal axes.
10. **Fractal dimension**: Mandelbrot coastline approximation (boundary complexity).

Each of the $10$ base features is recorded across three statistical metrics:
- **`_mean`**: Mean value across all nuclei in the biopsy sample.
- **`_se`**: Standard error across nuclei, measuring intra-tumor morphological heterogeneity.
- **`_worst`**: Mean of the three largest (most severe/atypical) nuclei in the sample.

This generates $10 \times 3 = 30$ continuous input features. The dataset also includes an `id` column (patient tracking number) and the clinical target variable `diagnosis` ($\text{B}$ vs. $\text{M}$).

---

## 3. Exploratory Data Analysis & Biological Patterns

### 3.1 Class Balance
The full dataset contains:
- **Benign ($\text{B}$)**: $357$ samples ($62.74\%$)
- **Malignant ($\text{M}$)**: $212$ samples ($37.26\%$)

The dataset displays a moderate class imbalance ($\approx 1.68:1$). This confirms that **Accuracy alone is an insufficient evaluation metric**, as a trivial model predicting all cases as benign would achieve $62.7\%$ accuracy while missing $100\%$ of life-threatening malignancies.

### 3.2 Nuclear Morphology Divergence
Kernel Density Estimation (KDE) distributions stratified by diagnosis demonstrate marked morphological divergence:
- **Nuclear Enlargement**: Malignant nuclei exhibit substantially shifted distributions toward higher values for $\text{radius}$, $\text{perimeter}$, and $\text{area}$. Malignant cells exhibit rapid uncontrolled growth, elevated genomic content, and prominent pleomorphism.
- **Contour Indentations**: Benign nuclei exhibit near-zero concavity, whereas malignant nuclei show high variance and severe indentation counts ($\text{concavity\_mean}$ and $\text{concave points\_mean}$). Invasive tumor cell membranes deform irregularly as cells lose normal contact inhibition.
- **Predictive Correlations**: Features displaying the highest Pearson correlation with the malignant target include $\text{concave points\_worst}$ ($r = 0.794$), $\text{perimeter\_worst}$ ($r = 0.783$), $\text{concave points\_mean}$ ($r = 0.777$), and $\text{radius\_worst}$ ($r = 0.776$).

---

## 4. Data Cleaning, Quality Checks & Outlier Treatment

### 4.1 Data Sanitation Actions
1. **`Unnamed: 32` Removal**: Contained $569$ missing values ($100\%$ null), generated by a trailing delimiter comma in the raw CSV. Dropped immediately.
2. **`id` Removal**: The patient identifier is an arbitrary record key. Retaining it would introduce data leakage or spurious memorization. Dropped prior to modeling.
3. **Missing & Duplicate Checks**: Verified zero missing values across all 30 diagnostic features, and zero duplicate rows.
4. **Suspicious Value Inspection**:
   - Zero negative measurements were found (all physical dimensions $> 0$).
   - Exact zeros were detected in concavity features ($13$ samples in $\text{concavity\_mean}$). Pathological verification confirms that completely round, regular nuclei lack perimeter indentations; thus, $\text{concavity} = 0$ is a valid biological measurement.

### 4.2 Outlier Investigation via IQR Rule
Applying the Interquartile Range method ($\text{IQR} = Q_3 - Q_1$, bounds $[Q_1 - 1.5\text{IQR}, Q_3 + 1.5\text{IQR}]$) identified substantial outlier counts in size and variance features:
- $\text{area\_se}$: $57$ outliers
- $\text{perimeter\_se}$: $32$ outliers
- $\text{area\_mean}$: $31$ outliers
- $\text{radius\_se}$: $28$ outliers
- $\text{area\_worst}$: $28$ outliers

#### Biological Investigation & Decision Justification
- **Are these outliers measurement errors?** No. Stratified boxplots reveal that these extreme values belong almost exclusively to the **Malignant** class. Late-stage, aggressive carcinoma cells display nuclear gigantism and extreme pleomorphism.
- **Treatment Decision**: **Retain all outliers without removal or truncation.** Deleting these records would strip the dataset of the most dangerous, high-grade cancer cases, severely impairing the model's sensitivity. Robust feature scaling via `StandardScaler` inside the pipeline handles distribution variance without corrupting pathological signals.

---

## 5. Feature Selection & Multicollinearity Remediation

### 5.1 Collinearity Analysis
Pairwise Pearson correlation analysis revealed extreme multicollinearity among size features ($r > 0.98$ for $\text{radius}$, $\text{perimeter}$, and $\text{area}$ across mean, standard error, and worst aggregations).

### 5.2 Justification Beyond Correlation Alone
- **Geometric Redundancy**: For roughly circular/ellipsoid nuclei:
  $$\text{Perimeter} \approx 2\pi r, \quad \text{Area} \approx \pi r^2$$
  Perimeter scales linearly with radius, and area scales quadratically. Including all three provides redundant spatial information in different polynomial powers.
- **Variance Inflation in Logistic Regression**: In linear models, severe multicollinearity leads to an ill-conditioned design matrix $(X^T X)$, inflating coefficient variance, causing unstable weights, and impairing interpretability.
- **Action**: Retained $\text{radius}$ (preserving primary linear scale) and removed the $6$ redundant variants:
  `['perimeter_mean', 'area_mean', 'perimeter_se', 'area_se', 'perimeter_worst', 'area_worst']`
  Retained **$24$ predictive features** for model training.

---

## 6. Preprocessing & Leakage Prevention Pipeline

### 6.1 Train/Test Partitioning
- The cleaned dataset was partitioned using an **$80/20$ stratified split** (`random_state=93`, `stratify=y`):
  - **Training Set**: $455$ samples ($285$ Benign, $170$ Malignant $\rightarrow 37.36\%$ prevalence).
  - **Held-Out Test Set**: $114$ samples ($72$ Benign, $42$ Malignant $\rightarrow 36.84\%$ prevalence).
- Cross-validation on the training set utilized a $5$-fold Stratified K-Fold strategy (`StratifiedKFold(n_splits=5, shuffle=True, random_state=93)`).

### 6.2 Data Leakage Elimination
Standardizing the entire dataset before splitting allows information regarding the test set mean and standard deviation ($\mu, \sigma$) to leak into model training. To prevent this, `StandardScaler` was placed inside a scikit-learn `Pipeline`. The scaler is fitted strictly on the training partition (or training fold during cross-validation), and merely applies the learned transform to validation and test partitions.

---

## 7. Model Architecture: Logistic Regression

Logistic Regression was selected for its high discriminative power, calibrated probability outputs, and clinical interpretability.

### 7.1 Mathematical Formulation
1. **Linear Predictor (Logit)**:
   $$z = \beta_0 + \sum_{j=1}^{p} \beta_j x_j = \boldsymbol{\beta}^T \mathbf{x} + \beta_0$$
2. **Sigmoid Probability Function**:
   $$P(Y=1|\mathbf{x}) = \sigma(z) = \frac{1}{1 + e^{-z}}$$
3. **Log-Odds (Logit Link)**:
   $$\ln\left(\frac{P(Y=1|\mathbf{x})}{1 - P(Y=1|\mathbf{x})}\right) = \boldsymbol{\beta}^T \mathbf{x} + \beta_0$$
   A unit increase in standardized feature $x_j$ multiplies the odds of malignancy by the Odds Ratio:
   $$\text{OR}_j = \exp(\beta_j)$$
4. **Classification Rule**:
   $$\hat{y} = \begin{cases} 1 \ (\text{Malignant}), & \text{if } P(Y=1|\mathbf{x}) \ge \theta \\ 0 \ (\text{Benign}), & \text{if } P(Y=1|\mathbf{x}) < \theta \end{cases}$$
   where $\theta = 0.50$ by default.

---

## 8. Baseline Model Performance & Clinical Metric Analysis

The baseline model was evaluated on the $114$ held-out test samples.

### 8.1 Performance Metrics ($\theta = 0.50$)
- **Accuracy**: $95.61\%$
- **Precision**: $97.44\%$
- **Recall (Sensitivity)**: $90.48\%$
- **F1-Score**: $93.83\%$
- **ROC-AUC**: $0.9931$
- **Confusion Matrix**: $\text{TN} = 71, \ \text{FP} = 1, \ \text{FN} = 4, \ \text{TP} = 38$

### 8.2 Asymmetric Clinical Costs: False Negatives vs. False Positives
In diagnostic oncology, error types have fundamentally asymmetric outcomes:
1. **False Positive ($\text{FP} = 1$)**: A benign tumor is flagged as malignant. The patient experiences psychological anxiety and undergoes confirmatory imaging or biopsy. While emotionally stressful and resource-consuming, **it is non-fatal**.
2. **False Negative ($\text{FN} = 4$)**: A patient with an invasive carcinoma is falsely diagnosed as benign. The patient is discharged without treatment. Over months, the malignant clone metastasizes to lymph nodes, lungs, liver, or bone, drastically reducing 5-year survival rates and potentially resulting in preventable patient death.

> **Clinical Verdict**: **Recall (Sensitivity) is the primary clinical metric.** A model missing $4$ out of $42$ cancer patients ($9.5\%$ missed cancers) requires threshold optimization before any clinical deployment.

---

## 9. Decision Threshold Optimization

Using out-of-fold cross-validation predictions on the training set (`cross_val_predict`), thresholds from $\theta = 0.10$ to $\theta = 0.80$ were systematically evaluated.

```
Cross-Validated Precision-Recall Trade-off (Training Folds):
- Threshold 0.50 -> Precision: 0.988, Recall: 0.935, F1: 0.961 | FN: 11, FP: 2
- Threshold 0.35 -> Precision: 0.953, Recall: 0.953, F1: 0.953 | FN:  8, FP: 7
- Threshold 0.20 -> Precision: 0.896, Recall: 0.965, F1: 0.929 | FN:  6, FP: 19
- Threshold 0.15 -> Precision: 0.872, Recall: 0.976, F1: 0.921 | FN:  4, FP: 25
```

### 9.1 Held-Out Test Set Performance at Calibrated Thresholds
- **Optimal Clinical Balance ($\theta = 0.35$)**:
  - **Accuracy**: **$96.49\%$** ($+0.88\%$ over baseline)
  - **Recall**: **$95.24\%$** (False Negatives cut from $4$ down to $2$)
  - **Precision**: **$95.24\%$** (only $2$ False Positives)
  - **F1-Score**: **$95.24\%$** ($+1.41\%$ over baseline)
  - **Confusion Matrix**: $\text{TN} = 70, \ \text{FP} = 2, \ \text{FN} = 2, \ \text{TP} = 40$
- **High-Sensitivity Screening Clinic ($\theta = 0.15$)**:
  - **Recall**: **$97.62\%$** (Only **$1$ False Negative** out of $42$ cancer cases)
  - **Precision**: $87.23\%$ ($\text{FP} = 6$)
  - **Accuracy**: $93.86\%$

Lowering $\theta$ from $0.50$ to $0.35$ simultaneously improves Accuracy, Recall, and F1-score while halving missed cancer cases.

---

## 10. Model Persistence & Verification

The trained pipeline was persisted to disk using `joblib` (`breast_cancer_logreg_pipeline.joblib`), reloaded into a fresh session, and tested against sample test inputs. The reloaded pipeline reproduced identical predictions ($[0, 0, 1, 1, 0]$) and probability scores, verifying deployment stability and integrity.

---

## 11. Final Challenge: Model Improvement & Benchmarking

### 11.1 Hyperparameter Tuning Insights
Systematic 5-fold cross-validation grid search was conducted over regularization strength $C \in [0.05, 10.0]$, solver types (`lbfgs`, `liblinear`), and class weighting schemes (`None`, `balanced`).
- *Diagnostic Finding*: When tuning strictly for Recall on small folds, excessive regularization ($C = 0.01$) over-shrinks coefficients, resulting in test underfitting. Tuning for F1-score with $C=0.05$ achieved balanced cross-validated performance ($\text{CV F1} = 0.9671$).

### 11.2 Benchmark: Random Forest Classifier
A non-linear ensemble (`RandomForestClassifier`, $100$ estimators, max depth $6$) was trained on the identical pipeline:
- **Accuracy**: $92.98\%$
- **Precision**: $90.48\%$
- **Recall**: $90.48\%$ ($\text{FN} = 4, \ \text{FP} = 4$)
- **ROC-AUC**: $0.9747$

The linear Logistic Regression pipeline outperformed Random Forest across all test metrics, demonstrating that standardized cytologic features exhibit predominantly linear log-odds separation.

---

## 12. Final Model Evaluation Summary Table

| Model Configuration | Threshold ($\theta$) | Accuracy | Precision | Recall (Sensitivity) | F1-Score | ROC-AUC | True Negatives (TN) | False Positives (FP) | False Negatives (FN) | True Positives (TP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Logistic Regression** | $0.50$ | $0.9561$ | $0.9744$ | $0.9048$ | $0.9383$ | $0.9931$ | $71$ | $1$ | **$4$** | $38$ |
| **Threshold-Optimized LogReg (Recommended)** | **$0.35$** | **$0.9649$** | **$0.9524$** | **$0.9524$** | **$0.9524$** | **$0.9931$** | $70$ | $2$ | **$2$** | $40$ |
| **High-Sensitivity Screening LogReg** | $0.15$ | $0.9386$ | $0.8723$ | **$0.9762$** | $0.9213$ | $0.9931$ | $66$ | $6$ | **$1$** | $41$ |
| **Tuned Logistic Regression ($C=0.05$)** | $0.50$ | $0.9561$ | $1.0000$ | $0.8810$ | $0.9367$ | $0.9931$ | $72$ | $0$ | **$5$** | $37$ |
| **Tuned Logistic Regression ($C=0.05$)** | $0.35$ | $0.9561$ | $0.9302$ | $0.9524$ | $0.9412$ | $0.9931$ | $69$ | $3$ | **$2$** | $40$ |
| **Random Forest Ensemble** | $0.50$ | $0.9298$ | $0.9048$ | $0.9048$ | $0.9048$ | $0.9747$ | $68$ | $4$ | **$4$** | $38$ |

---

## 13. Feature Importance & Clinical Interpretability

Because inputs were standardized via `StandardScaler`, the magnitude of each coefficient reflects its relative diagnostic contribution.

| Feature Name | Standardized Coefficient ($\beta$) | Odds Ratio ($\text{OR} = e^\beta$) | Pathological Interpretation |
| :--- | :---: | :---: | :--- |
| **`radius_worst`** | $+1.1578$ | **$3.18$** | A $1\sigma$ increase in worst nuclear radius more than triples the odds of malignancy. Nuclear gigantism is a primary histological hallmark of malignancy. |
| **`concave points_mean`** | $+0.8624$ | **$2.37$** | Boundary indentations indicate irregular, non-cohesive cell membranes characteristic of invasive carcinoma. |
| **`texture_worst`** | $+0.8384$ | **$2.31$** | Chromatin clumping and hyperchromatic nuclei cause high pixel intensity variance. |
| **`radius_se`** | $+0.6547$ | **$1.92$** | Greater variance in cell size (anisokaryosis) strongly reflects malignant heterogeneity. |
| **`compactness_worst`** | $+0.5982$ | **$1.82$** | Complex, irregular nuclear shapes correlate with malignant dysplasia. |
| **`symmetry_worst`** | $+0.4891$ | **$1.63$** | Loss of nuclear symmetry reflects cytoskeletal breakdown in cancer cells. |

---

## 14. Key Conclusions & Project Recommendations

1. **Optimal Model Selection**: The **Threshold-Optimized Logistic Regression ($\theta = 0.35$)** is the superior clinical model. It simultaneously maximizes diagnostic accuracy ($96.49\%$), sensitivity ($95.24\%$), and F1-score ($95.24\%$), while cutting missed cancers in half.
2. **Methodological Rigor**: By eliminating 6 collinear size features and keeping scaling encapsulated within a pipeline, the model achieves state-of-the-art discrimination ($\text{AUC} = 0.9931$) without data leakage.
3. **Clinical Recommendation**: For population-level triage screening where any missed cancer is fatal, setting $\theta = 0.15$ achieves $97.62\%$ sensitivity (only $1$ missed cancer out of $42$). For balanced secondary diagnostic evaluation, $\theta = 0.35$ provides the ideal trade-off.

---
### Important Medical Disclaimer
*This machine learning system was developed strictly for academic and educational evaluation in the IEEE EMBS AI Track. It is not approved by regulatory medical agencies (e.g., FDA, CE-IVD) and must never be utilized as a substitute for certified pathologist review, medical decision-making, or clinical diagnosis.*
