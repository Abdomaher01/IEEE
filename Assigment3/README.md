# NoduleMNIST3D: educational 3D CNN project

This project implements the IEEE EMBS CUSB Session 3 assignment using MedMNIST's NoduleMNIST3D dataset. The assignment PDF specifies binary classification of 28×28×28 grayscale chest CT nodule volumes: benign (0) versus malignant (1), with official splits of 1,158 train, 165 validation and 310 test samples. The archive and generated model/results files are stored in `/home/abdo/Projects/mlearn/data/Assigment3`. If the archive is absent, the loader downloads it to the shared data directory.

Dataset information and official download: [MedMNIST NoduleMNIST3D](https://medmnist.com/v2) (source archive linked by MedMNIST on [Zenodo](https://zenodo.org/records/10519652)). The official metadata maps benign/malignant binary classes to malignancy grades 1/2 and 4/5, omitting grade 3, and describes center-cropped 1 mm-spaced volumes. The archive is licensed CC BY 4.0.

## Learning path

1. `notebooks/00_complete_walkthrough.ipynb` explains dataset integrity and visualization, preprocessing, 3D convolution and tensor shapes, residual learning, two training experiments, threshold selection, metrics, error analysis and inference.
2. `src/` contains the reusable implementation. Read `preprocessing.py` and `model.py` before running the trainer.
3. `REPORT.md` records the methodology, design rationale and measured training/evaluation results.

## Setup

Use Python 3.10 or newer. From this directory:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The official MedMNIST archive is downloaded to `/home/abdo/Projects/mlearn/data/Assigment3/raw` on first run. Internet access is needed for this first download. Do not redistribute the downloaded data; review the dataset's CC BY 4.0 terms and source attribution.

## Run the project

Run commands from `Assigment3`:

```bash
python -m notebook notebooks/00_complete_walkthrough.ipynb
```

To train both required experiments (baseline BCE and positive-class weighted BCE):

```bash
python src/explore.py
python src/train.py --epochs 20 --patience 5 --batch-size 16 --learning-rate 0.001 --threads 4 --workers 2
```

The trainer uses the training and validation splits only, saves each experiment's best validation ROC-AUC checkpoint and selects the stronger experiment by validation ROC-AUC. Training may take several minutes on CPU; CUDA is used automatically when available. For a quick smoke run, use `--epochs 2 --patience 2` (this is not a meaningful final experiment).

After training, choose a threshold using validation balanced accuracy and evaluate the selected model once on the official test set:

```bash
python src/evaluate.py
```

Outputs include `../../data/Assigment3/models/best_model.pt`, `../../data/Assigment3/models/inference_config.json`, experiment histories, `../../data/Assigment3/results/test_metrics.json`, `../../data/Assigment3/results/validation_thresholds.csv` and `../../data/Assigment3/results/test_evaluation.png`.

For inference, save one volume as a NumPy `.npy` file with shape `(28,28,28)` or `(28,28,28,1)` and run:

```bash
python src/predict.py path/to/volume.npy
```

## Key implementation decisions

- Keep the official split boundaries; never select a model or threshold using test labels.
- Convert intensities to float32 in `[0,1]` with `x/255`; reorder to PyTorch's `N,C,D,H,W` layout.
- Use a modest Conv3D network with BatchNorm, max pooling, dropout, adaptive average pooling and a residual block.
- Produce a single raw logit and train with `BCEWithLogitsLoss`, which is numerically stable and avoids a redundant sigmoid in the training graph.
- Compare unweighted BCE with `pos_weight = N_negative/N_positive`. Report sensitivity, specificity, balanced accuracy, ROC-AUC and PR-AUC in addition to accuracy.
- Cache tensors in memory and use two persistent DataLoader workers with two prefetched batches. Apply conservative in-plane flips and low-amplitude intensity/noise augmentation to training reads only. Inspect anatomy before carrying these transforms to another CT dataset.

## Medical use notice

This is an educational benchmark implementation, not a clinically validated diagnostic system. A prediction must not be used to make medical decisions. Benchmark volumes are small standardized patches and do not represent the full clinical CT workflow.
