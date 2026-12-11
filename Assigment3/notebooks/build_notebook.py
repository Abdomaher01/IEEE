"""Create the single, staged assignment walkthrough notebook using only stdlib JSON."""
import json
from pathlib import Path

cells = []
def md(text): cells.append({"cell_type":"markdown","metadata":{},"source":text.splitlines(True)})
def code(text): cells.append({"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":text.splitlines(True)})

md("""# 3D CT Nodule Classification with a Residual CNN

This notebook follows the assignment PDF: NoduleMNIST3D, official train/validation/test splits, binary benign (0) versus malignant (1), and a 3D CNN. The notebook is a guided lesson, not a clinical tool. Run it from the `Assigment3` directory after installing `requirements.txt`.

**Learning route:** inspect and visualize the data; normalize and batch it; calculate CNN shapes; train baseline and class-weighted experiments; choose a threshold on validation data; evaluate once on test data; inspect errors and features; save and reload the model.

The assignment specifies 1,158 / 165 / 310 records. Counts by class and measured image statistics below are computed from the downloaded archive, not inferred from the split totals.""")
md("""## 1. Dataset and task

A CT scan samples X-ray attenuation through a 3D body. This benchmark stores small grayscale voxel cubes around lung nodules. One voxel is a scalar intensity, unlike an RGB photograph's three color channels. The official array is typically `(N, 28, 28, 28)`; PyTorch Conv3D expects `(N, C, D, H, W)`, so we insert the channel axis to get `(N, 1, 28, 28, 28)`.

Class 0 is benign and class 1 malignant. This is **binary classification**. Train weights on training data; use validation for early stopping, experiment selection and threshold choice; reserve test for the final, independent estimate. Keeping the official split preserves the benchmark design. These are cropped, downsampled benchmark volumes, not raw diagnostic CT studies.""")
code("""from pathlib import Path
import os
import sys
PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / 'src').is_dir():
    PROJECT_ROOT = PROJECT_ROOT.parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from torch.utils.data import DataLoader
from medmnist import INFO
from dataset import load_splits
from preprocessing import prepare_volumes, prepare_labels, PREPROCESSING_CONFIG
from model import NoduleCNN3D, trainable_parameter_count

raw, info = load_splits()
print(info)
for split, ds in raw.items():
    print(split, 'images:', ds.imgs.shape, ds.imgs.dtype,
          'labels:', ds.labels.shape, ds.labels.dtype)
""")
md("""### Class counts, integrity, and duplicate checks

`bincount` gives the class frequencies; percentages use each split's own sample count. We check numeric finiteness, label values, and exact duplicate volumes within and across splits. Exact duplicates across splits would be a leakage warning; a clean result does not rule out patient overlap because patient identifiers are not supplied in these arrays.""")
code("""class_names = {0: 'Benign', 1: 'Malignant'}
summary = []
for split, ds in raw.items():
    y = np.asarray(ds.labels).reshape(-1).astype(int)
    counts = np.bincount(y, minlength=2)
    summary.append({'split': split, 'n': len(y), 'benign': counts[0],
                    'malignant': counts[1], 'benign_%': 100*counts[0]/len(y),
                    'malignant_%': 100*counts[1]/len(y), 'image_shape': str(ds.imgs.shape),
                    'dtype': str(ds.imgs.dtype), 'finite': bool(np.isfinite(ds.imgs).all()),
                    'intensity_min': int(ds.imgs.min()), 'intensity_max': int(ds.imgs.max())})
display(pd.DataFrame(summary))
for split, ds in raw.items():
    print(split, 'unique labels:', np.unique(ds.labels), 'exact duplicate volumes:',
          len(ds.imgs) - len(np.unique(ds.imgs.reshape(len(ds.imgs), -1), axis=0)))
fingerprints = {split: {volume.tobytes() for volume in ds.imgs} for split, ds in raw.items()}
print('cross-split exact duplicates:', {f'{a}_vs_{b}': len(fingerprints[a] & fingerprints[b])
      for a,b in (('train','val'),('train','test'),('val','test'))})
""")
md("""### View a volume in three orthogonal planes

A 3D array can be inspected as axial, coronal and sagittal slices. Because downsampled benchmark volumes may not preserve the original CT orientation metadata, these are array planes for learning, not radiologist-grade anatomical views. Pixel values are grayscale intensities.""")
code("""ds = raw['train']
y = np.asarray(ds.labels).reshape(-1).astype(int)
fig, axes = plt.subplots(2, 3, figsize=(9, 6))
for row, label in enumerate((0, 1)):
    i = int(np.flatnonzero(y == label)[0])
    volume = ds.imgs[i]
    if volume.ndim == 4: volume = volume[..., 0]
    mid = 14
    for ax, image, plane in zip(axes[row], (volume[mid,:,:], volume[:,mid,:], volume[:,:,mid]),
                                ('Axial', 'Coronal', 'Sagittal')):
        ax.imshow(image, cmap='gray'); ax.set_title(f'{class_names[label]}: {plane}'); ax.axis('off')
plt.tight_layout()
""")
md("""### Why EDA matters here

Small class counts, imbalance, duplicates and corrupted values can dominate results. A model can appear successful by favoring the majority class, or appear to generalize because nearly identical patches crossed a split. Always report sensitivity and specificity alongside accuracy. Check class distribution before deciding whether weighting is useful.""")
code("""class_counts = pd.DataFrame(summary).set_index('split')[['benign', 'malignant']]
class_counts.plot(kind='bar', figsize=(7,4), rot=0, title='Class counts by official split')
plt.ylabel('Number of volumes'); plt.tight_layout()
""")
md("""**Checkpoint - dataset and EDA**

Before moving on, answer: What is one sample's shape and dtype? Which label is positive? How much does the malignant fraction vary by split? What does an exact duplicate check establish, and what patient-level leakage risk remains unobservable? Common mistakes include treating depth as an ordinary color channel, combining the official splits, or reading 0/255 intensities as calibrated Hounsfield units.""")
md("""## 2. Preprocessing and the data pipeline

The archive uses unsigned 8-bit values. We map each intensity `x` to `x/255`, a linear scaling into `[0,1]`; this keeps input magnitudes controlled and makes optimization less sensitive to raw scale. This is not z-score normalization and does not mean values represent calibrated Hounsfield units. We add the channel axis and reorder dimensions for Conv3D.

Batching bounds memory and gives stochastic gradient updates. The small standardized set fits in memory, so tensors are cached in RAM. The PyTorch `DataLoader` uses two workers and `prefetch_factor=2`, so worker processes prepare the next two batches while the current batch is computed; `persistent_workers` avoids restarting them each epoch. Training alone receives conservative in-plane flips and mild bounded intensity/noise changes. Validation and test remain unaugmented. Flips are still a modeling assumption: inspect orientation and anatomy before using them on another dataset.""")
code("""x_train = prepare_volumes(raw['train'].imgs)
y_train = prepare_labels(raw['train'].labels)
x_val = prepare_volumes(raw['val'].imgs)
y_val = prepare_labels(raw['val'].labels)
x_test = prepare_volumes(raw['test'].imgs)
y_test = prepare_labels(raw['test'].labels)
print('before:', raw['train'].imgs.shape, raw['train'].imgs.dtype,
      raw['train'].imgs.min(), raw['train'].imgs.max())
print('after:', tuple(x_train.shape), x_train.dtype,
      float(x_train.min()), float(x_train.max()))
print('label shape/type:', tuple(y_train.shape), y_train.dtype)
assert torch.isfinite(x_train).all() and torch.isfinite(y_train).all()
""")
code("""fig, axes = plt.subplots(1, 2, figsize=(7,3))
axes[0].imshow(raw['train'].imgs[0,14], cmap='gray', vmin=0, vmax=255)
axes[0].set_title('Original uint8: [0,255]')
axes[1].imshow(x_train[0,0,14], cmap='gray', vmin=0, vmax=1)
axes[1].set_title('Normalized float32: [0,1]')
for ax in axes: ax.axis('off')
plt.tight_layout()
""")
code("""from train import TrainingVolumes
augmented_example, _ = TrainingVolumes(x_train[:1], y_train[:1], augment=True)[0]
fig, axes = plt.subplots(1, 2, figsize=(7,3))
axes[0].imshow(x_train[0,0,14], cmap='gray', vmin=0, vmax=1); axes[0].set_title('Original axial slice')
axes[1].imshow(augmented_example[0,14], cmap='gray', vmin=0, vmax=1); axes[1].set_title('One augmented view')
for ax in axes: ax.axis('off')
plt.tight_layout()
""")
md("""**Checkpoint - preprocessing**

Can you explain why a 3D batch has five dimensions in PyTorch? What range results from dividing an 8-bit value by 255? Which loader enables augmentation? A common mistake is to augment validation/test examples or to normalize using statistics calculated from the test split.""")
md("""## 3. How a 3D CNN reads a volume

A convolution applies a small learned kernel over depth, height and width. In one channel, a 3D convolution is `Y[o,d,h,w] = b[o] + Σ(c,i,j,k) W[o,c,i,j,k] X[c,d+i,h+j,w+k]` (deep-learning libraries implement cross-correlation, without reversing the kernel). Stride controls movement; padding preserves border dimensions. With kernel 3, stride 1 and padding 1, the output spatial side remains 28.

ReLU is `max(0,z)`, adding nonlinearity. Max pooling takes the largest value in a local region; a 2×2×2 pool halves each spatial dimension. A feature map is the response of one learned filter. Early filters can respond to edges/intensity transitions; deeper layers combine local cues into larger patterns. These interpretations are hypotheses, not guaranteed clinical concepts.

The residual block computes `y = ReLU(F(x) + S(x))`. The shortcut allows the block to preserve its input and helps gradients flow. When channel counts differ, a 1×1×1 projection maps the shortcut to the main path's channel count. Here spatial sizes match through padding, so only channel alignment is required.

We use one raw logit `z` and `BCEWithLogitsLoss`, which combines sigmoid and binary cross entropy stably: `L = -[y log σ(z) + (1-y) log(1-σ(z))]`. At inference, `σ(z)=1/(1+e^-z)` is the malignant score. Do not append sigmoid before this loss. Batch normalization stabilizes activations; dropout randomly masks classifier activations during training to reduce co-adaptation.""")
code("""model = NoduleCNN3D()
print(model)
print('trainable parameters:', f'{trainable_parameter_count(model):,}')
with torch.no_grad():
    dummy = torch.zeros(2, 1, 28, 28, 28)
    print('input:', tuple(dummy.shape), 'output:', tuple(model(dummy).shape))
""")
md("""### Shape trace

For batch size `N`: input `(N,1,28,28,28)` → stem convolution `(N,8,28,28,28)` → pool `(N,8,14,14,14)` → residual block `(N,16,14,14,14)` → pool `(N,16,7,7,7)` → convolution `(N,32,7,7,7)` → adaptive average pool `(N,32,1,1,1)` → flatten and linear `(N,1)` → squeeze `(N,)`. Each output logit corresponds to one volume. Adaptive average pooling makes the classifier independent of the final spatial side length. The channel widths stay modest because only 1,158 training examples are available.""")
code("""from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
labels = [
    ('Input', '1 x 28^3'), ('Stem + pool', '8 x 14^3'),
    ('Residual block', '16 x 14^3'), ('Pool + Conv3D', '32 x 7^3'),
    ('Global average pool', '32 values'), ('Dropout + Linear', '1 logit')]
fig, ax = plt.subplots(figsize=(13, 2.6)); ax.set_xlim(0, 13); ax.set_ylim(0, 2.4); ax.axis('off')
for i, (title, shape) in enumerate(labels):
    x = 0.2 + i*2.12
    box = FancyBboxPatch((x, .75), 1.7, .9, boxstyle='round,pad=0.08', fc='#e9f1fb', ec='#315a82')
    ax.add_patch(box); ax.text(x+.85, 1.23, title, ha='center', va='center', fontsize=9, weight='bold')
    ax.text(x+.85, .92, shape, ha='center', va='center', fontsize=8)
    if i < len(labels)-1: ax.add_patch(FancyArrowPatch((x+1.72,1.2),(x+2.05,1.2),arrowstyle='->',mutation_scale=12))
ax.text(4.45, 2.05, 'Shortcut adds the input feature tensor to the residual block output', ha='center', fontsize=9, color='#7a3e00')
fig.tight_layout(); fig.savefig('../../data/Assigment3/results/model_architecture.png', dpi=160, bbox_inches='tight')
""")
md("""**Checkpoint - CNN architecture**

For one convolution with kernel 3, stride 1, padding 1, why does the spatial size stay unchanged? What does each logit represent? Which shortcut shape adjustment is needed when channels change? Common mistakes are adding softmax/sigmoid before `BCEWithLogitsLoss`, flattening too early, or assuming a feature map is automatically a clinically meaningful explanation.""")
md("""## 4. Training and experiments

Forward propagation computes logits; the loss compares them with labels; backpropagation applies the chain rule to calculate gradients; AdamW uses adaptive first/second moment estimates and decoupled weight decay to update parameters. The learning rate controls update size, batch size controls gradient noise, and an epoch is one pass over training samples. Early stopping monitors validation ROC-AUC and saves the best checkpoint. A plateau scheduler lowers the learning rate if validation AUC stops improving.

The required comparison is standard BCE versus positive-class weighting. `pos_weight = N_negative/N_positive` increases the cost of missing malignant examples. It can improve recall while lowering precision, so selection uses validation ROC-AUC and the eventual classification threshold is separately chosen using validation balanced accuracy. Data augmentation is applied only to training reads. No test values participate in training or model selection.""")
code("""# Reproduce both experiments. This can take several minutes on CPU.
# From this notebook, execute from the project root so ../../data/Assigment3/raw, ../../data/Assigment3/models/ and ../../data/Assigment3/results/ resolve.
from subprocess import run
if not Path('../../data/Assigment3/models/best_model.pt').exists():
    run([sys.executable, 'src/train.py', '--epochs', '20', '--patience', '5',
         '--batch-size', '16', '--learning-rate', '0.001', '--threads', '4', '--workers', '2'], check=True)
else:
    print('Found trained checkpoints. Reuse them, or remove ../../data/Assigment3/models/best_model.pt to retrain.')
""")
code("""import json
from pathlib import Path
histories = {name: json.load(open(Path('../../data/Assigment3/models') / f'{name}_history.json'))
             for name in ('baseline', 'class_weighted')}
fig, axes = plt.subplots(1, 2, figsize=(11,4))
for name, history in histories.items():
    h = pd.DataFrame(history)
    axes[0].plot(h.epoch, h.train_loss, label=f'{name} train')
    axes[0].plot(h.epoch, h.val_loss, '--', label=f'{name} val')
    axes[1].plot(h.epoch, h.val_roc_auc, label=name)
axes[0].set(title='Loss', xlabel='Epoch', ylabel='BCE loss'); axes[1].set(title='Validation ROC-AUC', xlabel='Epoch', ylabel='AUC')
for ax in axes: ax.legend(); ax.grid(alpha=.2)
plt.tight_layout()
""")
code("""experiment_summary = json.load(open('../../data/Assigment3/models/experiment_summary.json'))
comparison = pd.DataFrame([
    {'experiment': name, 'best validation ROC-AUC': result['best_val_roc_auc'],
     'epochs run': result['epochs_run'], 'positive weight': result['pos_weight']}
    for name, result in experiment_summary['experiments'].items()
])
display(comparison)
""")
md("""Read curves together: a widening train/validation gap suggests overfitting; both curves remaining poor suggests underfitting. Validation metrics vary because the validation split is small. The best checkpoint is selected by validation ROC-AUC, not by test performance.""")
md("""**Checkpoint - training**

Why does the weighted loss change the relative penalty for malignant errors? Which values determine whether an epoch improved the saved checkpoint? Why can training accuracy rise while validation ROC-AUC stagnates? Common mistakes include augmenting validation data, using the test split for early stopping, and applying sigmoid twice.""")
md("""## 5. Evaluation and threshold selection

Accuracy `(TP+TN)/N` can hide minority-class failure. Precision `TP/(TP+FP)` measures how often positive calls are correct. Sensitivity/recall `TP/(TP+FN)` measures malignant cases detected. Specificity `TN/(TN+FP)` measures benign cases correctly rejected. F1 is the harmonic mean of precision and recall. Balanced accuracy is `(sensitivity+specificity)/2`. ROC-AUC measures ranking across thresholds; average precision summarizes the precision-recall curve and is informative when positives are uncommon.

False negatives are malignant patches predicted benign; false positives are benign patches predicted malignant. Both matter clinically, but this educational benchmark has no clinical workflow or calibrated risk. Choose the threshold on validation data by maximizing balanced accuracy; tie-break toward 0.5. Only after model and threshold are fixed, report test metrics once.""")
code("""%run src/evaluate.py
""")
code("""threshold_table = pd.read_csv('../../data/Assigment3/results/validation_thresholds.csv')
display(threshold_table.sort_values('balanced_accuracy', ascending=False).head(10))
""")
code("""metrics = json.load(open('../../data/Assigment3/results/test_metrics.json'))
display(pd.Series(metrics, name='independent test result').to_frame())
""")
md("""**Checkpoint - evaluation**

Given the confusion matrix, compute sensitivity and specificity by hand. If the threshold is lowered, which errors are likely to increase? Why do ROC-AUC and a single-threshold accuracy answer different questions? Common mistakes include choosing the threshold on test labels and reporting accuracy without minority-class metrics.""")
md("""## 6. Error analysis and learned features

Review false positives and false negatives as three-plane slices, alongside score and label. A feature map shows where one convolutional channel responds; it is an internal activation, not an explanation of causality. A selected layer's response can help debug whether the model is sensitive to edges or broad intensity patterns, but does not establish clinical validity.""")
code("""from model import NoduleCNN3D
checkpoint = torch.load('../../data/Assigment3/models/best_model.pt', map_location='cpu', weights_only=False)
model = NoduleCNN3D(); model.load_state_dict(checkpoint['model_state']); model.eval()
with torch.no_grad(): scores = torch.sigmoid(model(x_test)).numpy()
y = y_test.numpy().astype(int); threshold = json.load(open('../../data/Assigment3/models/inference_config.json'))['threshold']
pred = (scores >= threshold).astype(int)
fp = np.flatnonzero((y == 0) & (pred == 1)); fn = np.flatnonzero((y == 1) & (pred == 0))
print('false positives:', len(fp), 'false negatives:', len(fn))
indices = list(fp[:2]) + list(fn[:2])
fig, axes = plt.subplots(len(indices), 3, figsize=(8, 3*len(indices)), squeeze=False)
for row, i in enumerate(indices):
    v = raw['test'].imgs[i]
    if v.ndim == 4: v = v[...,0]
    for ax, image, plane in zip(axes[row], (v[14], v[:,14,:], v[:,:,14]), ('Axial','Coronal','Sagittal')):
        ax.imshow(image, cmap='gray'); ax.axis('off')
        ax.set_title(f'{plane}; y={y[i]} p(malignant)={scores[i]:.2f}')
plt.tight_layout()
""")
code("""# Capture the residual block's output as one illustrative feature map.
activations = {}
hook = model.residual.register_forward_hook(lambda module, inputs, output: activations.setdefault('residual', output.detach()))
with torch.no_grad(): _ = model(x_test[:1])
hook.remove()
maps = activations['residual'][0]  # (channels, depth, height, width)
fig, axes = plt.subplots(2, 4, figsize=(10,5))
for ax, fmap in zip(axes.flat, maps[:8]):
    ax.imshow(fmap[7], cmap='viridis'); ax.axis('off')
plt.suptitle('First eight residual-block channels at the middle depth slice'); plt.tight_layout()
""")
md("""## 7. Save, reload, infer

The model weights, chosen validation threshold and preprocessing metadata are saved separately. Inference must apply the same `[0,1]` scaling and `N,C,D,H,W` layout. Comparing probabilities before and after reload should give matching values within floating-point tolerance. The supplied `src/predict.py` accepts a `.npy` volume shaped `(28,28,28)` or `(28,28,28,1)`.

**Limitations:** the dataset is small and heavily standardized; class imbalance and split size create uncertainty; no patient-level IDs are exposed by this benchmark interface; a 28-cube loses detail; benchmark labels do not equal a diagnosis. This model is educational and not clinically validated.""")
code("""# Reload consistency check (also performed by the training/evaluation scripts' saved artifacts).
model.eval()
with torch.no_grad(): before = torch.sigmoid(model(x_test[:8])).clone()
reloaded = NoduleCNN3D()
reloaded.load_state_dict(torch.load('../../data/Assigment3/models/best_model.pt', map_location='cpu', weights_only=False)['model_state'])
reloaded.eval()
with torch.no_grad(): after = torch.sigmoid(reloaded(x_test[:8]))
print('maximum absolute probability difference:', (before-after).abs().max().item())
""")
md("""## 8. Optional improvements after the baseline

- **Transfer learning:** initialize from a 3D model trained on a larger medical dataset. This can reduce data needs, but the source anatomy and imaging protocol may not match lung nodules.
- **Deeper residual networks:** additional residual blocks can learn richer patterns and preserve gradient flow, at higher compute and overfitting risk on this small dataset.
- **Batch normalization and dropout:** already used here. Tune them carefully; normalization can be unstable with tiny batches, while excessive dropout can underfit.
- **Learning-rate scheduling:** already used through ReduceLROnPlateau; it can refine training after progress stalls, but reacts to noisy validation scores.
- **Class weighting:** the second experiment tests it. It can increase minority recall but shift probabilities and reduce precision; compare validation curves and thresholded metrics.
- **Augmentation:** already applied conservatively to training samples. More transforms can help, but flips or rotations may alter anatomy or orientation meaning.

### Final oral-defense prompts

Explain the split policy, preprocessing equation, tensor layout, residual shortcut, loss, optimizer, model-selection criterion, threshold criterion and all test metrics. State why this model is not ready for clinical use.""")

for index, cell in enumerate(cells, start=1):
    cell["id"] = f"cell-{index:02d}"
notebook = {"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.10+"}},"nbformat":4,"nbformat_minor":5}
Path(__file__).with_name('00_complete_walkthrough.ipynb').write_text(json.dumps(notebook, indent=1), encoding='utf-8')
