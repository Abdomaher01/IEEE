"""Build the assignment notebook. Run execute_notebook.py to capture outputs."""
from pathlib import Path
import nbformat as nb
import textwrap
import json

HERE = Path(__file__).resolve().parent
n = nb.v4.new_notebook()
cells = []
def md(s):
    cells.append(nb.v4.new_markdown_cell(s.strip()))
def code(s):
    cells.append(nb.v4.new_code_cell(s.strip()))

md("""
# Construction-site PPE detection with YOLOv8n

Assignment 4 · Educational object detection prototype

## 1. Problem
The model locates people, protective equipment, forklifts and visible regions where required equipment may be missing. A safety officer could review a flagged uncovered head and check whether a worker near moving equipment is wearing a high-visibility vest. Predictions guide review and cannot establish site compliance on their own.
""")
md("""
## 2. Environment
In Colab, choose Runtime → Change runtime type → GPU. The installation cell runs only in Colab. The output below records the environment used for this run.
""")
code("""
import os, sys, platform, json, subprocess
from pathlib import Path
try:
    import google.colab
    IN_COLAB = True
except ImportError:
    IN_COLAB = False
if IN_COLAB:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q',
                           'ultralytics==8.3.200', 'matplotlib', 'pillow', 'pyyaml'])
import torch, ultralytics, yaml
from PIL import Image
from IPython.display import display, Markdown
print('Python:', platform.python_version())
print('PyTorch:', torch.__version__, '| Ultralytics:', ultralytics.__version__)
print('CUDA available:', torch.cuda.is_available())
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
""")
md("""
## 3. Download and inspect
The local run stores downloads in `mlearn/data`. Colab uses `/content/data`. The archive is extracted only when the dataset is absent. The code verifies the original class order and writes a configuration with resolved paths.
""")
code("""
LOCAL = Path('/home/abdo/Projects/mlearn')
DATA = Path(os.environ.get('MLEARN_DATA', str(LOCAL / 'data') if LOCAL.exists() else '/content/data'))
OUT = Path('/content/Assigment4') if IN_COLAB else Path.cwd()
OUT.mkdir(parents=True, exist_ok=True)
os.environ['MLEARN_DATA'] = str(DATA)
print('Data:', DATA, '| Outputs:', OUT)
""")
md("The following helpers validate paths, count labels and draw boxes. They are included here so the notebook can run independently.")
code((HERE / "ppe_helpers.py").read_text())
code("""
root, config = prepare_data(DATA, OUT)
info = inspect_data(root)
print('Dataset root:', root)
print('Top-level entries:', sorted(p.name for p in root.iterdir()))
print('Image counts:', info['images'])
print('Configuration')
print(config.read_text())
""")
md("""
## 4. Ground truth
Each label row contains `class_id x_center y_center width height`. The four coordinates are fractions of image width or height, allowing the same annotation to scale with the image. The examples below use the original training labels.
""")
code("""
def show_image(path, max_width=720):
    im = Image.open(path).convert('RGB')
    im.thumbnail((max_width, 550))
    display(im)
gt = ground_truth(root, OUT / 'examples' / 'ground_truth')
for p in gt:
    print(p.name)
    show_image(p)
""")
md("""
## 5. Prepare data
Training images update the model weights. Validation images estimate performance during development and help select the best checkpoint. There is no separate test split. Ultralytics resizes and letterboxes images, scales pixel values to 0–1, and applies training augmentations such as flips, color changes and mosaic. Geometric transformations must also transform and clip boxes so labels still match the objects. The original class IDs are retained.
""")
md("""
## 6. Fine-tune YOLOv8n
Start from general COCO-pretrained YOLOv8n weights. A batch of 8 and 512-pixel input limit memory use on the 4 GB GPU. Train for 20 epochs with AdamW and a fixed seed. Automatic mixed precision is disabled for a simpler, consistent run. Set `RETRAIN=True` to repeat training when a checkpoint already exists.
""")
code("""
from ultralytics import YOLO
RETRAIN = False
device = 0 if torch.cuda.is_available() else 'cpu'
settings = dict(epochs=20, imgsz=512, batch=8, device=device, workers=2,
                seed=42, deterministic=True, optimizer='AdamW', lr0=0.001,
                close_mosaic=5, amp=False, patience=20, plots=True, verbose=False)
best_path = OUT / 'runs' / 'ppe_yolov8n' / 'weights' / 'best.pt'
print('Training settings:', settings)
if RETRAIN or not best_path.exists():
    model = YOLO('yolov8n.pt')
    model.train(data=str(config), project=str(OUT / 'runs'),
                name='ppe_yolov8n', exist_ok=True, **settings)
else:
    print('Using the checkpoint trained for this assignment:', best_path)
""")
md("""
## 7. Validation
Precision is the fraction of predictions that match a labeled object. Recall is the fraction of labeled objects found. Average precision summarizes the precision–recall curve. mAP@50 averages AP across classes at IoU 0.50, and mAP@50–95 averages across IoU thresholds from 0.50 to 0.95. Higher IoU requires tighter boxes.
""")
code("""
best = YOLO(str(best_path))
metrics = best.val(data=str(config), imgsz=512, batch=8, device=device, workers=2,
                   project=str(OUT / 'runs'), name='validation', exist_ok=True, plots=True)
summary = validation_summary(metrics, best.names)
print(json.dumps(summary, indent=2))
(OUT / 'validation_summary.json').write_text(json.dumps(summary, indent=2))
""")
code("""
for p in [OUT / 'runs/ppe_yolov8n/results.png',
          OUT / 'runs/validation/confusion_matrix.png']:
    if p.exists():
        print(p.name)
        show_image(p, 900)
""")
md("""
The confusion matrix compares predicted and annotated classes. The background row and column capture unmatched predictions and missed objects. The training plot shows losses and validation metrics across epochs. Class-level values above help identify the strongest and weakest categories with available annotations.
""")
md("""
## 8. External qualitative examples
These five photographs come from Wikimedia Commons and are independent of the assigned archive. Their licenses and authors are listed below. They provide qualitative examples and no formal test score.
""")
code("if not (DATA / 'ppe_external' / 'sources.json').exists():\n" +
     textwrap.indent((HERE / "fetch_external.py").read_text(), "    "))
code("""
external = predict_external(best, DATA, OUT / 'examples' / 'external')
for item in external:
    print(item['file'], '|', item['author'], '|', item['license'])
    print(item['source'])
    print('Original')
    show_image(DATA / 'ppe_external' / item['file'])
    print('Prediction')
    show_image(OUT / 'examples' / 'external' / item['prediction'])
""")
if (HERE / "error_notes.json").exists():
    notes = json.loads((HERE / "error_notes.json").read_text())
    md("### Observed errors\n" + "\n".join(f"{i+1}. {s}" for i, s in enumerate(notes)))
md("""
## 9. Safety interpretation and limitations
Review a `no_helmet`, `no_goggle`, `no_gloves`, `no_boots` or `no_vest` box against the visible body region and site requirements. Occlusion, small objects, unusual viewpoints and lighting can cause misses or false alarms. An absent equipment prediction alone does not prove missing PPE. A qualified person should inspect the scene before taking action.
""")
md("""
## 10. Architecture
The backbone extracts progressively richer image features. C2f combines features through split and bottleneck paths. SPPF pools features at several receptive fields to add context efficiently. The neck combines high-resolution detail with deeper semantic features. The detection head predicts class scores and box locations at multiple scales. Fine-scale features help with small helmets and gloves, while coarse features help with larger people and forklifts.
""")
md("""
## Conclusion and references
The model provides a starting point for locating PPE in visible scenes. Small or obscured items remain difficult, and independent photographs can differ substantially from the training distribution. A useful next step is collecting more varied, independently annotated site images.

- [Ultralytics Construction-PPE dataset](https://docs.ultralytics.com/datasets/detect/construction-ppe/) — Ultralytics team, CC BY 4.0. Boxes are overlaid for display.
- [YOLOv8 model documentation](https://docs.ultralytics.com/models/yolov8/)
- External photograph credits and licenses appear with each example above and in `sources.json` in the external data folder.
""")
n.cells = cells
n.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
              "language_info": {"name": "python"}}
nb.write(n, HERE / "Assignment4_YOLOv8_PPE.ipynb")
