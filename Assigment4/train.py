"""Train the assignment model on the original dataset and save real metrics."""
from pathlib import Path
import json
import os
import platform
import time
import torch
import ultralytics
from ultralytics import YOLO
from ppe_helpers import prepare_data, inspect_data, ground_truth, validation_summary

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("MLEARN_DATA", "/home/abdo/Projects/mlearn/data"))
root, config = prepare_data(DATA, HERE)
info = inspect_data(root)
(HERE / "dataset_summary.json").write_text(json.dumps(info, indent=2))
ground_truth(root, HERE / "examples" / "ground_truth")
env = dict(python=platform.python_version(), torch=torch.__version__,
           ultralytics=ultralytics.__version__, cuda=torch.cuda.is_available(),
           gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
(HERE / "environment.json").write_text(json.dumps(env, indent=2))
settings = dict(epochs=20, imgsz=512, batch=8, device=0 if torch.cuda.is_available() else "cpu",
                workers=2, seed=42, deterministic=True, optimizer="AdamW", lr0=0.001,
                close_mosaic=5, amp=False, patience=20, plots=True, verbose=False)
(HERE / "training_settings.json").write_text(json.dumps(settings, indent=2))
model = YOLO(str(HERE / "yolov8n.pt"))
def progress(trainer):
    with (HERE / "training_progress.txt").open("a") as f:
        f.write(f"Epoch {trainer.epoch + 1}/{trainer.epochs} finished at {time.ctime()}\n")
model.add_callback("on_fit_epoch_end", progress)
model.train(data=str(config), project=str(HERE / "runs"), name="ppe_yolov8n",
            exist_ok=True, **settings)
best = YOLO(str(HERE / "runs/ppe_yolov8n/weights/best.pt"))
metrics = best.val(data=str(config), imgsz=512, batch=8, device=settings["device"],
                   workers=2, project=str(HERE / "runs"), name="validation", exist_ok=True, plots=True)
summary = validation_summary(metrics, best.names)
(HERE / "validation_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2), flush=True)
