from pathlib import Path
import os
from ultralytics import YOLO
from ppe_helpers import predict_external

here = Path(__file__).resolve().parent
data = Path(os.environ.get("MLEARN_DATA", "/home/abdo/Projects/mlearn/data"))
model = YOLO(str(here / "runs/ppe_yolov8n/weights/best.pt"))
results = predict_external(model, data, here / "examples/external")
for item in results:
    print(item["file"], [(b["name"], b["confidence"]) for b in item["detections"]])
