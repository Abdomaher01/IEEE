"""Small utilities used by the assignment notebook and local workflow."""
from pathlib import Path
import json
import os
import random
import shutil
import subprocess
import zipfile
import yaml
from PIL import Image, ImageDraw, ImageFont

NAMES = ["helmet", "gloves", "vest", "boots", "goggles", "Person",
         "no_helmet", "no_goggle", "no_gloves", "no_boots", "forklift", "no_vest"]
DATA_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip"
COLORS = ["#e74c3c", "#2980b9", "#16a085", "#d35400", "#8e44ad", "#27ae60",
          "#c0392b", "#e67e22", "#3498db", "#9b59b6", "#34495e", "#f39c12"]

def prepare_data(data_root, output_dir):
    data_root, output_dir = Path(data_root), Path(output_dir)
    data_root.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    root = data_root / "construction-ppe"
    if not root.exists():
        archive = data_root / "construction-ppe.zip"
        if not archive.exists():
            subprocess.run(["curl", "-Lf", "--retry", "3", DATA_URL, "-o", str(archive)], check=True)
        with zipfile.ZipFile(archive) as z:
            z.extractall(data_root)
    # Locate the image directory instead of assuming the archive layout.
    candidates = [p.parent.parent for p in root.rglob("train") if p.is_dir() and p.parent.name == "images"]
    if not candidates:
        raise FileNotFoundError(f"No images/train directory under {root}")
    root = candidates[0]
    source_yamls = list(root.rglob("*.yaml")) + list(root.rglob("*.yml"))
    if source_yamls:
        source = yaml.safe_load(source_yamls[0].read_text())
        names = source.get("names")
        actual = [names[i] for i in range(len(names))] if isinstance(names, dict) else names
        if actual and actual != NAMES:
            raise ValueError(f"Unexpected class order: {actual}")
    config = dict(path=str(root.resolve()), train="images/train", val="images/val", names=dict(enumerate(NAMES)))
    for split in ("train", "val"):
        if not (root / "images" / split).is_dir() or not (root / "labels" / split).is_dir():
            raise FileNotFoundError(f"Missing images or labels for {split}")
    (output_dir / "construction_ppe.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    return root, output_dir / "construction_ppe.yaml"

def image_files(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})

def inspect_data(root):
    root = Path(root)
    counts, instances = {}, {}
    for split in ("train", "val"):
        imgs = image_files(root / "images" / split)
        counts[split] = len(imgs)
        hist = [0] * len(NAMES)
        for p in (root / "labels" / split).glob("*.txt"):
            for line in p.read_text().splitlines():
                if line.strip():
                    fields = line.split()
                    if len(fields) != 5:
                        raise ValueError(f"Invalid annotation in {p}")
                    hist[int(fields[0])] += 1
        instances[split] = dict(zip(NAMES, hist))
    return dict(images=counts, instances=instances, names=NAMES)

def font_at(size):
    for path in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()

def ground_truth(root, output_dir, count=3):
    root, output_dir = Path(root), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    imgs = image_files(root / "images" / "train")
    # Prefer readable examples with several different classes.
    candidates = []
    for p in imgs:
        label = root / "labels" / "train" / (p.stem + ".txt")
        rows = [line.split() for line in label.read_text().splitlines() if line.strip()]
        if 4 <= len(rows) <= 10:
            candidates.append((p, {int(row[0]) for row in rows}))
    selected, covered = [], set()
    while candidates and len(selected) < count:
        p, classes = max(candidates, key=lambda item: (len(item[1] - covered), len(item[1])))
        selected.append(p)
        covered.update(classes)
        candidates = [item for item in candidates if item[0] != p]
    outputs = []
    for j, p in enumerate(selected, 1):
        im = Image.open(p).convert("RGB")
        draw = ImageDraw.Draw(im)
        w, h = im.size
        size = max(12, round(max(w, h) / 55))
        font = font_at(size)
        label = root / "labels" / "train" / (p.stem + ".txt")
        for line in label.read_text().splitlines():
            if not line.strip():
                continue
            c, x, y, bw, bh = map(float, line.split())
            c = int(c)
            if not all(0 <= v <= 1 for v in (x, y, bw, bh)) or not 0 <= c < len(NAMES):
                raise ValueError(f"Invalid box in {label}")
            box = ((x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h)
            color = COLORS[c]
            draw.rectangle(box, outline=color, width=max(2, size//6))
            text = NAMES[c]
            bounds = draw.textbbox((0, 0), text, font=font)
            tw, th = bounds[2]+4, bounds[3]+3
            tx, ty = max(0, box[0]), max(0, box[1]-th)
            draw.rectangle((tx, ty, tx+tw, ty+th), fill=color)
            draw.text((tx+2, ty), text, font=font, fill="white")
        dest = output_dir / f"ground_truth_{j:02d}.jpg"
        im.save(dest, quality=90)
        outputs.append(dest)
    return outputs

def validation_summary(metrics, names):
    box = metrics.box
    per_class = {}
    for index, class_id in enumerate(box.ap_class_index):
        cid = int(class_id)
        per_class[names[cid]] = dict(precision=float(box.p[index]), recall=float(box.r[index]),
                                   map50=float(box.ap50[index]), map50_95=float(box.ap[index]))
    return dict(precision=float(box.mp), recall=float(box.mr), map50=float(box.map50),
                map50_95=float(box.map), per_class=per_class)

def predict_external(model, data_root, output_dir):
    source = Path(data_root) / "ppe_external"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((source / "sources.json").read_text())
    results = []
    for item in manifest:
        path = source / item["file"]
        pred = model.predict(str(path), imgsz=512, conf=0.25, device=0 if __import__("torch").cuda.is_available() else "cpu", verbose=False)[0]
        dest = output_dir / (path.stem + "_prediction.jpg")
        # Ultralytics plot returns a BGR array.
        Image.fromarray(pred.plot()[:, :, ::-1]).save(dest, quality=92)
        boxes = []
        for b in pred.boxes:
            cid = int(b.cls.item())
            boxes.append(dict(name=pred.names[cid], confidence=round(float(b.conf.item()), 3),
                              xyxy=[round(float(v), 1) for v in b.xyxy[0].tolist()]))
        results.append(dict(**item, prediction=dest.name, detections=boxes))
    (output_dir / "external_results.json").write_text(json.dumps(results, indent=2))
    return results
