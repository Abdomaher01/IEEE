"""Create a five-page report from measured outputs."""
from pathlib import Path
from io import BytesIO
import json
import os
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import ImageReader
from PIL import Image
from xml.sax.saxutils import escape, quoteattr

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("MLEARN_DATA", "/home/abdo/Projects/mlearn/data"))
read = lambda name: json.loads((HERE / name).read_text())
info, metrics = read("dataset_summary.json"), read("validation_summary.json")
env, settings = read("environment.json"), read("training_settings.json")
external = read("examples/external/external_results.json")
notes = read("error_notes.json")
pdfmetrics.registerFont(TTFont("DejaVu", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DejaVuBold", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"))
pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVuBold")
W, H = A4
c = canvas.Canvas(str(HERE / "Assignment4_Report.pdf"), pagesize=A4)
c.setTitle("Construction PPE Detection | Assignment 4")
ink, muted, accent = "#172A3A", "#465B6B", "#007C83"
def color(s):
    return colors.HexColor(s)
def text(x, y, s, size=10, bold=False, col=ink):
    c.setFillColor(color(col))
    c.setFont("DejaVuBold" if bold else "DejaVu", size)
    c.drawString(x, H-y, s)
def para(x, y, width, s, size=10, leading=15):
    style = ParagraphStyle("p", fontName="DejaVu", fontSize=size, leading=leading,
                           textColor=color(ink), spaceAfter=0)
    p = Paragraph(s, style)
    _, height = p.wrap(width, 900)
    p.drawOn(c, x, H-y-height)
    return y+height
def pic(path, x, y, width, height):
    im = Image.open(path).convert("RGB")
    iw, ih = im.size
    scale = min(width/iw, height/ih)
    nw, nh = iw*scale, ih*scale
    im.thumbnail((1400, 1400))
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=88)
    buf.seek(0)
    c.drawImage(ImageReader(buf), x+(width-nw)/2, H-y-(height+nh)/2, nw, nh)
def page(n, title):
    c.setFillColor(color(accent))
    c.rect(0, H-8, W, 8, fill=1, stroke=0)
    text(42, 35, "ASSIGNMENT 4   /   COMPUTER VISION", 9, True, accent)
    text(42, 67, title, 21, True)
    c.setStrokeColor(color("#D4DFE5"))
    c.line(42, 40, W-42, 40)
    text(42, H-25, "YOLOv8n  |  Construction PPE", 8, col=muted)
    text(W-65, H-25, str(n), 8, col=muted)
def heading(y, s):
    text(42, y, s, 13, True, accent)
def end():
    c.showPage()
def link(label, url):
    return "<link href=" + quoteattr(url) + ' color="#007C83">' + escape(label) + "</link>"

page(1, "Construction PPE detection")
heading(104, "Purpose")
para(42, 116, 510, "This educational prototype locates people, protective equipment, forklifts and visible regions where PPE may be missing. A safety officer could review an uncovered-head flag or inspect a worker near moving equipment for high-visibility clothing. Site decisions require human review.")
heading(195, "Dataset")
para(42, 207, 510, f"The assigned archive contains {info['images']['train']} training and {info['images']['val']} validation images. It has 12 classes and no separate test split. The original YOLO labels and class IDs were retained.")
for i, name in enumerate(info["names"]):
    x = 42 + (i//6)*255
    y = 278 + (i%6)*21
    text(x, y, f"{i:02d}   {name}", 10)
heading(420, "Training configuration")
para(42, 433, 510, f"General COCO-pretrained YOLOv8n was fine-tuned for {settings['epochs']} epochs at {settings['imgsz']} pixels with batch size {settings['batch']}. AdamW used an initial learning rate of {settings['lr0']}. Seed 42 and deterministic mode were enabled. Mosaic was closed for the final five epochs. Mixed precision was disabled.")
para(42, 503, 510, f"Environment: Python {escape(env['python'])}, PyTorch {escape(env['torch'])}, Ultralytics {escape(env['ultralytics'])}. GPU: {escape(str(env['gpu']))}. The smaller input and batch were chosen for the 4 GB GPU.")
heading(590, "Data preparation")
para(42, 602, 510, "The configuration points to images/train and images/val. Training updates weights and validation selects a checkpoint. Ultralytics letterboxes images, scales pixel values to 0–1 and augments training samples. Geometric augmentation transforms boxes with the image to preserve alignment.")
end()

page(2, "Annotations and architecture")
para(42, 90, 510, "Each annotation row contains a class ID, center x, center y, width and height. Coordinates are normalized by image dimensions so boxes remain meaningful after resizing. The examples show original training annotations.")
for i, p in enumerate(sorted((HERE / "examples/ground_truth").glob("*.jpg"))):
    y = 151 + i*151
    pic(p, 42, y, 250, 135)
    text(306, y+22, f"Ground truth {i+1}", 11, True)
    para(306, y+34, 240, "Colored outlines show the labeled objects and their original class names.", 9, 13)
heading(632, "YOLOv8 components")
para(42, 644, 510, "The backbone extracts features. C2f combines split paths and bottleneck features. SPPF pools features to add context efficiently. The neck fuses features at different resolutions. The detection head predicts boxes and class scores at multiple scales. Fine features help with small items such as gloves, while coarse features help with people and forklifts.", 10, 15)
end()

page(3, "Validation results")
for i, (label, key) in enumerate([("Precision","precision"),("Recall","recall"),("mAP@50","map50"),("mAP@50–95","map50_95")]):
    x = 42+i*130
    text(x, 111, label, 9, True, accent)
    text(x, 136, f"{metrics[key]:.3f}", 17, True)
para(42, 153, 510, "Precision measures the share of predictions that match labels. Recall measures the share of labeled objects found. AP summarizes the precision–recall curve. mAP@50 uses an IoU threshold of 0.50, while mAP@50–95 averages thresholds from 0.50 to 0.95.", 9, 13)
pic(HERE / "runs/ppe_yolov8n/results.png", 42, 213, 510, 250)
text(42, 478, "Training and validation history", 9, True, muted)
pic(HERE / "runs/validation/confusion_matrix.png", 42, 493, 250, 235)
pc = metrics["per_class"]
best = max(pc, key=lambda k: pc[k]["map50_95"])
worst = min(pc, key=lambda k: pc[k]["map50_95"])
para(310, 505, 240, f"<b>Class comparison</b><br/>{escape(best)} has the highest mAP@50–95 ({pc[best]['map50_95']:.3f}). {escape(worst)} has the lowest ({pc[worst]['map50_95']:.3f}). Small or obscured regions can be difficult to localize.", 10, 15)
text(42, 742, "Validation confusion matrix", 9, True, muted)
end()

def external_row(i, y):
    item = external[i]
    pic(DATA / "ppe_external" / item["file"], 42, y+17, 155, 109)
    pic(HERE / "examples/external" / item["prediction"], 200, y+17, 155, 109)
    text(42, y+10, f"Example {i+1}  |  Original", 8, True, muted)
    text(200, y+10, "Prediction", 8, True, muted)
    para(368, y+18, 180, escape(notes[i]), 9, 13)
page(4, "External examples")
para(42, 88, 510, "These independently sourced photographs are qualitative examples. Predictions use a confidence threshold of 0.25. The images have no ground-truth boxes for scoring.", 9, 13)
for i in range(3):
    external_row(i, 137+i*180)
end()

page(5, "Review and conclusion")
for i in range(3, 5):
    external_row(i, 90+(i-3)*151)
heading(405, "Safety interpretation")
para(42, 416, 510, "A missing-PPE box should prompt a person to inspect the visible region and applicable site rules. Occlusion, scale and lighting can produce false alarms or misses. An absent equipment box alone cannot establish noncompliance. The model cannot replace a qualified safety inspection.", 9, 13)
heading(479, "Conclusion")
para(42, 490, 510, "The model learned useful visual categories on the assigned validation split. Performance varies by class, and external scenes expose limitations. Next, collect more varied, independently annotated site photographs and assess them with a held-out evaluation set.", 9, 13)
heading(550, "Sources")
para(42, 561, 510, link("Ultralytics Construction-PPE", "https://docs.ultralytics.com/datasets/detect/construction-ppe/") +
     " · Ultralytics team, CC BY 4.0. Boxes overlaid for display. " +
     link("YOLOv8 documentation", "https://docs.ultralytics.com/models/yolov8/") + ".", 8, 12)
for i, item in enumerate(external):
    para(42, 596+i*26, 510, link(f"Photo {i+1}", item["source"]) + " · " +
         escape(item["author"]) + " · " + escape(item["license"]) +
         " · prediction overlay added.", 8, 11)
end()
c.save()
