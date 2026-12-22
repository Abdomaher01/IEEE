"""Add reviewed commentary to an already executed notebook without changing outputs."""
from pathlib import Path
import json
import nbformat as nb

here = Path(__file__).resolve().parent
path = here / "Assignment4_YOLOv8_PPE.ipynb"
n = nb.read(path, as_version=4)
notes = json.loads((here / "error_notes.json").read_text())
if not any(c.cell_type == "markdown" and c.source.startswith("### Observed errors") for c in n.cells):
    index = next(i for i, c in enumerate(n.cells) if c.cell_type == "markdown" and c.source.startswith("## 9."))
    n.cells.insert(index, nb.v4.new_markdown_cell(
        "### Observed errors\n" + "\n".join(f"{i+1}. {s}" for i, s in enumerate(notes))))
for c in n.cells:
    if c.cell_type == "markdown" and c.source.startswith("## 6.") and "local training script" not in c.source:
        c.source += ("\n\nFor the recorded run, the local training script produced the checkpoint "
                     "before notebook execution. This cell loaded that saved checkpoint.")
    if c.cell_type == "markdown" and c.source.startswith("The confusion matrix compares") and "The measured mAP" not in c.source:
        c.source += ("\n\nThe measured mAP@50–95 was highest for Person (0.722) and lowest "
                     "for no_goggle (0.042). The latter had recall 0.064. Small eye regions "
                     "may be difficult to resolve at the selected input size.")
nb.write(n, path)
