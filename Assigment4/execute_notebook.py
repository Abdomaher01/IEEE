"""Execute the generated notebook using the local assignment environment."""
from pathlib import Path
import json
import os
import sys
import nbformat
from nbclient import NotebookClient

here = Path(__file__).resolve().parent
spec_root = Path("/tmp/assignment4-jupyter")
spec_dir = spec_root / "kernels" / "assignment4"
spec_dir.mkdir(parents=True, exist_ok=True)
(spec_dir / "kernel.json").write_text(json.dumps({
    "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
    "display_name": "Assignment 4", "language": "python"
}))
os.environ["JUPYTER_PATH"] = str(spec_root)
path = here / "Assignment4_YOLOv8_PPE.ipynb"
notebook = nbformat.read(path, as_version=4)
client = NotebookClient(notebook, kernel_name="assignment4", timeout=1800,
                        resources={"metadata": {"path": str(here)}})
try:
    client.execute()
finally:
    nbformat.write(notebook, path)
