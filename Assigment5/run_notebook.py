"""Execute the notebook locally and save its outputs without printing review data."""
from pathlib import Path
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parent
source = root / "Arabic_ABSA.ipynb"
notebook = nbformat.read(source, as_version=4)
client = NotebookClient(notebook, timeout=900, kernel_name="python3",
                        resources={"metadata": {"path": str(root)}})
try:
    client.execute()
except Exception as exc:
    nbformat.write(notebook, root / "Arabic_ABSA_partial.ipynb")
    raise SystemExit(f"Execution failed ({type(exc).__name__}). Inspect Arabic_ABSA_partial.ipynb locally.")
nbformat.write(notebook, source)
print("Notebook executed and saved.")
