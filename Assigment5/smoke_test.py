import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import pandas as pd

root = Path(__file__).resolve().parent
nb = json.loads((root / "Arabic_ABSA.ipynb").read_text(encoding="utf-8"))
with tempfile.TemporaryDirectory() as tmp:
    os.chdir(tmp)
    rows = []
    for i in range(100):
        a = ["service", "food", "price", "delivery"][i % 4]
        s = ["positive", "negative"][i % 2]
        rows.append(dict(review_id=i, review_text=f"synthetic review {i} {a} {s}",
                         platform="google_maps", business_category="test",
                         aspect_sentiments=json.dumps({a:s})))
    pd.DataFrame(rows).to_csv("train.csv", index=False)
    pd.DataFrame(rows[:5])[["review_id","review_text"]].to_csv("test.csv", index=False)
    scope = {}
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            for cell in nb["cells"]:
                if cell["cell_type"] == "code":
                    exec(compile("".join(cell["source"]), "<cell>", "exec"), scope)
        assert (Path("Presentation.pdf")).exists()
        assert len(pd.read_csv(scope["FULL_NAME"] + "_submission.csv")) == 5
    finally:
        os.chdir(root)
print("Synthetic end-to-end test passed")
