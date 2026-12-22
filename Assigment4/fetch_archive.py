"""Download the assigned archive into the shared mlearn data directory."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import shutil
import subprocess

DATA = Path(os.environ.get("MLEARN_DATA", "/home/abdo/Projects/mlearn/data"))
DATA.mkdir(parents=True, exist_ok=True)
URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip?rangecheck=123"
SIZE = 647666037
archive = DATA / "construction-ppe.zip"
if archive.exists() and archive.stat().st_size != SIZE:
    archive.rename(DATA / "construction-ppe.part0")
first = DATA / "construction-ppe.part0"
start = first.stat().st_size if first.exists() else 0
if not archive.exists():
    step = (SIZE - start + 7) // 8
    ranges = [(i, min(i + step - 1, SIZE - 1)) for i in range(start, SIZE, step)]
    def fetch(item):
        n, (lo, hi) = item
        part = DATA / f"construction-ppe.part{n + 1}"
        subprocess.run(["curl", "-LfsS", "--retry", "4", "-r", f"{lo}-{hi}", URL, "-o", str(part)], check=True)
        if part.stat().st_size != hi - lo + 1:
            raise RuntimeError(f"Incorrect range size for {part}")
        return part
    with ThreadPoolExecutor(max_workers=8) as pool:
        parts = list(pool.map(fetch, enumerate(ranges)))
    with archive.open("wb") as out:
        for part in ([first] if first.exists() else []) + parts:
            with part.open("rb") as inp:
                shutil.copyfileobj(inp, out)
    if archive.stat().st_size != SIZE:
        raise RuntimeError("Archive size mismatch")
    for part in ([first] if first.exists() else []) + parts:
        part.unlink()
import zipfile
with zipfile.ZipFile(archive) as z:
    z.extractall(DATA)
print("Extracted", archive, "to", DATA)
