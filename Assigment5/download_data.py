"""Download official Kaggle competition files using the user's configured account."""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil
import tempfile
import zipfile

SLUG = "embs-cusb-arabic-absa-mock-hackathon"
EXPECTED = {"train.csv", "test.csv", "unlabeled.csv", "sample_submission.csv"}

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.digest()

def main():
    project = next((p for p in Path(__file__).resolve().parents if p.name.lower() == "mlearn"), None)
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=project / "data" if project else None)
    args = parser.parse_args()
    if args.data_dir is None:
        parser.error("Specify --data-dir pointing to mlearn/data")
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        raise SystemExit("Install the Kaggle package first: python -m pip install kaggle")
    api = KaggleApi()
    try:
        api.authenticate()
    except Exception:
        raise SystemExit("Configure your Kaggle API credentials locally first. See README.txt.")
    dest = args.data_dir.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            api.competition_download_files(SLUG, path=tmp, quiet=True)
        except Exception as exc:
            raise SystemExit(f"Kaggle download failed ({type(exc).__name__}). Join the competition and accept its rules, then check your credentials.")
        archives = list(Path(tmp).glob("*.zip"))
        if not archives:
            raise SystemExit("Kaggle did not return a ZIP archive.")
        staged = {}
        for archive in archives:
            with zipfile.ZipFile(archive) as z:
                for info in z.infolist():
                    name = Path(info.filename).name
                    if name not in EXPECTED or info.is_dir():
                        continue
                    if name in staged:
                        raise SystemExit("Duplicate CSV in archive.")
                    target = Path(tmp) / name
                    with z.open(info) as src, target.open("wb") as out:
                        shutil.copyfileobj(src, out)
                    staged[name] = target
        if not {"train.csv", "test.csv"} <= staged.keys():
            raise SystemExit("Archive lacks required train.csv or test.csv.")
        with staged["train.csv"].open(encoding="utf-8-sig", newline="") as f:
            header = set(next(csv.reader(f)))
        if not {"review_id", "review_text", "aspect_sentiments"} <= header:
            raise SystemExit("Unexpected training CSV format.")
        for name, src in staged.items():
            target = dest / name
            if target.exists() and digest(target) != digest(src):
                raise SystemExit(f"Refusing to overwrite a different file: {target}")
        for name, src in staged.items():
            target = dest / name
            if not target.exists():
                shutil.copyfile(src, target)
            print("Ready:", target)

if __name__ == "__main__":
    main()
