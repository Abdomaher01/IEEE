"""Screen the external photos for exact and simple perceptual duplicates."""
from pathlib import Path
import hashlib
import json
import os
from PIL import Image

here = Path(__file__).resolve().parent
data = Path(os.environ.get("MLEARN_DATA", "/home/abdo/Projects/mlearn/data"))
def fingerprint(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with Image.open(path) as im:
        im.draft("L", (32, 32))
        pixels = list(im.convert("L").resize((9, 8), Image.Resampling.LANCZOS).getdata())
    bits = 0
    for y in range(8):
        for x in range(8):
            bits = (bits << 1) | int(pixels[y*9+x] > pixels[y*9+x+1])
    return digest, bits

images = sorted(p for p in (data / "construction-ppe/images").rglob("*")
                if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
fingerprints = [(p.name, *fingerprint(p)) for p in images]
results = []
for p in sorted((data / "ppe_external").glob("*.jpg")):
    digest, bits = fingerprint(p)
    nearest = min(fingerprints, key=lambda row: (row[2] ^ bits).bit_count())
    results.append(dict(file=p.name, exact_matches=sum(d == digest for _, d, _ in fingerprints),
                        nearest_image=nearest[0], dhash_distance=(nearest[2] ^ bits).bit_count()))
(here / "overlap_screen.json").write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))
