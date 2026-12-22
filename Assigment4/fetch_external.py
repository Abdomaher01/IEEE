"""Fetch independently sourced Wikimedia Commons photographs with attribution."""
from pathlib import Path
import html
import json
import os
import re
import subprocess
import urllib.parse

root = Path(os.environ.get("MLEARN_DATA", "/home/abdo/Projects/mlearn/data")) / "ppe_external"
root.mkdir(parents=True, exist_ok=True)
items = [
    ("Construction worker harness (9253634989).jpg", "Pietra Check / NIOSH", "US public domain"),
    ("On Edge (8744516460).jpg", "NIOSH", "US public domain"),
    ("Beverly Willis, architect, wearing a hard hat at a construction site (LOC).jpg", "Library of Congress, Beverly Willis architectural photograph collection", "No known restrictions on publication (LOC)"),
    ("A worker wears a helmet and visor at a Hong Kong construction site during a heatwave.jpg", "Hong Kong Free Press", "CC BY 4.0 https://creativecommons.org/licenses/by/4.0/"),
    ("Construction Workers.jpg", "Paul Keheler", "CC BY 2.0 https://creativecommons.org/licenses/by/2.0/"),
]
manifest = []
for i, (title, author, license_name) in enumerate(items, 1):
    page = "https://commons.wikimedia.org/wiki/File:" + urllib.parse.quote(title.replace(" ", "_"), safe="()_,")
    cmd = ["curl", "-LfsS", "--retry", "3", "-A", "PPEEducationAssignment/1.0"]
    content = subprocess.check_output(cmd + [page]).decode("utf-8")
    matches = re.findall(r'href="(https://upload\.wikimedia\.org/[^"]+utm_content=original[^"]*)"', content)
    if not matches:
        raise RuntimeError(f"No original image link on {page}")
    url = html.unescape(matches[0]).split("?")[0]
    file = root / f"external_{i:02d}.jpg"
    if not file.exists():
        subprocess.run(cmd + [url, "-o", str(file)], check=True)
    manifest.append(dict(file=file.name, title=title, author=author, license=license_name, source=page, image_url=url))
    print(file, flush=True)
(root / "sources.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
