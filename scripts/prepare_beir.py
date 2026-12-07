"""Download a BEIR dataset: python scripts/prepare_beir.py scifact  ->  data/beir/scifact/"""
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip"
name = sys.argv[1] if len(sys.argv) > 1 else "scifact"
out = Path(__file__).resolve().parent.parent / "data" / "beir"
out.mkdir(parents=True, exist_ok=True)
zpath = out / f"{name}.zip"
print("downloading", URL.format(name))
urllib.request.urlretrieve(URL.format(name), zpath)
with zipfile.ZipFile(zpath) as zf:
    zf.extractall(out)
zpath.unlink()
print("ready:", out / name)
