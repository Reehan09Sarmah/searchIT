"""Download the WANDS dataset files into data/raw/. Skips files that already exist."""
from pathlib import Path
from urllib.request import urlretrieve

BASE = "https://raw.githubusercontent.com/wayfair/WANDS/main/dataset"
FILES = ["product.csv", "query.csv", "label.csv"]
OUT = Path(__file__).resolve().parent.parent / "data" / "raw"

OUT.mkdir(parents=True, exist_ok=True)
for name in FILES:
    path = OUT / name
    if path.exists():
        print(f"skip {name} (exists)")
        continue
    print(f"downloading {name} ...")
    tmp = path.with_suffix(".part")
    urlretrieve(f"{BASE}/{name}", tmp)
    tmp.rename(path)

for name in FILES:
    print(f"{name}: {(OUT / name).stat().st_size / 1e6:.2f} MB")
