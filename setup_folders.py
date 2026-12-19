"""Run once after downloading the repository: python setup_folders.py

Moves the result files to res/ and the figures to b/, where the scripts expect them.
If the zip files of the release are in this folder, they are unpacked to data/m, data/p and data/r.
"""
import shutil
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES, FIG = HERE / "res", HERE / "b"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

moved = 0
for f in sorted(HERE.iterdir()):
    folder = {".csv": RES, ".npz": RES, ".keras": RES, ".png": FIG}.get(f.suffix.lower())
    if f.is_file() and folder and f.name != "RectifHyd_v1.3.csv":
        shutil.move(str(f), str(folder / f.name))
        moved += 1
print(f"{moved} files moved to res and b")

for name, sub in (("MODELS.zip", "m"), ("PREDICATIONS.zip", "p"), ("RESULTS.zip", "r")):
    out = HERE / "data" / sub
    out.mkdir(parents=True, exist_ok=True)
    if not (HERE / name).exists():
        print(f"{name} not found: download it from the release and run this script again")
        continue
    with zipfile.ZipFile(HERE / name) as z:
        for item in z.infolist():
            if not item.is_dir():
                with z.open(item) as src, open(out / Path(item.filename).name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    print(f"{name} unpacked to data/{sub}")
