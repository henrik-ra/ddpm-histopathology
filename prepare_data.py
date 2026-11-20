"""Download the Kaggle dataset rushilprajapati/data-final and copy its Histopathology folder to data/."""
import shutil
from pathlib import Path

import kagglehub

src = Path(kagglehub.dataset_download("rushilprajapati/data-final")) / "data" / "Histopathology"
dst = Path(__file__).parent / "data" / "Histopathology"
if not dst.exists():
    shutil.copytree(src, dst)
print(f"{len(list(dst.glob('*.png')))} images in {dst}")
