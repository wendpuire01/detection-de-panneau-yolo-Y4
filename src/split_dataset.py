"""Découpage train / val / test (70 / 20 / 10) avec une graine fixe, une fois pour toutes,
puis écriture du fichier data.yaml pour Ultralytics.

Utilisation :
    python src/split_dataset.py --src data/all_yolo --dst data/roadsign
"""
import argparse
import random
import shutil
from pathlib import Path

from common import CLASSES, SEED


def main(src, dst, ratios=(0.7, 0.2, 0.1), seed=SEED):
    src, dst = Path(src), Path(dst)
    imgs = sorted(p for p in (src / "images").iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    random.Random(seed).shuffle(imgs)
    n = len(imgs)
    n_tr, n_va = round(n * ratios[0]), round(n * ratios[1])
    parts = {"train": imgs[:n_tr], "val": imgs[n_tr:n_tr + n_va], "test": imgs[n_tr + n_va:]}
    for split, files in parts.items():
        (dst / "images" / split).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / split).mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy2(f, dst / "images" / split / f.name)
            shutil.copy2(src / "labels" / (f.stem + ".txt"), dst / "labels" / split / (f.stem + ".txt"))
        (dst / f"{split}.txt").write_text("\n".join(sorted(f.stem for f in files)) + "\n")
        print(f"{split:5s}: {len(files)} images")
    yaml = (f"path: {dst.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
            f"nc: {len(CLASSES)}\nnames: {CLASSES}\n")
    (dst / "data.yaml").write_text(yaml)
    print("data.yaml écrit dans", dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="data/all_yolo")
    p.add_argument("--dst", default="data/roadsign")
    a = p.parse_args()
    main(a.src, a.dst)
