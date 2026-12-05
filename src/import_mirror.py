"""Variante d'import quand Kaggle n'est pas accessible : miroir GitHub du même jeu
(export Roboflow « Traffic Road Signs YoloV3 format v2 », 875 des 877 images, redimensionnées
en 416x416, annotations déjà au format YOLO).

Source : https://github.com/fredotran/traffic-signs-detection/releases (fichier
Traffic.Road.Signs.YoloV3.format.v2-10-01-2021.darknet.zip)

Le miroir numérote les classes dans l'ordre alphabétique (crosswalk, speedlimit, stop,
trafficlight) : on les renumérote dans l'ordre de l'énoncé (trafficlight, stop, speedlimit,
crosswalk). Les découpages du miroir sont fusionnés puis re-découpés par split_dataset.py.

Utilisation :
    python src/import_mirror.py --zip data/rds.zip --dst data/all_yolo
"""
import argparse
import re
import zipfile
from pathlib import Path

from common import CLASS_TO_ID

MIRROR_CLASSES = ["crosswalk", "speedlimit", "stop", "trafficlight"]
REMAP = {i: CLASS_TO_ID[c] for i, c in enumerate(MIRROR_CLASSES)}


def main(zip_path, dst):
    dst = Path(dst)
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(zip_path)
    n = 0
    for name in z.namelist():
        if not name.endswith(".jpg"):
            continue
        m = re.match(r"(road\d+)_png", Path(name).name)
        stem = m.group(1)                      # road123 : nom de l'image d'origine
        (dst / "images" / f"{stem}.jpg").write_bytes(z.read(name))
        lignes = []
        for l in z.read(name[:-4] + ".txt").decode().split("\n"):
            if l.strip():
                c, *box = l.split()
                lignes.append(" ".join([str(REMAP[int(c)])] + box))
        (dst / "labels" / f"{stem}.txt").write_text("\n".join(lignes) + "\n")
        n += 1
    print(f"{n} images importées dans {dst}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--zip", default="data/rds.zip")
    p.add_argument("--dst", default="data/all_yolo")
    a = p.parse_args()
    main(a.zip, a.dst)
