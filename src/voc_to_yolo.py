"""Conversion des annotations Pascal VOC (.xml) du jeu Kaggle andrewmvd/road-sign-detection
vers le format YOLO (un .txt par image : classe xc yc w h, coordonnées normalisées dans [0, 1]).

Structure attendue après téléchargement Kaggle :
    data/raw_voc/images/road0.png ...
    data/raw_voc/annotations/road0.xml ...

Utilisation :
    python src/voc_to_yolo.py --src data/raw_voc --dst data/all_yolo
"""
import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from common import CLASS_TO_ID


def voc_box_to_yolo(xmin, ymin, xmax, ymax, w, h):
    """Boîte VOC en pixels (coins) -> boîte YOLO normalisée (centre, largeur, hauteur)."""
    # on borne la boîte à l'image (quelques annotations débordent d'un pixel)
    xmin, xmax = max(0.0, xmin), min(float(w), xmax)
    ymin, ymax = max(0.0, ymin), min(float(h), ymax)
    xc = (xmin + xmax) / 2.0 / w
    yc = (ymin + ymax) / 2.0 / h
    bw = (xmax - xmin) / w
    bh = (ymax - ymin) / h
    return xc, yc, bw, bh


def parse_voc(xml_path):
    """Lit un fichier VOC ; renvoie (nom_image, largeur, hauteur, [(classe, xmin, ymin, xmax, ymax)])."""
    root = ET.parse(xml_path).getroot()
    fname = root.findtext("filename")
    size = root.find("size")
    w, h = int(size.findtext("width")), int(size.findtext("height"))
    objs = []
    for o in root.iter("object"):
        bb = o.find("bndbox")
        objs.append((o.findtext("name").strip(),
                     float(bb.findtext("xmin")), float(bb.findtext("ymin")),
                     float(bb.findtext("xmax")), float(bb.findtext("ymax"))))
    return fname, w, h, objs


def convert(src, dst):
    src, dst = Path(src), Path(dst)
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(parents=True, exist_ok=True)
    n_img = n_box = 0
    inconnues = set()
    for xml in sorted((src / "annotations").glob("*.xml")):
        fname, w, h, objs = parse_voc(xml)
        img = src / "images" / fname
        if not img.exists():
            print("image manquante :", img)
            continue
        lignes = []
        for name, x1, y1, x2, y2 in objs:
            if name not in CLASS_TO_ID:
                inconnues.add(name)
                continue
            xc, yc, bw, bh = voc_box_to_yolo(x1, y1, x2, y2, w, h)
            if bw <= 0 or bh <= 0:
                continue
            lignes.append(f"{CLASS_TO_ID[name]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        shutil.copy2(img, dst / "images" / img.name)
        (dst / "labels" / (img.stem + ".txt")).write_text("\n".join(lignes) + ("\n" if lignes else ""))
        n_img += 1
        n_box += len(lignes)
    print(f"{n_img} images converties, {n_box} boîtes.")
    if inconnues:
        print("classes ignorées :", inconnues)
    return n_img, n_box


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="data/raw_voc")
    p.add_argument("--dst", default="data/all_yolo")
    a = p.parse_args()
    convert(a.src, a.dst)
