"""Constantes partagées du projet Y4 (détection des panneaux routiers)."""
from pathlib import Path

# Ordre des classes imposé par l'énoncé du projet Y4
CLASSES = ["trafficlight", "stop", "speedlimit", "crosswalk"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATASET = DATA / "roadsign"          # jeu au format YOLO, découpé train/val/test
SEED = 42
IMG_EXT = {".jpg", ".jpeg", ".png"}


def lister_images(dossier):
    """Images d'un dossier (.jpg du miroir GitHub ou .png du jeu Kaggle d'origine)."""
    from pathlib import Path
    d = Path(dossier)
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT) if d.exists() else []


def device_auto():
    import torch
    return "0" if torch.cuda.is_available() else "cpu"
