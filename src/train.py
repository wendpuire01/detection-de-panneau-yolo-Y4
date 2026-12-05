"""Entraînement YOLO11n sur le jeu Road Sign Detection (format YOLO).

Exemples :
    # modèle retenu : retournement horizontal désactivé
    python src/train.py --name e2_yolo11n_nofliplr --fliplr 0.0
    # référence : augmentation par défaut d'Ultralytics (fliplr = 0.5)
    python src/train.py --name e1_yolo11n_fliplr05 --fliplr 0.5
"""
import argparse

from ultralytics import YOLO

from common import DATASET, ROOT, SEED, device_auto

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ROOT / "models" / "yolo11n.pt"))
    p.add_argument("--name", required=True)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=416)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--fliplr", type=float, default=0.0)
    p.add_argument("--device", default=device_auto())   # GPU si disponible (Kaggle, Colab), sinon CPU
    a = p.parse_args()

    model = YOLO(a.model)
    model.train(
        data=str(DATASET / "data.yaml"),
        epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
        fliplr=a.fliplr,          # 0.0 : les panneaux contiennent du texte et des chiffres
        seed=SEED, deterministic=True, workers=2, amp=False,
        project=str(ROOT / "runs"), name=a.name, exist_ok=True,
    )
