"""Choix du seuil de confiance : maximise le F1 moyen sur le jeu de VALIDATION (modèle E2)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

from common import CLASSES, DATASET, ROOT

COUL = ["#E69F00", "#D55E00", "#0072B2", "#009E73"]


def main(weights=None):
    weights = weights or ROOT / "runs" / "e2_yolo11n_nofliplr" / "weights" / "best.pt"
    m = YOLO(str(weights)).val(data=str(DATASET / "data.yaml"), split="val", imgsz=416, batch=16, device="cpu",
                               plots=False, verbose=False, project=str(ROOT / "runs"), name="val_seuil", exist_ok=True)
    px, f1 = np.array(m.box.px), np.array(m.box.f1_curve)
    moy = f1.mean(0)
    # on lisse légèrement comme Ultralytics avant de prendre le maximum
    k = np.ones(11) / 11
    lisse = np.convolve(np.pad(moy, 5, mode="edge"), k, mode="valid")
    i = int(lisse.argmax()); seuil = float(px[i])
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for c in range(len(CLASSES)):
        ax.plot(px, f1[c], c=COUL[c], lw=1, label=CLASSES[c])
    ax.plot(px, moy, c="black", lw=2.2, label="moyenne")
    ax.axvline(seuil, ls="--", c="grey"); ax.text(seuil + 0.01, 0.05, f"seuil = {seuil:.2f}\nF1 = {moy[i]:.3f}", fontsize=9)
    ax.set_xlabel("seuil de confiance"); ax.set_ylabel("F1"); ax.set_ylim(0, 1.02)
    ax.set_title("F1 en fonction du seuil (validation, E2)"); ax.legend(fontsize=8, frameon=False, loc="lower center", ncol=5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "fig_f1_seuil_val.png", dpi=160); plt.close(fig)
    out = {"seuil_optimal": round(seuil, 3), "F1_moyen": round(float(moy[i]), 3),
           "F1_par_classe_au_seuil": {CLASSES[c]: round(float(f1[c, i]), 3) for c in range(len(CLASSES))},
           "F1_moyen_a_0.25": round(float(moy[np.abs(px - 0.25).argmin()]), 3)}
    (ROOT / "results" / "seuil_f1_val.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, ensure_ascii=False))
