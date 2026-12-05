"""Test qualitatif sur des photos qui ne viennent pas du jeu de données (data/hors_jeu/,
plus vos propres photos de rue à déposer dans data/photos_perso/). Aucune vérité terrain :
on relève ce que le modèle détecte et on compare à la classe attendue (indiquée par le nom du fichier)."""
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO

from common import ROOT, lister_images

ATTENDU = {"crosswalk": "crosswalk", "speed-limit": "speedlimit", "stop-sign": "stop", "traffic-lights": "trafficlight"}


def main(weights=None, seuil=None):
    weights = weights or ROOT / "runs" / "e2_yolo11n_nofliplr" / "weights" / "best.pt"
    if seuil is None:
        f = ROOT / "results" / "seuil_f1_val.json"
        seuil = json.loads(f.read_text())["seuil_optimal"] if f.exists() else 0.25
    model = YOLO(str(weights))
    imgs = lister_images(ROOT / "data" / "hors_jeu") + lister_images(ROOT / "data" / "photos_perso")
    if not imgs:
        print("Aucune image dans data/hors_jeu ni data/photos_perso : ajoutez vos photos de rue.")
        return pd.DataFrame()
    rows, vis = [], []
    for p in imgs:
        r = model.predict(str(p), conf=seuil, imgsz=416, device="cpu", verbose=False)[0]
        noms = [r.names[int(c)] for c in r.boxes.cls]
        att = next((v for k, v in ATTENDU.items() if p.name.startswith(k)), "?")
        rows.append({"image": p.name, "taille": f"{r.orig_shape[1]}x{r.orig_shape[0]}", "attendu": att,
                     "détections": ", ".join(f"{n} ({s:.2f})" for n, s in zip(noms, r.boxes.conf.tolist())) or "—",
                     "classe attendue trouvée": (att in noms) if att != "?" else None})
        vis.append((p.name, r.plot(line_width=3)[:, :, ::-1]))
    df = pd.DataFrame(rows)
    sel = [v for v in vis if not v[0].startswith("bus")][::max(1, len(vis) // 8)][:8]
    fig, axs = plt.subplots(2, 4, figsize=(13, 6.5))
    for ax in axs.ravel():
        ax.axis("off")
    for ax, (n, im) in zip(axs.ravel(), sel):
        ax.imshow(im); ax.set_title(n, fontsize=9)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "fig_hors_jeu.png", dpi=120); plt.close(fig)
    ok = df["classe attendue trouvée"].dropna()
    resume = {"seuil": seuil, "images": len(df), "images_avec_classe_attendue": int(ok.sum()), "images_evaluables": int(len(ok)),
              "par_classe": df[df.attendu != "?"].groupby("attendu")["classe attendue trouvée"].agg(["sum", "count"]).astype(int).to_dict("index")}
    (ROOT / "results" / "hors_jeu.json").write_text(json.dumps({"resume": resume, "detail": rows}, indent=1, ensure_ascii=False))
    print(resume)
    return df


if __name__ == "__main__":
    print(main().to_string())
