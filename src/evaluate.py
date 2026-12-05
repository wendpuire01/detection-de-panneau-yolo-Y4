"""Évaluation d'un modèle sur val ou test : métriques globales et par classe, matrice de
confusion, courbes (F1, PR) et galerie d'erreurs (faux négatifs, faux positifs, confusions).

Utilisation :
    python src/evaluate.py --weights runs/e2_yolo11n_nofliplr/weights/best.pt --split test
"""
import argparse
import json
import shutil

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

from common import CLASSES, DATASET, ROOT, lister_images

RES = ROOT / "results"; RES.mkdir(exist_ok=True)
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def metrics(model, split, tag, imgsz):
    m = model.val(data=str(DATASET / "data.yaml"), split=split, imgsz=imgsz, batch=16, device="cpu",
                  project=str(ROOT / "runs"), name=f"val_{tag}_{split}", exist_ok=True, plots=True, verbose=False)
    out = {"split": split, "precision": float(m.box.mp), "recall": float(m.box.mr),
           "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map), "par_classe": {}}
    for i, c in enumerate(CLASSES):
        p, r, ap50, ap = m.box.class_result(i)
        out["par_classe"][c] = {"precision": float(p), "recall": float(r), "mAP50": float(ap50), "mAP50-95": float(ap)}
    out["vitesse_ms_par_image"] = {k: float(v) for k, v in m.speed.items()}
    out["matrice_confusion"] = m.confusion_matrix.matrix.astype(int).tolist()   # lignes = prédit, colonnes = vrai (+ fond)
    return out, ROOT / "runs" / f"val_{tag}_{split}"


def erreurs(model, split, conf, imgsz, iou_thr=0.5):
    """Apparie prédictions et vérités terrain (IoU >= 0,5) pour lister les erreurs image par image."""
    errs = []
    for img_path in lister_images(DATASET / "images" / split):
        im = cv2.imread(str(img_path)); h, w = im.shape[:2]
        gt = []
        for l in (DATASET / "labels" / split / (img_path.stem + ".txt")).read_text().split("\n"):
            if l.strip():
                c, xc, yc, bw, bh = map(float, l.split())
                gt.append((int(c), [(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h]))
        r = model.predict(im, conf=conf, imgsz=imgsz, device="cpu", verbose=False)[0]
        pred = [(int(c), b.tolist(), float(s)) for c, b, s in zip(r.boxes.cls, r.boxes.xyxy, r.boxes.conf)]
        used = set()
        for gc, gb in gt:
            best, bj = 0, -1
            for j, (pc, pb, ps) in enumerate(pred):
                if j not in used and iou(gb, pb) > best:
                    best, bj = iou(gb, pb), j
            if best >= iou_thr:
                used.add(bj)
                if pred[bj][0] != gc:
                    errs.append({"image": img_path.name, "type": "confusion", "vrai": CLASSES[gc],
                                 "predit": CLASSES[pred[bj][0]], "conf": round(pred[bj][2], 3), "box": gb})
            else:
                errs.append({"image": img_path.name, "type": "faux_negatif", "vrai": CLASSES[gc], "box": gb,
                             "taille_rel": round(float(np.sqrt((gb[2] - gb[0]) * (gb[3] - gb[1]) / (w * h))), 3)})
        for j, (pc, pb, ps) in enumerate(pred):
            if j not in used:
                errs.append({"image": img_path.name, "type": "faux_positif", "predit": CLASSES[pc],
                             "conf": round(ps, 3), "box": pb})
    return errs


def galerie(errs, split, path, n=8):
    sel = []
    for t in ["faux_negatif", "confusion", "faux_positif"]:
        sel += [e for e in errs if e["type"] == t][:max(2, n // 3 + 1)]
    sel = sel[:n]
    if not sel:
        return
    cols = 4; rows = int(np.ceil(len(sel) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(12, 3.2 * rows))
    for ax in np.array(axs).ravel():
        ax.axis("off")
    coul = {"faux_negatif": (220, 30, 30), "confusion": (240, 160, 0), "faux_positif": (30, 90, 220)}
    for ax, e in zip(np.array(axs).ravel(), sel):
        img = cv2.cvtColor(cv2.imread(str(DATASET / "images" / split / e["image"])), cv2.COLOR_BGR2RGB)
        x1, y1, x2, y2 = map(int, e["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), coul[e["type"]], 3)
        if e["type"] == "faux_negatif":
            t = f"FN : {e['vrai']} manqué"
        elif e["type"] == "confusion":
            t = f"{e['vrai']} -> {e['predit']} ({e['conf']:.2f})"
        else:
            t = f"FP : {e['predit']} ({e['conf']:.2f})"
        ax.imshow(img); ax.set_title(f"{e['image']}\n{t}", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--tag", default="best")
    p.add_argument("--imgsz", type=int, default=416)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--no-errors", action="store_true")
    a = p.parse_args()

    model = YOLO(a.weights)
    out, vdir = metrics(model, a.split, a.tag, a.imgsz)
    for f in ["confusion_matrix.png", "confusion_matrix_normalized.png", "BoxF1_curve.png", "BoxPR_curve.png"]:
        if (vdir / f).exists():
            shutil.copy2(vdir / f, FIG / f"{a.tag}_{a.split}_{f}")
    if not a.no_errors:
        errs = erreurs(model, a.split, a.conf, a.imgsz)
        out["erreurs_conf"] = a.conf
        out["nb_erreurs"] = {t: sum(e["type"] == t for e in errs) for t in ["faux_negatif", "faux_positif", "confusion"]}
        (RES / f"erreurs_{a.tag}_{a.split}.json").write_text(json.dumps(errs, indent=1, ensure_ascii=False))
        galerie(errs, a.split, FIG / f"{a.tag}_{a.split}_galerie_erreurs.png")
    (RES / f"metrics_{a.tag}_{a.split}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in out.items() if k != "matrice_confusion"}, indent=2, ensure_ascii=False))
