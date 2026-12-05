"""Référence sans apprentissage : YOLO11n pré-entraîné COCO, classes « traffic light » (9)
et « stop sign » (11), évalué sur le jeu de test (AP50, précision et rappel au seuil 0,25)."""
import json

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class

from common import CLASS_TO_ID, DATASET, ROOT, lister_images
from evaluate import iou

COCO_TO_NOUS = {9: CLASS_TO_ID["trafficlight"], 11: CLASS_TO_ID["stop"]}


def main(split="test", imgsz=416):
    model = YOLO(str(ROOT / "models" / "yolo11n.pt"))
    tp, conf, pcls, tcls = [], [], [], []
    for img in lister_images(DATASET / "images" / split):
        im = cv2.imread(str(img)); h, w = im.shape[:2]
        gt = []
        for l in (DATASET / "labels" / split / (img.stem + ".txt")).read_text().split("\n"):
            if l.strip():
                c, xc, yc, bw, bh = map(float, l.split())
                if int(c) in COCO_TO_NOUS.values():
                    gt.append((int(c), [(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h]))
        tcls += [g[0] for g in gt]
        r = model.predict(im, conf=0.001, imgsz=imgsz, classes=list(COCO_TO_NOUS), device="cpu", verbose=False)[0]
        used = set()
        order = np.argsort(-r.boxes.conf.numpy())
        for j in order:
            c = COCO_TO_NOUS[int(r.boxes.cls[j])]; b = r.boxes.xyxy[j].tolist()
            best, bi = 0.0, -1
            for i, (gc, gb) in enumerate(gt):
                if i not in used and gc == c and iou(b, gb) > best:
                    best, bi = iou(b, gb), i
            ok = best >= 0.5
            if ok:
                used.add(bi)
            tp.append([ok]); conf.append(float(r.boxes.conf[j])); pcls.append(c)
    tp, conf, pcls, tcls = np.array(tp), np.array(conf), np.array(pcls), np.array(tcls)
    res = ap_per_class(tp, conf, pcls, tcls, names={0: "trafficlight", 1: "stop"})
    # res : tp, fp, p, r, f1, ap, unique_classes, ...
    ap50 = res[5][:, 0]; classes = res[6]
    out = {}
    for k, c in enumerate(classes):
        nom = {0: "trafficlight", 1: "stop"}[int(c)]
        m = (pcls == c) & (conf >= 0.25)
        n_gt = int((tcls == c).sum())
        out[nom] = {"AP50": round(float(ap50[k]), 3),
                    "precision@0.25": round(float(tp[m, 0].mean()) if m.any() else 0.0, 3),
                    "rappel@0.25": round(float(tp[m, 0].sum()) / n_gt, 3), "objets": n_gt}
    out["speedlimit"] = out["crosswalk"] = "classe absente de COCO"
    (ROOT / "results" / "baseline_coco_test.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, ensure_ascii=False))
