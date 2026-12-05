"""Bonus : détection image par image sur des vidéos de conduite (data/videos/*.mp4).
Écrit une vidéo annotée dans results/videos/ et une planche d'images dans figures/."""
import json
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO

from common import ROOT


def main(weights=None, seuil=0.35, pas=3):
    weights = weights or ROOT / "app" / "best.onnx"
    model = YOLO(str(weights), task="detect")
    out_dir = ROOT / "results" / "videos"; out_dir.mkdir(parents=True, exist_ok=True)
    bilan, planche = {}, []
    vids = sorted((ROOT / "data" / "videos").glob("*.mp4"))
    if not vids:
        print("Aucune vidéo dans data/videos/ : bonus ignoré."); return {}
    for vid in vids:
        cap = cv2.VideoCapture(str(vid)); fps = cap.get(cv2.CAP_PROP_FPS)
        w, h = int(cap.get(3)), int(cap.get(4))
        wr = cv2.VideoWriter(str(out_dir / f"{vid.stem}_annotee.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps / pas, (w, h))
        k = n = 0; comptes = {}; t = []
        best = (0, None)
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if k % pas == 0:
                t0 = time.perf_counter()
                r = model.predict(fr, conf=seuil, imgsz=416, device="cpu", verbose=False)[0]
                t.append(time.perf_counter() - t0)
                for c in r.boxes.cls:
                    comptes[r.names[int(c)]] = comptes.get(r.names[int(c)], 0) + 1
                ann = r.plot(line_width=2); wr.write(ann); n += 1
                if len(r.boxes) and float(r.boxes.conf.max()) > best[0]:
                    best = (float(r.boxes.conf.max()), ann[:, :, ::-1].copy())
                if n in (5, 40) or (n % 60 == 0 and len(planche) < 6):
                    planche.append((f"{vid.stem} – image {k}", ann[:, :, ::-1].copy()))
            k += 1
        wr.release()
        if best[1] is not None:
            planche.append((f"{vid.stem} – meilleure détection", best[1]))
        bilan[vid.name] = {"images_traitees": n, "detections_par_classe": comptes,
                           "ms_par_image": round(1000 * sum(t) / max(1, len(t)), 1)}
    sel = planche[:6]
    fig, axs = plt.subplots(2, 3, figsize=(13, 5.6))
    for ax in axs.ravel():
        ax.axis("off")
    for ax, (n, im) in zip(axs.ravel(), sel):
        ax.imshow(im); ax.set_title(n, fontsize=9)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "fig_video_frames.png", dpi=110); plt.close(fig)
    (ROOT / "results" / "video_demo.json").write_text(json.dumps(bilan, indent=2, ensure_ascii=False))
    return bilan


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, ensure_ascii=False))
