"""Exploration du jeu : répartition des classes par découpage, taille relative des boîtes,
mosaïque d'exemples annotés. Écrit les figures dans figures/ et un résumé dans results/eda.json."""
import json
from collections import Counter, defaultdict

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import CLASSES, DATASET, ROOT, lister_images

FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
RES = ROOT / "results"; RES.mkdir(exist_ok=True)
COLORS = [(230, 159, 0), (213, 94, 0), (0, 114, 178), (0, 158, 115)]  # RGB, une couleur par classe


def lire_labels(split):
    out = {}
    for f in sorted((DATASET / "labels" / split).glob("*.txt")):
        out[f.stem] = [list(map(float, l.split())) for l in f.read_text().split("\n") if l.strip()]
    return out


def main():
    stats = {}
    box_area = defaultdict(list)
    counts = {}
    for split in ["train", "val", "test"]:
        lab = lire_labels(split)
        c = Counter(int(b[0]) for bs in lab.values() for b in bs)
        img_c = Counter(int(cl) for bs in lab.values() for cl in {b[0] for b in bs})
        counts[split] = [c[i] for i in range(4)]
        stats[split] = {"images": len(lab), "boites": sum(c.values()),
                        "boites_par_classe": {CLASSES[i]: c[i] for i in range(4)},
                        "images_par_classe": {CLASSES[i]: img_c[i] for i in range(4)},
                        "boites_par_image_max": max(len(b) for b in lab.values())}
        for bs in lab.values():
            for b in bs:
                box_area[int(b[0])].append(np.sqrt(b[3] * b[4]))   # côté relatif équivalent
    # taille relative des objets
    stats["taille_relative_mediane"] = {CLASSES[i]: float(np.median(box_area[i])) for i in range(4)}
    allv = np.concatenate([box_area[i] for i in range(4)])
    stats["part_petits_objets(<0.1)"] = float((allv < 0.1).mean())
    stats["part_objets_tous"] = len(allv)
    (RES / "eda.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))

    # Figure : boîtes par classe et par découpage
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(4); w = 0.26
    for k, (split, col) in enumerate(zip(["train", "val", "test"], ["#2a6fdb", "#7aa6ec", "#c4d6f5"])):
        ax.bar(x + (k - 1) * w, counts[split], w, label=split, color=col)
        for xi, v in zip(x + (k - 1) * w, counts[split]):
            ax.text(xi, v + 4, str(v), ha="center", fontsize=8)
    ax.set_xticks(x, CLASSES); ax.set_ylabel("Nombre de boîtes")
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False)
    ax.set_title("Répartition des objets annotés par classe")
    fig.tight_layout(); fig.savefig(FIG / "fig_repartition_classes.png", dpi=160); plt.close(fig)

    # Figure : distribution de la taille relative
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.boxplot([box_area[i] for i in range(4)], tick_labels=CLASSES, showfliers=True)
    ax.axhline(0.1, ls="--", c="grey", lw=0.8); ax.text(4.4, 0.105, "0,1", fontsize=8, color="grey")
    ax.set_ylabel("√(aire boîte / aire image)")
    ax.set_title("Taille relative des objets par classe")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "fig_taille_objets.png", dpi=160); plt.close(fig)

    # Mosaïque de 8 exemples annotés (train)
    lab = lire_labels("train"); keys = sorted(lab)[::len(lab) // 8][:8]
    fig, axs = plt.subplots(2, 4, figsize=(12, 6.2))
    for ax, k in zip(axs.ravel(), keys):
        img = cv2.cvtColor(cv2.imread(str(next(p for p in lister_images(DATASET / "images" / "train") if p.stem == k))), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        for c, xc, yc, bw, bh in lab[k]:
            x1, y1 = int((xc - bw / 2) * w), int((yc - bh / 2) * h)
            x2, y2 = int((xc + bw / 2) * w), int((yc + bh / 2) * h)
            cv2.rectangle(img, (x1, y1), (x2, y2), COLORS[int(c)], 2)
            cv2.putText(img, CLASSES[int(c)], (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLORS[int(c)], 1)
        ax.imshow(img); ax.set_title(k, fontsize=9); ax.axis("off")
    fig.tight_layout(); fig.savefig(FIG / "fig_exemples_annotes.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
