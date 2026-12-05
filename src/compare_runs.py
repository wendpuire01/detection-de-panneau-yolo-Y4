"""Compare les courbes d'apprentissage des expériences et produit le tableau des expériences."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import ROOT

RUNS = {"E1 fliplr=0,5": "e1_yolo11n_fliplr05", "E2 fliplr=0": "e2_yolo11n_nofliplr"}
COUL = {"E1 fliplr=0,5": "#9aa5b1", "E2 fliplr=0": "#2a6fdb"}


def main():
    dfs = {k: pd.read_csv(ROOT / "runs" / v / "results.csv") for k, v in RUNS.items()}
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    for k, d in dfs.items():
        axs[0].plot(d["epoch"], d["train/box_loss"], c=COUL[k], label=f"{k} train")
        axs[0].plot(d["epoch"], d["val/box_loss"], c=COUL[k], ls="--", label=f"{k} val")
        axs[1].plot(d["epoch"], d["metrics/mAP50(B)"], c=COUL[k], label=k)
        axs[2].plot(d["epoch"], d["metrics/mAP50-95(B)"], c=COUL[k], label=k)
    for ax, t in zip(axs, ["Perte de localisation (box)", "mAP50 (validation)", "mAP50-95 (validation)"]):
        ax.set_title(t, fontsize=10); ax.set_xlabel("époque"); ax.spines[["top", "right"]].set_visible(False)
    axs[0].legend(fontsize=7, frameon=False); axs[1].legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "fig_courbes_apprentissage.png", dpi=160); plt.close(fig)

    rows = []
    for k, d in dfs.items():
        i = d["metrics/mAP50-95(B)"].idxmax()     # Ultralytics garde best.pt selon 0,1·mAP50 + 0,9·mAP50-95
        fit = 0.1 * d["metrics/mAP50(B)"] + 0.9 * d["metrics/mAP50-95(B)"]
        i = fit.idxmax()
        rows.append({"expérience": k, "époques": int(d["epoch"].max()), "meilleure époque": int(d.loc[i, "epoch"]),
                     "P val": d.loc[i, "metrics/precision(B)"], "R val": d.loc[i, "metrics/recall(B)"],
                     "mAP50 val": d.loc[i, "metrics/mAP50(B)"], "mAP50-95 val": d.loc[i, "metrics/mAP50-95(B)"],
                     "durée (min)": d["time"].max() / 60})
    tab = pd.DataFrame(rows).round(3)
    (ROOT / "results" / "experiences_val.json").write_text(tab.to_json(orient="records", force_ascii=False, indent=2))
    return tab


if __name__ == "__main__":
    print(main())
