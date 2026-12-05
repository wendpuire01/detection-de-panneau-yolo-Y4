"""Rassemble tous les résultats chiffrés dans results/summary.json (lu par le générateur du rapport)."""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def lire(n):
    p = R / n
    return json.loads(p.read_text()) if p.exists() else None


s = {k: lire(f) for k, f in {
    "eda": "eda.json", "exp_val": "experiences_val.json", "e1_test": "metrics_e1_test.json",
    "e2_test": "metrics_e2_test.json", "e2_val": "metrics_e2_val.json", "baseline": "baseline_coco_test.json",
    "seuil": "seuil_f1_val.json", "bench": "benchmark_cpu.json", "hors_jeu": "hors_jeu.json",
    "video": "video_demo.json", "app": "app_test.json", "e2_test_seuil": "metrics_e2s_test.json"}.items()}
s["erreurs_e2"] = lire("erreurs_e2_test.json")
(R / "summary.json").write_text(json.dumps(s, indent=1, ensure_ascii=False))
for sp in ["train", "val", "test"]:
    f = ROOT / "data" / "roadsign" / f"{sp}.txt"
    if f.exists():
        shutil.copy2(f, R / f"split_{sp}.txt")
print("ok", [k for k, v in s.items() if v is None])
