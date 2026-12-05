"""Export ONNX puis comparaison des vitesses PyTorch (.pt) et ONNX Runtime sur CPU,
et vérification que l'export ne dégrade pas la précision (mAP50 test des deux formats).

Utilisation :
    python src/benchmark_cpu.py --weights runs/e2_yolo11n_nofliplr/weights/best.pt
"""
import argparse
import json
import platform
import statistics
import time

import cv2
import onnxruntime
import torch
from ultralytics import YOLO

from common import DATASET, ROOT, lister_images


def chrono(model, imgs, imgsz, runs=3):
    for im in imgs[:5]:                                   # échauffement
        model.predict(im, imgsz=imgsz, device="cpu", verbose=False)
    t = []
    for _ in range(runs):
        for im in imgs:
            t0 = time.perf_counter()
            model.predict(im, imgsz=imgsz, device="cpu", verbose=False)
            t.append((time.perf_counter() - t0) * 1000)
    return {"moyenne_ms": statistics.mean(t), "mediane_ms": statistics.median(t),
            "ecart_type_ms": statistics.stdev(t), "images_par_s": 1000 / statistics.mean(t)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--imgsz", type=int, default=416)
    a = p.parse_args()

    pt = YOLO(a.weights)
    onnx_path = pt.export(format="onnx", imgsz=a.imgsz, opset=17, simplify=True, dynamic=False)
    onnx = YOLO(onnx_path, task="detect")

    imgs = [cv2.imread(str(f)) for f in lister_images(DATASET / "images" / "test")]
    res = {"machine": {"cpu": platform.processor() or platform.machine(), "threads_torch": torch.get_num_threads(),
                       "torch": torch.__version__, "onnxruntime": onnxruntime.__version__},
           "images": len(imgs), "imgsz": a.imgsz,
           "pytorch": chrono(pt, imgs, a.imgsz), "onnx": chrono(onnx, imgs, a.imgsz)}
    for k, m in [("pytorch", pt), ("onnx", onnx)]:
        v = m.val(data=str(DATASET / "data.yaml"), split="test", imgsz=a.imgsz, batch=1, device="cpu",
                  plots=False, verbose=False, project=str(ROOT / "runs"), name=f"bench_{k}", exist_ok=True)
        res[k]["mAP50_test"] = float(v.box.map50); res[k]["mAP50-95_test"] = float(v.box.map)
    res["acceleration_onnx"] = res["pytorch"]["moyenne_ms"] / res["onnx"]["moyenne_ms"]
    import os
    res["taille_Mo"] = {"pt": os.path.getsize(a.weights) / 1e6, "onnx": os.path.getsize(onnx_path) / 1e6}
    (ROOT / "results" / "benchmark_cpu.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))
