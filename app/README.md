---
title: Detection des panneaux routiers (YOLO11n)
emoji: 🚦
colorFrom: gray
colorTo: red
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
---

# Détection des panneaux routiers avec YOLO11n (projet Y4)

Déposer une photo de rue : l'application encadre et nomme les feux tricolores (`trafficlight`),
panneaux stop (`stop`), limitations de vitesse (`speedlimit`) et passages piétons (`crosswalk`).

Fichiers : `app.py` (application Gradio), `best.onnx` (modèle exporté, utilisé en priorité),
`best.pt` (poids PyTorch, repli), `requirements.txt`, `packages.txt`, `exemples/`.

Lancement local : `pip install gradio ultralytics onnxruntime` puis `python app.py`.
