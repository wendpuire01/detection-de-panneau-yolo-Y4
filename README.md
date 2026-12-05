# Projet Y4 – Détection des panneaux routiers avec YOLO11n

**Équipe :** DRABO Abdalah Amir · KOMI Muhammad Ramadan · KABORE Wend-puire Mahamadi — Master 2
**Application en ligne :** `https://huggingface.co/spaces/<utilisateur>/detection-panneaux` *(à compléter après déploiement)*
**Rapport :** `rapport/ProjetY4_Drabo_Komi_Kabore_rapport.pdf`

Détecter et localiser 4 classes dans des photos de rue : `trafficlight`, `stop`, `speedlimit`, `crosswalk`
(jeu Road Sign Detection, andrewmvd, 877 images, annotations Pascal VOC, licence CC0).

## Résultats (jeu de test, 88 images)

| Modèle | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| E1 – YOLO11n, fliplr = 0,5 | à compléter | | | |
| **E2 – YOLO11n, fliplr = 0 (retenu)** | à compléter | | | |

Objectif de l'énoncé : mAP50 de test ≥ 0,85. Indication : lors d'un premier essai sur CPU (miroir GitHub du jeu,
entraînement interrompu à l'époque 25 sur 30), E2 atteignait déjà P = 0,973, R = 0,930,
mAP50 = 0,952 et mAP50-95 = 0,767 sur le test.

## Procédure complète

### Option rapide : Kaggle (GPU gratuit), un seul notebook

1. Sur https://www.kaggle.com/code → *New Notebook* → *File > Import Notebook* →
   `notebooks/Kaggle_ProjetY4_tout_en_un.ipynb`.
2. Panneau de droite : *Add Input* → `andrewmvd/road-sign-detection` ; *Accelerator* : GPU T4 ; *Internet* : On.
3. (Facultatif mais demandé par l'énoncé) ajouter un dataset Kaggle avec **vos photos de rue**.
4. *Run All* (≈ 15–20 min). Télécharger dans *Output* : `livrables_Y4.zip` (figures, résultats JSON, runs)
   et `app_huggingface.zip` (application prête à déployer).

Ce que fait le notebook, dans l'ordre :

| Étape | Script | Sortie |
|---|---|---|
| 1. Conversion VOC → YOLO | `src/voc_to_yolo.py` | `data/all_yolo/` |
| 2. Découpage 70/20/10, graine 42, `data.yaml` | `src/split_dataset.py` | `data/roadsign/` |
| 3. Exploration (classes, tailles, exemples) | `src/eda.py` | `figures/fig_*.png`, `results/eda.json` |
| 4. Entraînement E1 (fliplr 0,5) et E2 (fliplr 0) | `src/train.py` | `runs/e1_*`, `runs/e2_*` |
| 5. Courbes et tableau des expériences | `src/compare_runs.py` | `figures/fig_courbes_apprentissage.png` |
| 6. Référence sans apprentissage (YOLO11n COCO) | `src/baseline_coco.py` | `results/baseline_coco_test.json` |
| 7. Évaluation par classe + matrice de confusion | `src/evaluate.py` | `results/metrics_*_test.json` |
| 8. Seuil optimal (F1 sur validation) + erreurs | `src/seuil_f1.py`, `src/evaluate.py --conf` | `figures/fig_f1_seuil_val.png`, galerie d'erreurs |
| 9. Export ONNX + vitesse PyTorch / ONNX sur CPU | `src/benchmark_cpu.py` | `results/benchmark_cpu.json` |
| 10. Test sur photos hors jeu | `src/test_hors_jeu.py` | `figures/fig_hors_jeu.png` |
| 11. Application Gradio + archive | `app/` | `app_huggingface.zip` |

### Option locale (Anaconda, Python 3.9–3.12)

```bash
pip install -r requirements.txt
# données : voir data/README.md (Kaggle ou miroir GitHub)
python src/voc_to_yolo.py --src data/raw_voc --dst data/all_yolo
python src/split_dataset.py
python src/eda.py
python src/train.py --name e2_yolo11n_nofliplr --fliplr 0.0
python src/train.py --name e1_yolo11n_fliplr05 --fliplr 0.5
python src/evaluate.py --weights runs/e2_yolo11n_nofliplr/weights/best.pt --split test --tag e2
python src/benchmark_cpu.py --weights runs/e2_yolo11n_nofliplr/weights/best.pt
```
Les notebooks `notebooks/01` à `05` reprennent les mêmes étapes en local (ils ne relancent pas un entraînement déjà fait).

### Déploiement sur Hugging Face Spaces (Gradio, CPU basic gratuit)

1. https://huggingface.co/new-space → nom `detection-panneaux`, SDK **Gradio**, *CPU basic*, Public.
2. *Files* → *Upload files* : contenu de `app_huggingface.zip` (`app.py`, `best.onnx`, `best.pt`,
   `requirements.txt`, `packages.txt`, `README.md`, `exemples/`) → *Commit*.
3. Attendre *Running*, tester avec les exemples puis vos photos, mettre le lien ici et dans le rapport.

L'application charge `best.onnx` (plus rapide sur CPU) et retombe sur `best.pt` s'il manque ; elle inverse
RGB → BGR avant la détection (Gradio fournit du RGB, YOLO attend du BGR).

## Pourquoi `fliplr = 0` ?

Le retournement horizontal (activé par défaut dans Ultralytics avec une probabilité de 0,5) produit des images
miroir : « 50 » devient un motif qui n'existe pas, le texte STOP est inversé, le pictogramme du passage piéton
et les flèches changent de sens. Les limitations de vitesse représentent environ 63 % des objets : on
désactive donc cette augmentation (E2) et on mesure l'effet contre la valeur par défaut (E1).

## Organisation du dépôt

```
├── README.md, requirements.txt, .gitignore
├── notebooks/   01 à 05 + Kaggle_ProjetY4_tout_en_un.ipynb
├── src/         scripts réutilisables (conversion, découpage, entraînement, évaluation, export)
├── app/         application Gradio déployée (app.py, requirements.txt, packages.txt, README.md, modèle)
├── figures/, results/   sorties des exécutions
├── rapport/     rapport .docx et .pdf
└── data/README.md       comment obtenir les données (non versionnées)
```

## Références

- A. Maranhão, *Road Sign Detection*, Kaggle, 2020 — https://www.kaggle.com/datasets/andrewmvd/road-sign-detection
- G. Jocher, J. Qiu, *Ultralytics YOLO11*, 2024 — https://github.com/ultralytics/ultralytics
- ONNX Runtime — https://onnxruntime.ai ; Gradio — https://www.gradio.app ; Hugging Face Spaces — https://huggingface.co/spaces
