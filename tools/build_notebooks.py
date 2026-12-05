"""Génère les notebooks du projet (ils sont ensuite exécutés avec nbconvert)."""
from pathlib import Path

import nbformat as nbf

NB = Path(__file__).resolve().parents[1] / "notebooks"
NB.mkdir(exist_ok=True)

ENTETE = """import sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from common import CLASSES, DATASET, SEED
from IPython.display import Image, display
print("Racine du projet :", ROOT)"""


def nb(nom, cellules):
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for t, s in cellules:
        n.cells.append(nbf.v4.new_markdown_cell(s) if t == "md" else nbf.v4.new_code_cell(s))
    nbf.write(n, NB / nom)


nb("01_exploration_donnees.ipynb", [
    ("md", "# 01 – Préparation et exploration des données (projet Y4)\n\n"
           "Jeu **Road Sign Detection** (andrewmvd, Kaggle, licence CC0) : 877 images, 4 classes "
           "(`trafficlight`, `stop`, `speedlimit`, `crosswalk`), annotations Pascal VOC.\n\n"
           "Deux sources sont prises en charge :\n"
           "1. **Kaggle (VOC)** : `data/raw_voc/{images,annotations}` → conversion avec `src/voc_to_yolo.py` ;\n"
           "2. **miroir GitHub** (export Roboflow du même jeu, 875 images en 416×416, déjà au format YOLO) → `src/import_mirror.py`.\n\n"
           "Les expériences de ce dépôt ont été faites avec le miroir (Kaggle n'était pas accessible depuis la machine d'entraînement)."),
    ("code", ENTETE),
    ("code", "import os, subprocess\n"
             "raw_voc = ROOT / 'data' / 'raw_voc'\n"
             "all_yolo = ROOT / 'data' / 'all_yolo'\n"
             "if not all_yolo.exists():\n"
             "    if (raw_voc / 'annotations').exists():\n"
             "        from voc_to_yolo import convert; convert(raw_voc, all_yolo)\n"
             "    else:\n"
             "        import import_mirror; import_mirror.main(ROOT / 'data' / 'rds.zip', all_yolo)\n"
             "print(len(list((all_yolo / 'images').iterdir())), 'images au format YOLO')"),
    ("md", "## Conversion VOC → YOLO\n\nUne boîte VOC est donnée par ses coins en pixels `(xmin, ymin, xmax, ymax)` ; "
           "YOLO attend `classe xc yc w h` normalisés par la largeur et la hauteur de l'image. "
           "Test de la fonction sur un exemple :"),
    ("code", "from voc_to_yolo import voc_box_to_yolo\n"
             "# image 400x300, panneau de (100,50) à (180,150)\n"
             "print(voc_box_to_yolo(100, 50, 180, 150, 400, 300))  # attendu : (0.35, 0.333, 0.2, 0.333)"),
    ("md", "## Découpage train / val / test (70 / 20 / 10, graine 42)"),
    ("code", "if not (DATASET / 'data.yaml').exists():\n"
             "    import split_dataset; split_dataset.main(all_yolo, DATASET)\n"
             "for s in ['train', 'val', 'test']:\n"
             "    print(s, len(list((DATASET / 'images' / s).glob('*.jpg'))), 'images')\n"
             "print((DATASET / 'data.yaml').read_text())"),
    ("md", "## Exploration : répartition des classes et taille des objets"),
    ("code", "import eda; eda.main()"),
    ("code", "display(Image(str(ROOT / 'figures' / 'fig_repartition_classes.png'), width=650))"),
    ("code", "display(Image(str(ROOT / 'figures' / 'fig_taille_objets.png'), width=650))"),
    ("code", "display(Image(str(ROOT / 'figures' / 'fig_exemples_annotes.png'), width=900))"),
    ("md", "**Constats.** Le jeu est très déséquilibré : `speedlimit` représente environ 63 % des boîtes, "
           "`stop` moins de 8 %. Plus d'un tiers des objets ont un côté inférieur à 10 % de l'image (petits feux, "
           "panneaux lointains). Les images du miroir ont été étirées en 416×416 : on entraîne donc à `imgsz=416`."),
])

nb("02_entrainement.ipynb", [
    ("md", "# 02 – Entraînement de YOLO11n\n\n"
           "Deux entraînements identiques (YOLO11n pré-entraîné COCO, 416 px, 50 époques, lot 16, graine 42) "
           "qui ne diffèrent que par le **retournement horizontal** :\n\n"
           "| Expérience | fliplr | Rôle |\n|---|---|---|\n"
           "| E1 | 0,5 (défaut Ultralytics) | référence |\n| E2 | 0,0 | modèle retenu |\n\n"
           "**Pourquoi désactiver le retournement ?** Un miroir horizontal transforme « 50 » en un motif qui "
           "n'existe pas sur une route, inverse le texte STOP et le pictogramme du piéton, et inverse les flèches : "
           "le modèle apprendrait des panneaux impossibles. Les feux et le stop sont à peu près symétriques, "
           "mais les limitations de vitesse (63 % des objets) ne le sont pas.\n\n"
           "Sur CPU, chaque entraînement dure plus d'une heure (quelques minutes sur GPU Kaggle/Colab) ; la cellule ne relance pas un entraînement déjà terminé."),
    ("code", ENTETE),
    ("code", "from ultralytics import YOLO\n"
             "import torch\n"
             "DEVICE = '0' if torch.cuda.is_available() else 'cpu'\n"
             "EXP = {'e1_yolo11n_fliplr05': 0.5, 'e2_yolo11n_nofliplr': 0.0}\n"
             "for nom, fl in EXP.items():\n"
             "    if (ROOT / 'runs' / nom / 'weights' / 'best.pt').exists():\n"
             "        print(nom, ': déjà entraîné, résultats relus depuis runs/'); continue\n"
             "    YOLO(str(ROOT / 'models' / 'yolo11n.pt')).train(\n"
             "        data=str(DATASET / 'data.yaml'), epochs=50, imgsz=416, batch=16, device=DEVICE,\n"
             "        fliplr=fl, seed=SEED, deterministic=True, workers=2, amp=False,\n"
             "        project=str(ROOT / 'runs'), name=nom, exist_ok=True)"),
    ("md", "## Arguments d'entraînement effectivement utilisés (E2)"),
    ("code", "import yaml\n"
             "a = yaml.safe_load((ROOT / 'runs' / 'e2_yolo11n_nofliplr' / 'args.yaml').read_text())\n"
             "{k: a[k] for k in ['model', 'epochs', 'imgsz', 'batch', 'optimizer', 'lr0', 'fliplr', 'mosaic', 'hsv_h', 'hsv_s', 'hsv_v', 'scale', 'translate', 'seed', 'device']}"),
    ("md", "## Courbes d'apprentissage"),
    ("code", "import compare_runs; tab = compare_runs.main(); tab"),
    ("code", "display(Image(str(ROOT / 'figures' / 'fig_courbes_apprentissage.png'), width=900))"),
])

nb("03_evaluation.ipynb", [
    ("md", "# 03 – Évaluation sur le jeu de test\n\nLe jeu de test (88 images, 117 objets) n'a servi à aucun réglage."),
    ("code", ENTETE),
    ("md", "## Modèle de référence simple : YOLO11n COCO sans ré-entraînement\n\n"
           "COCO contient déjà `stop sign` et `traffic light` (mais ni limitation de vitesse ni passage piéton). "
           "On mesure ce que le modèle pré-entraîné obtient sur ces deux classes, sans apprentissage."),
    ("code", "import baseline_coco; base = baseline_coco.main(); base"),
    ("md", "## Métriques sur le test : E1 (fliplr 0,5) et E2 (fliplr 0)"),
    ("code", "import subprocess\n"
             "for tag, run in [('e1', 'e1_yolo11n_fliplr05'), ('e2', 'e2_yolo11n_nofliplr')]:\n"
             "    if not (ROOT / 'results' / f'metrics_{tag}_test.json').exists():\n"
             "        subprocess.run([sys.executable, str(ROOT / 'src' / 'evaluate.py'), '--weights',\n"
             "                        str(ROOT / 'runs' / run / 'weights' / 'best.pt'), '--split', 'test', '--tag', tag], check=True)\n"
             "import pandas as pd\n"
             "rows = []\n"
             "for tag in ['e1', 'e2']:\n"
             "    m = json.loads((ROOT / 'results' / f'metrics_{tag}_test.json').read_text())\n"
             "    rows.append({'exp': tag, 'P': m['precision'], 'R': m['recall'], 'mAP50': m['mAP50'], 'mAP50-95': m['mAP50-95']})\n"
             "pd.DataFrame(rows).round(3)"),
    ("code", "m = json.loads((ROOT / 'results' / 'metrics_e2_test.json').read_text())\n"
             "pd.DataFrame(m['par_classe']).T.round(3)"),
    ("md", "## Matrice de confusion (E2, test)"),
    ("code", "display(Image(str(ROOT / 'figures' / 'e2_test_confusion_matrix.png'), width=600))"),
    ("md", "## Choix du seuil de confiance (courbe F1, validation)\n\nLe seuil est choisi sur la **validation**, pas sur le test."),
    ("code", "import seuil_f1; s = seuil_f1.main(); s"),
    ("code", "display(Image(str(ROOT / 'figures' / 'fig_f1_seuil_val.png'), width=650))"),
    ("md", "## Erreurs commentées (E2, test, seuil 0,25)"),
    ("code", "errs = json.loads((ROOT / 'results' / 'erreurs_e2_test.json').read_text())\n"
             "pd.DataFrame(errs).drop(columns=['box'])"),
    ("code", "display(Image(str(ROOT / 'figures' / 'e2_test_galerie_erreurs.png'), width=950))"),
    ("md", "## Test sur des photos hors jeu de données"),
    ("code", "import test_hors_jeu; hj = test_hors_jeu.main(); hj"),
    ("code", "display(Image(str(ROOT / 'figures' / 'fig_hors_jeu.png'), width=950))"),
])

nb("04_export_onnx_benchmark.ipynb", [
    ("md", "# 04 – Export ONNX et comparaison des vitesses sur CPU\n\n"
           "Même modèle (E2), mêmes 88 images de test, 416 px, lot de 1 image, 3 passages après échauffement."),
    ("code", ENTETE),
    ("code", "import subprocess\n"
             "if not (ROOT / 'results' / 'benchmark_cpu.json').exists():\n"
             "    subprocess.run([sys.executable, str(ROOT / 'src' / 'benchmark_cpu.py'), '--weights',\n"
             "                    str(ROOT / 'runs' / 'e2_yolo11n_nofliplr' / 'weights' / 'best.pt')], check=True)\n"
             "b = json.loads((ROOT / 'results' / 'benchmark_cpu.json').read_text())\n"
             "import pandas as pd\n"
             "print(b['machine'])\n"
             "pd.DataFrame({k: b[k] for k in ['pytorch', 'onnx']}).T.round(2)"),
    ("code", "print(f\"Accélération ONNX / PyTorch : x{b['acceleration_onnx']:.2f}\")\n"
             "print('Taille des fichiers (Mo) :', {k: round(v, 2) for k, v in b['taille_Mo'].items()})"),
])

nb("05_bonus_video.ipynb", [
    ("md", "# 05 – Bonus : traitement d'une vidéo de conduite\n\n"
           "Vidéo de route publique (dépôt GitHub fredotran/traffic-sign-detector-yolov4, vidéo d'origine : "
           "chaîne YouTube The ALEX ELLIS Channel), hors jeu de données. On applique le modèle ONNX image par image."),
    ("code", ENTETE),
    ("code", "import video_demo; v = video_demo.main(); v"),
    ("code", "display(Image(str(ROOT / 'figures' / 'fig_video_frames.png'), width=950))"),
])
print("notebooks écrits dans", NB)
