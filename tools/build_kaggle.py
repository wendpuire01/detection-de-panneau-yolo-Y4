"""Construit le notebook Kaggle tout-en-un : il écrit les scripts de src/ et app/, puis enchaîne
toutes les étapes du projet Y4 sur le jeu Kaggle andrewmvd/road-sign-detection (GPU)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
n = nbf.v4.new_notebook()
n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
C = n.cells
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# Projet Y4 – Détection des panneaux routiers avec YOLO11n (notebook Kaggle tout-en-un)

**Équipe :** DRABO Abdalah Amir · KOMI Muhammad Ramadan · KABORE Wend-puire Mahamadi

**Avant d'exécuter (panneau de droite de Kaggle) :**
1. *Add Input* → chercher **road-sign-detection** (auteur *andrewmvd*) → Add.
2. *Session options* → *Accelerator* : **GPU T4 x2** (ou P100) ; *Internet* : **On** (pour `pip` et les poids yolo11n.pt).
3. (Facultatif) ajouter un dataset Kaggle contenant **vos propres photos de rue** (.jpg/.png) : il sera détecté automatiquement.
4. *Run All*. Durée totale ≈ 15 à 20 min sur GPU.

Toutes les sorties (figures, JSON de résultats, poids, application prête à déployer) sont regroupées à la fin dans
`/kaggle/working/livrables_Y4.zip` (onglet *Output*).""")

code("!pip install -q ultralytics onnx onnxslim onnxruntime\n"
     "import os, sys, json, glob, shutil, subprocess\n"
     "from pathlib import Path\n"
     "PROJ = Path('/kaggle/working/projet-y4-panneaux')\n"
     "for d in ['src', 'app', 'data', 'models', 'figures', 'results']:\n"
     "    (PROJ / d).mkdir(parents=True, exist_ok=True)\n"
     "os.chdir(PROJ); sys.path.insert(0, str(PROJ / 'src'))\n"
     "import torch, ultralytics\n"
     "print('torch', torch.__version__, '| CUDA :', torch.cuda.is_available(), '| ultralytics', ultralytics.__version__)")

md("## 1. Scripts du projet (identiques au dossier `src/` du dépôt GitHub)")
for f in ["common.py", "voc_to_yolo.py", "split_dataset.py", "eda.py", "train.py", "compare_runs.py",
          "baseline_coco.py", "evaluate.py", "seuil_f1.py", "benchmark_cpu.py", "test_hors_jeu.py", "video_demo.py"]:
    code(f"%%writefile src/{f}\n" + (ROOT / "src" / f).read_text())
for f in ["app.py", "requirements.txt", "packages.txt", "README.md"]:
    code(f"%%writefile app/{f}\n" + (ROOT / "app" / f).read_text())

md("## 2. Données : conversion Pascal VOC → YOLO puis découpage 70 / 20 / 10 (graine 42)")
code("ann = [p for p in glob.glob('/kaggle/input/**/annotations', recursive=True) if os.path.isdir(p)]\n"
     "assert ann, \"Jeu introuvable : ajouter le dataset andrewmvd/road-sign-detection (Add Input)\"\n"
     "SRC = Path(ann[0]).parent\n"
     "print('Jeu trouvé :', SRC, '|', len(os.listdir(SRC / 'images')), 'images,', len(os.listdir(SRC / 'annotations')), 'annotations')\n"
     "raw = PROJ / 'data' / 'raw_voc'\n"
     "if not raw.exists():\n"
     "    raw.mkdir(parents=True); os.symlink(SRC / 'images', raw / 'images'); os.symlink(SRC / 'annotations', raw / 'annotations')\n"
     "!python src/voc_to_yolo.py --src data/raw_voc --dst data/all_yolo\n"
     "!python src/split_dataset.py --src data/all_yolo --dst data/roadsign\n"
     "print(open('data/roadsign/data.yaml').read())")
code("# vérification visuelle de la conversion + exploration\n"
     "!python src/eda.py > /dev/null\n"
     "from IPython.display import Image, display\n"
     "print(json.dumps(json.load(open('results/eda.json')), indent=1, ensure_ascii=False)[:1500])\n"
     "for f in ['fig_exemples_annotes', 'fig_repartition_classes', 'fig_taille_objets']:\n"
     "    display(Image(f'figures/{f}.png', width=850))")

md("## 3. Entraînement : E1 (fliplr = 0,5, défaut) contre E2 (fliplr = 0, modèle retenu)\n\n"
   "Mêmes réglages sinon : YOLO11n pré-entraîné COCO, 416 px, 50 époques, lot 16, graine 42.\n"
   "Le retournement horizontal est désactivé dans E2 car les panneaux portent du texte (STOP), des chiffres "
   "(limitations) et des pictogrammes orientés : leur image miroir n'existe pas sur la route.")
code("!python src/train.py --name e2_yolo11n_nofliplr --fliplr 0.0 --epochs 50\n"
     "!python src/train.py --name e1_yolo11n_fliplr05 --fliplr 0.5 --epochs 50")
code("import compare_runs; display(compare_runs.main())\n"
     "display(Image('figures/fig_courbes_apprentissage.png', width=950))")

md("## 4. Évaluation sur le jeu de test (jamais utilisé pour régler)")
code("import baseline_coco\n"
     "print('Référence sans apprentissage (YOLO11n COCO, test) :')\n"
     "print(json.dumps(baseline_coco.main(), indent=1, ensure_ascii=False))")
code("!python src/evaluate.py --weights runs/e1_yolo11n_fliplr05/weights/best.pt --split test --tag e1 --no-errors > /dev/null\n"
     "!python src/evaluate.py --weights runs/e2_yolo11n_nofliplr/weights/best.pt --split val --tag e2 --no-errors > /dev/null\n"
     "!python src/evaluate.py --weights runs/e2_yolo11n_nofliplr/weights/best.pt --split test --tag e2 > /dev/null\n"
     "import pandas as pd\n"
     "rows = []\n"
     "for t in ['e1', 'e2']:\n"
     "    m = json.load(open(f'results/metrics_{t}_test.json'))\n"
     "    rows.append({'exp': t, 'P': m['precision'], 'R': m['recall'], 'mAP50': m['mAP50'], 'mAP50-95': m['mAP50-95']})\n"
     "display(pd.DataFrame(rows).round(3))\n"
     "m = json.load(open('results/metrics_e2_test.json'))\n"
     "display(pd.DataFrame(m['par_classe']).T.round(3))\n"
     "display(Image('figures/e2_test_confusion_matrix.png', width=600))")
code("# seuil de confiance optimal (F1 sur la VALIDATION), puis erreurs du test à ce seuil\n"
     "import seuil_f1; s = seuil_f1.main(); print(s)\n"
     "display(Image('figures/fig_f1_seuil_val.png', width=650))\n"
     "!python src/evaluate.py --weights runs/e2_yolo11n_nofliplr/weights/best.pt --split test --tag e2s --conf {s['seuil_optimal']} > /dev/null\n"
     "errs = json.load(open('results/erreurs_e2s_test.json'))\n"
     "display(pd.DataFrame(errs).drop(columns=['box']) if errs else 'aucune erreur')\n"
     "display(Image('figures/e2s_test_galerie_erreurs.png', width=950))")

md("## 5. Export ONNX et vitesses PyTorch / ONNX sur CPU")
code("!python src/benchmark_cpu.py --weights runs/e2_yolo11n_nofliplr/weights/best.pt > /dev/null\n"
     "b = json.load(open('results/benchmark_cpu.json'))\n"
     "print(b['machine'])\n"
     "display(pd.DataFrame({k: b[k] for k in ['pytorch', 'onnx']}).T.round(2))\n"
     "print(f\"Accélération ONNX : x{b['acceleration_onnx']:.2f} | tailles (Mo) : {b['taille_Mo']}\")")

md("## 6. Test sur vos propres photos de rue (hors jeu de données)\n\n"
   "Ajoutez un dataset Kaggle avec vos photos (nom libre) ; les images trouvées hors du jeu road-sign-detection sont copiées dans `data/photos_perso/`. "
   "Nommer les fichiers `stop-sign1.jpg`, `speed-limit1.jpg`, `crosswalk1.jpg`, `traffic-lights1.jpg` permet de vérifier automatiquement la classe attendue.")
code("perso = PROJ / 'data' / 'photos_perso'; perso.mkdir(parents=True, exist_ok=True)\n"
     "for f in glob.glob('/kaggle/input/**/*.*', recursive=True):\n"
     "    if f.lower().endswith(('.jpg', '.jpeg', '.png')) and not str(f).startswith(str(SRC)):\n"
     "        shutil.copy(f, perso)\n"
     "print(len(os.listdir(perso)), 'photo(s) personnelle(s)')\n"
     "import test_hors_jeu; hj = test_hors_jeu.main(); display(hj)\n"
     "if len(hj): display(Image('figures/fig_hors_jeu.png', width=950))")

md("## 7. Application prête à déployer sur Hugging Face Spaces + archive des livrables")
code("shutil.copy('runs/e2_yolo11n_nofliplr/weights/best.pt', 'app/best.pt')\n"
     "shutil.copy('runs/e2_yolo11n_nofliplr/weights/best.onnx', 'app/best.onnx')\n"
     "(PROJ / 'app' / 'exemples').mkdir(exist_ok=True)\n"
     "test_imgs = sorted((PROJ / 'data' / 'roadsign' / 'images' / 'test').iterdir())\n"
     "for p in test_imgs[:4]:\n"
     "    shutil.copy(p, PROJ / 'app' / 'exemples' / (p.stem + '.jpg' if p.suffix == '.jpg' else p.name))\n"
     "# test local de la fonction de l'application (sans lancer le serveur)\n"
     "!pip install -q gradio\n"
     "import importlib, cv2, time; sys.path.insert(0, str(PROJ / 'app'))\n"
     "import app as appli\n"
     "im = cv2.cvtColor(cv2.imread(str(test_imgs[0])), cv2.COLOR_BGR2RGB)\n"
     "t = []\n"
     "for _ in range(10):\n"
     "    t0 = time.perf_counter(); out = appli.detecter(im, 0.35); t.append(time.perf_counter() - t0)\n"
     "print(out[2], '| temps moyen :', round(1000 * sum(t[1:]) / 9), 'ms')")
code("shutil.make_archive('/kaggle/working/app_huggingface', 'zip', PROJ / 'app')\n"
     "for d in ['runs/e1_yolo11n_fliplr05', 'runs/e2_yolo11n_nofliplr']:\n"
     "    shutil.copytree(d, PROJ / 'results' / 'runs' / Path(d).name, dirs_exist_ok=True)\n"
     "shutil.copy('data/roadsign/data.yaml', 'results/data.yaml')\n"
     "for s in ['train', 'val', 'test']: shutil.copy(f'data/roadsign/{s}.txt', f'results/split_{s}.txt')\n"
     "tmp = Path('/kaggle/working/livrables_Y4'); shutil.rmtree(tmp, ignore_errors=True)\n"
     "for d in ['src', 'app', 'figures', 'results']: shutil.copytree(PROJ / d, tmp / d, ignore=shutil.ignore_patterns('__pycache__'))\n"
     "shutil.make_archive('/kaggle/working/livrables_Y4', 'zip', tmp)\n"
     "print('Télécharger dans l\\'onglet Output : livrables_Y4.zip (tout) et app_huggingface.zip (à déposer sur le Space)')")

nbf.write(n, ROOT / "notebooks" / "Kaggle_ProjetY4_tout_en_un.ipynb")
print("ok")
