# Application web de détection des panneaux routiers (projet Y4, YOLO11n)
# Lancement local : python app.py puis ouvrir http://127.0.0.1:7860
import time
from pathlib import Path

import gradio as gr
from ultralytics import YOLO

ICI = Path(__file__).parent
# Le modèle ONNX est plus rapide sur CPU ; repli sur les poids PyTorch s'il est absent
POIDS = ICI / "best.onnx" if (ICI / "best.onnx").exists() else ICI / "best.pt"
modele = YOLO(str(POIDS), task="detect")
NOMS_FR = {"trafficlight": "feu tricolore", "stop": "stop",
           "speedlimit": "limitation de vitesse", "crosswalk": "passage piéton"}


def detecter(image, seuil):
    """Détecte les panneaux ; renvoie l'image annotée, un tableau des détections et un résumé."""
    if image is None:
        return None, [], ""
    t0 = time.perf_counter()
    # Gradio fournit l'image en RGB ; YOLO (comme OpenCV) attend du BGR : on inverse les canaux
    r = modele.predict(image[:, :, ::-1], conf=seuil, imgsz=416, device="cpu", verbose=False)[0]
    duree = (time.perf_counter() - t0) * 1000
    annotee = r.plot(line_width=2)[:, :, ::-1]          # BGR -> RGB pour l'affichage
    lignes = []
    for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy):
        nom = r.names[int(c)]
        x1, y1, x2, y2 = (int(v) for v in b)
        lignes.append([NOMS_FR.get(nom, nom), round(float(s), 2), f"({x1}, {y1}) – ({x2}, {y2})"])
    if not lignes:
        return annotee, [], f"Aucun panneau détecté (seuil {seuil:.2f}, {duree:.0f} ms)."
    comptes = {}
    for l in lignes:
        comptes[l[0]] = comptes.get(l[0], 0) + 1
    resume = ", ".join(f"{k} : {v}" for k, v in sorted(comptes.items()))
    return annotee, lignes, f"{len(lignes)} objet(s) détecté(s) -> {resume}  ·  {duree:.0f} ms sur CPU"


exemples = sorted(str(p) for p in (ICI / "exemples").glob("*.jpg"))
demo = gr.Interface(
    fn=detecter,
    inputs=[gr.Image(type="numpy", label="Photo de rue"),
            gr.Slider(0.05, 0.95, value=0.35, step=0.05, label="Seuil de confiance")],
    outputs=[gr.Image(label="Détections"),
             gr.Dataframe(headers=["Classe", "Confiance", "Boîte (x1, y1) – (x2, y2)"], label="Détail"),
             gr.Textbox(label="Résumé")],
    examples=[[e, 0.35] for e in exemples],
    title="Détection des panneaux routiers (YOLO11n)",
    description=("Déposer une photo de rue : le modèle YOLO11n entraîné sur le jeu Road Sign Detection "
                 "encadre et nomme les feux tricolores, panneaux stop, limitations de vitesse et passages piétons. "
                 "Projet Y4, Master 2."),
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
