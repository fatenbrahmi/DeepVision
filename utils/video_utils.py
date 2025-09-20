import os
import cv2

def detect_video(model, video_path, output_dir="outputs"):
    """
    Détecte les objets sur une vidéo et sauvegarde le résultat.
    """
    if not os.path.exists(video_path):
        print(f"Vidéo {video_path} introuvable !")
        return
    
    results = model.predict(video_path, save=True)
    print(f"Détection vidéo terminée ! Résultat sauvegardé dans 'runs/detect/predict/'")
