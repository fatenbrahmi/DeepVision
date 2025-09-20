import os

def detect_image(model, image_path, output_dir="outputs"):
    """
    Détecte les objets sur une image et sauvegarde le résultat.
    """
    if not os.path.exists(image_path):
        print(f"Image {image_path} introuvable !")
        return
    
    results = model.predict(image_path, save=True)
    print(f"Détection image terminée ! Résultat dans {results[0].plot()}")
