from ultralytics import YOLO
from utils.image_utils import detect_image
from utils.video_utils import detect_video
import os

# Vérifier et créer le dossier outputs
if not os.path.exists("outputs"):
    os.makedirs("outputs")

# Charger le modèle
model = YOLO("models/yolov8n.pt")

# Détection sur une image
detect_image(model, "data/images/pets.jpg", "outputs")
detect_image(model, "data/images/fleurs.jpg", "outputs")

# Détection sur une vidéo
detect_video(model, "data/videos/testVideo.mp4", "outputs")
