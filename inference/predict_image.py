import os
import cv2
import numpy as np
import tensorflow as tf

# =============================================
# Configuración de rutas
# =============================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "emotion_detector.h5")

# =============================================
# Emociones
# =============================================
emotion_labels = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral"
}

# =============================================
# Cargar modelo
# =============================================
model = tf.keras.models.load_model(MODEL_PATH)

# =============================================
# Preprocesamiento de imagen
# =============================================

def preprocess_image(image_path):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# =============================================
# Predicción
# =============================================

if __name__ == "__main__":
    image_path = input("Ingrese la ruta de la imagen: ")

    if not os.path.exists(image_path):
        print("La imagen no existe")
        exit()

    img = preprocess_image(image_path)
    predictions = model.predict(img)
    emotion_id = np.argmax(predictions)

    print(f"Emoción detectada: {emotion_labels[emotion_id]}")
