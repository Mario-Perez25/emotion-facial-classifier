import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# =============================================
# Configuración de rutas
# =============================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "fer2013.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# =============================================
# 1. Cargar Dataset FER2013
# =============================================

data = pd.read_csv(DATA_PATH)

emotion_labels = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral"
}

train_data = data[data["Usage"] == "Training"]
test_data = data[data["Usage"] == "PublicTest"]

# =============================================
# 2. Preprocesamiento
# =============================================

def preprocess_images(df):
    images = []
    labels = df["emotion"].values

    for pixel_seq in df["pixels"]:
        img = np.array(pixel_seq.split(), dtype="float32").reshape(48, 48)
        img = np.stack([img] * 3, axis=-1)
        img = tf.image.resize(img, (224, 224))
        images.append(img.numpy() / 255.0)

    return np.array(images), tf.keras.utils.to_categorical(labels, 7)

X_train, y_train = preprocess_images(train_data)
X_test, y_test = preprocess_images(test_data)

# =============================================
# 3. Data Augmentation
# =============================================

datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True
)

datagen.fit(X_train)

# =============================================
# 4. Modelo con Transfer Learning
# =============================================

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)
base_model.trainable = False

x = GlobalAveragePooling2D()(base_model.output)
x = Dense(256, activation="relu")(x)
x = Dropout(0.3)(x)
outputs = Dense(7, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =============================================
# 5. Entrenamiento
# =============================================

EPOCHS = 20
BATCH_SIZE = 32

history = model.fit(
    datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
    validation_data=(X_test, y_test),
    epochs=EPOCHS
)

# =============================================
# 6. Guardar modelo
# =============================================

MODEL_PATH = os.path.join(MODEL_DIR, "emotion_detector.h5")
model.save(MODEL_PATH)

# =============================================
# 7. Evaluación
# =============================================

predictions = np.argmax(model.predict(X_test), axis=1)
y_true = np.argmax(y_test, axis=1)

print(classification_report(y_true, predictions))
print(confusion_matrix(y_true, predictions))

# =============================================
# 8. Guardar gráficas
# =============================================

plt.figure()
plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])
plt.title("Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Value")
plt.legend(["Train", "Validation"])
plt.savefig(os.path.join(RESULTS_DIR, "accuracy.png"))
plt.close()

plt.figure()
plt.plot(history.history["loss"])
plt.plot(history.history["val_loss"])
plt.title("Loss")
plt.xlabel("Epoch")
plt.ylabel("Value")
plt.legend(["Train", "Validation"])
plt.savefig(os.path.join(RESULTS_DIR, "loss.png"))
plt.close()
