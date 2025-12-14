# 😃 Clasificador de Emociones Faciales con Deep Learning

Proyecto académico desarrollado como parte del **Técnico en Programación de Algoritmos con Inteligencia Artificial**.

El sistema es capaz de **reconocer emociones faciales básicas** a partir de imágenes y video en tiempo real, utilizando **Redes Neuronales Convolucionales (CNN)** y **Transfer Learning** con **MobileNetV2**.

---

## 📌 Objetivo del proyecto

Desarrollar un modelo de inteligencia artificial que clasifique expresiones faciales humanas en las siguientes emociones:

- Angry 😠
- Disgust 🤢
- Fear 😨
- Happy 😀
- Sad 😢
- Surprise 😲
- Neutral 😐

El proyecto cubre **todo el pipeline de Machine Learning**, desde el entrenamiento hasta el uso del modelo en tiempo real.

---

## 🧠 Tecnologías utilizadas

- **Python 3.10**
- **TensorFlow / Keras**
- **MobileNetV2 (Transfer Learning)**
- **OpenCV** (detección de rostros)
- **NumPy & Pandas**
- **Matplotlib**
- **Scikit-learn**

---

## 📂 Estructura del proyecto

```
emotion-facial-classifier/
│
├── data/
│   └── raw/                # Dataset FER2013 (no incluido)
│
├── training/
│   └── train.py            # Entrenamiento del modelo
│
├── inference/
│   ├── predict_image.py    # Predicción en imágenes
│   └── camera_emotions.py  # Predicción en tiempo real con webcam
│
├── models/
│   └── emotion_detector.h5 # Modelo entrenado
│
├── results/                # Gráficas de entrenamiento
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📊 Dataset

Se utiliza el dataset **FER2013**, disponible en Kaggle:

- Imágenes en escala de grises (48x48)
- 7 clases de emociones

⚠️ El dataset **no se incluye en el repositorio** por su tamaño.

Debe ubicarse en:

```
data/raw/fer2013.csv
```

---

## ⚙️ Instalación

1. Clonar el repositorio:

```bash
git clone https://github.com/tu_usuario/emotion-facial-classifier.git
cd emotion-facial-classifier
```

2. Crear entorno virtual (opcional pero recomendado):

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

3. Instalar dependencias:

```bash
pip install -r requirements.txt
```

---

## 🏋️ Entrenamiento del modelo

Ejecutar desde la raíz del proyecto:

```bash
python training/train.py
```

Al finalizar:

- Se guarda el modelo en `models/emotion_detector.h5`
- Se generan gráficas en `results/`

---

## 🖼️ Predicción en imágenes

```bash
python inference/predict_image.py
```

Ingresar la ruta de la imagen cuando el programa lo solicite.

---

## 🎥 Reconocimiento en tiempo real (Webcam)

```bash
python inference/camera_emotions.py
```

- Detecta rostros
- Clasifica emociones en tiempo real
- Presionar **Q** para salir

---

## 📈 Resultados

El modelo alcanza un desempeño aceptable para un proyecto académico, considerando:

- Dataset balanceado
- Uso de Transfer Learning
- Data Augmentation

Las métricas incluyen:
- Accuracy
- Loss
- Matriz de confusión

---

## 📚 Conceptos aplicados

- Redes Neuronales Convolucionales (CNN)
- Transfer Learning
- Data Augmentation
- Clasificación multiclase
- Inferencia en tiempo real
- Visión por Computador
- Buenas prácticas de Machine Learning

---

## 👨‍💻 Autor

**Mario Alejandro Pérez Jaramillo**  
Ingeniero Electrónico – Analista Junior de Sistemas  

Proyecto académico – Técnico en IA

---

## 🚀 Estado del proyecto

✔ Entrenamiento completo  
✔ Inferencia con imágenes  
✔ Inferencia en tiempo real  
✔ Estructura profesional para GitHub

