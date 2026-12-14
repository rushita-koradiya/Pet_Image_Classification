# Pet Image Classification (Cat vs Dog)

> 🐱🐶 A deep learning project that classifies pet photos as **Cat** or **Dog** using a
> Convolutional Neural Network (CNN) built with TensorFlow/Keras, served through an
> interactive **Streamlit** web app. Upload images or use your webcam to get
> real-time predictions with confidence scores.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16%2B-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-CNN-D00000?logo=keras&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B?logo=streamlit&logoColor=white)
![Task](https://img.shields.io/badge/Task-Binary%20Classification-success)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Table of Contents

- [Overview](#overview)
- [Key Highlights](#-key-highlights)
- [Features](#features)
- [Dataset](#dataset)
- [Project Workflow](#project-workflow)
- [Model Architecture](#model-architecture)
- [ML Implementation](#-ml-implementation)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Future Improvements](#future-improvements)
- [License](#license)

---

## Overview

Distinguishing cats from dogs is a classic computer-vision problem. This project
trains a CNN from scratch on the PetImages dataset and exposes it as a simple web
app. Given an image, the model outputs the probability of the image being a **Dog**
(a value between 0 and 1); anything below the threshold is classified as **Cat**.

## ⭐ Key Highlights

| | |
|---|---|
| 🧠 **Model** | Custom CNN (3 Conv blocks → Dense → Sigmoid) |
| 🖼️ **Input** | `128 × 128 × 3` RGB images, rescaled to `[0, 1]` |
| ⚙️ **Training** | Adam (`lr = 1e-3`), binary cross-entropy, 15 epochs + early stopping |
| 🎯 **Task** | Binary classification — Cat vs Dog |
| 🌐 **App** | Streamlit — upload, camera, and model-info tabs |
| 📈 **Output** | Per-class confidence scores with adjustable threshold |

> 💡 **Best part:** the entire model can be rebuilt and retrained from the notebook,
> and it plugs straight into the Streamlit UI — no separate server needed.

## Features

- Custom CNN trained on 128×128 RGB images
- Data rescaled to `[0, 1]` before training
- Data augmentation and early stopping to reduce overfitting
- Streamlit app with three modes:
  - **Upload images** — classify one or many at once
  - **Camera** — take a photo and predict live
  - **Model info** — view architecture summary and training setup
- Adjustable decision threshold in the sidebar
- Per-class confidence displayed as progress bars

## Dataset

The model is trained on the **PetImages** dataset (Cat and Dog classes). Images are
resized to `128×128` with 3 (RGB) channels.

| Property      | Value                    |
| ------------- | ------------------------ |
| Classes       | Cat, Dog                 |
| Input size    | 128 × 128 × 3            |
| Task          | Binary classification    |
| Output        | Sigmoid (P(Dog))         |

> 📁 Place the dataset so that it contains `Cat/` and `Dog/` subfolders before training.

## Project Workflow

1. **Load images** from the `Cat/` and `Dog/` directories.
2. **Preprocess** — resize to `128×128`, rescale pixel values by `1/255`.
3. **Split** into training and validation sets.
4. **Train** the CNN with early stopping on validation loss.
5. **Save** the trained model as `cat_dog_cnn.keras`.
6. **Serve** predictions through the Streamlit app (`app.py`).

## Model Architecture

```
Input (128 × 128 × 3)
│
├── Rescaling(1/255)
├── Conv2D(32)  + MaxPooling2D
├── Conv2D(64)  + MaxPooling2D
├── Conv2D(128) + MaxPooling2D
├── Flatten
├── Dense(128)
├── Dropout(0.5)
└── Dense(1, activation="sigmoid")   → P(Dog)
```

- **Optimizer:** Adam (`lr = 1e-3`)
- **Loss:** Binary cross-entropy
- **Epochs:** 15 with early stopping
- **Class mapping:** `0 = Cat`, `1 = Dog`; output is `P(Dog)`

## 🚀 ML Implementation

The core of the project — building, compiling, training and saving the CNN. This is
the code that produces `cat_dog_cnn.keras` (what the Streamlit app loads).

### 1. Load the dataset

```python
import tensorflow as tf

IMG_SIZE = (128, 128)
BATCH_SIZE = 32

train_ds = tf.keras.utils.image_dataset_from_directory(
    "PetImages",                 # folder containing Cat/ and Dog/
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    "PetImages",
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
)

class_names = train_ds.class_names   # ['Cat', 'Dog']
print(class_names)
```

### 2. Optimize the input pipeline

```python
AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds   = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
```

### 3. Build the CNN model

```python
from tensorflow.keras import layers, models

model = models.Sequential([
    layers.Rescaling(1.0 / 255, input_shape=(128, 128, 3)),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),

    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(1, activation="sigmoid"),   # P(Dog)
])

model.summary()
```

### 4. Compile & train

```python
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True,
)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=15,
    callbacks=[early_stop],
)
```

### 5. Evaluate & save

```python
loss, acc = model.evaluate(val_ds)
print(f"Validation accuracy: {acc:.2%}")

model.save("cat_dog_cnn.keras")
```

### 6. Predict on a new image

```python
import numpy as np
from tensorflow.keras.utils import img_to_array, load_img

CLASS_NAMES = ("Cat", "Dog")

img = load_img("sample.jpg", target_size=(128, 128))
batch = np.expand_dims(img_to_array(img), axis=0)

prob_dog = float(model.predict(batch, verbose=0)[0][0])
label = CLASS_NAMES[1] if prob_dog >= 0.5 else CLASS_NAMES[0]

print(f"Prediction: {label} (P(Dog) = {prob_dog:.1%})")
```

> ✅ **Reproducibility:** the model is saved in the modern `.keras` format and loaded
> directly by `app.py`, so a fresh clone only needs the model file to run the demo.

## Tech Stack

- **Language:** Python 3
- **Deep Learning:** TensorFlow / Keras
- **Web App:** Streamlit
- **Image Processing:** Pillow (PIL), NumPy

## Getting Started

### Prerequisites

- Python 3.9+
- pip

### Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/rushita-koradiya/Pet_Image_Classification.git
   cd Pet_Image_Classification
   ```

2. (Recommended) Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

### Model file

The app loads a trained model named `cat_dog_cnn.keras` from the project root.
If it is not present, train it by running the notebook and saving the model with:

```python
model.save("cat_dog_cnn.keras")
```

## Usage

Run the Streamlit app:

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal, upload a cat/dog image (or use your
camera) and view the prediction and confidence scores. Adjust the **Dog threshold**
in the sidebar if you want to make the model more or less strict about predicting
"Dog".

## Project Structure

```
Pet_Image_Classification/
├── app.py                          # Streamlit web app
├── cat_dog_cnn.keras               # Trained CNN model (generated after training)
├── Pet_Image_Classification.ipynb  # Data prep, training & evaluation
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
└── .gitignore                      # Ignored files/artifacts
```

## Future Improvements

- Apply **transfer learning** (MobileNetV2, ResNet50) for higher accuracy
- Report Precision, Recall, F1-score and a confusion matrix
- Add data augmentation and hyperparameter tuning
- Export to TensorFlow Lite for mobile/edge inference
- Deploy the app publicly (Streamlit Community Cloud)
