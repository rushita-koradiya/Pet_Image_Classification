# Pet Image Classification (Cat vs Dog)

A deep learning project that classifies pet photos as **Cat** or **Dog** using a
Convolutional Neural Network (CNN) built with TensorFlow/Keras, served through an
interactive **Streamlit** web app. Upload images or use your webcam to get
real-time predictions with confidence scores.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Dataset](#dataset)
- [Project Workflow](#project-workflow)
- [Model Architecture](#model-architecture)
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

> Place the dataset so that it contains `Cat/` and `Dog/` subfolders before training.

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
├── app.py                      # Streamlit web app
├── cat_dog_cnn.keras           # Trained CNN model (generated after training)
├── Pet_Image_Classification.ipynb  # Data prep, training & evaluation
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
└── .gitignore                  # Ignored files/artifacts
```

## Future Improvements

- Apply **transfer learning** (MobileNetV2, ResNet50) for higher accuracy
- Report Precision, Recall, F1-score and a confusion matrix
- Add data augmentation and hyperparameter tuning
- Export to TensorFlow Lite for mobile/edge inference
- Deploy the app publicly (Streamlit Community Cloud)

## License

MIT License — see the repository for details.
