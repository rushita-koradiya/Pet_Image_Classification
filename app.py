from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import img_to_array

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "cat_dog_cnn.keras"
IMG_SIZE = (128, 128)
CLASS_NAMES = ("Cat", "Dog")


@st.cache_resource(show_spinner="Loading model...")
def get_model(path: str):
    return load_model(path)


def predict(model, image: Image.Image, threshold: float):
    image = image.convert("RGB").resize(IMG_SIZE)
    batch = np.expand_dims(img_to_array(image), axis=0)
    prob_dog = float(model.predict(batch, verbose=0)[0][0])
    label = CLASS_NAMES[1] if prob_dog >= threshold else CLASS_NAMES[0]
    return label, prob_dog


def show_prediction(model, image: Image.Image, name: str, threshold: float):
    label, prob_dog = predict(model, image, threshold)
    prob_cat = 1.0 - prob_dog
    with st.container(border=True):
        st.image(image, caption=name, width="stretch")
        st.markdown(f"### Prediction: {label}")
        st.progress(prob_dog, text=f"{CLASS_NAMES[1]}: {prob_dog:.1%}")
        st.progress(prob_cat, text=f"{CLASS_NAMES[0]}: {prob_cat:.1%}")
        st.caption(f"Confidence: {max(prob_dog, prob_cat):.1%}")


def main():
    st.set_page_config(page_title="Cat vs Dog CNN", layout="wide")

    st.title("Cat vs Dog Image Classifier")
    st.write(
        "Convolutional neural network trained on the PetImages dataset "
        "(128x128 RGB input, sigmoid output = probability of Dog)."
    )

    if not MODEL_PATH.exists():
        st.error(f"Model file not found: {MODEL_PATH}")
        st.stop()

    model = get_model(str(MODEL_PATH))

    with st.sidebar:
        st.header("Settings")
        threshold = st.slider(
            "Dog threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.01,
            help="Probability above this value is predicted as Dog.",
        )
        st.divider()
        st.caption(f"Model: {MODEL_PATH.name}")
        st.caption(f"Input size: {IMG_SIZE[0]}x{IMG_SIZE[1]}")

    tab_upload, tab_camera, tab_info = st.tabs(["Upload images", "Camera", "Model info"])

    with tab_upload:
        files = st.file_uploader(
            "Choose image(s)",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            accept_multiple_files=True,
        )
        if files:
            cols = st.columns(min(len(files), 3))
            for idx, file in enumerate(files):
                with cols[idx % len(cols)]:
                    show_prediction(model, Image.open(file), file.name, threshold)
        else:
            st.info("Upload one or more cat/dog images to get predictions.")

    with tab_camera:
        shot = st.camera_input("Take a photo")
        if shot is not None:
            show_prediction(model, Image.open(shot), "Camera photo", threshold)

    with tab_info:
        st.subheader("Architecture")
        lines = []
        model.summary(print_fn=lines.append)
        st.code("\n".join(lines), language="text")

        st.subheader("Classes")
        st.write(
            f"`0 = {CLASS_NAMES[0]}`, `1 = {CLASS_NAMES[1]}`. "
            "The model output is P(Dog)."
        )

        st.subheader("Training setup (from the notebook)")
        st.write(
            "Rescaling 1/255, Conv2D 32/64/128 with MaxPooling, Flatten, "
            "Dense 128 + Dropout 0.5, sigmoid output. Adam (lr=1e-3), "
            "binary crossentropy, 15 epochs with early stopping."
        )


if __name__ == "__main__":
    main()
