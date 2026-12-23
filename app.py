
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps

st.title("Handwritten Digit Recognition")
st.write("Upload an image of a handwritten digit (0–9)")

model = tf.keras.models.load_model("handwritten_digit_cnn.keras")

uploaded_file = st.file_uploader("Upload Digit Image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("L")
    image = ImageOps.invert(image)
    image = image.resize((28, 28))

    img_array = np.array(image) / 255.0
    img_array = img_array.reshape(1, 28, 28, 1)

    prediction = model.predict(img_array)
    digit = np.argmax(prediction)

    st.image(uploaded_file, caption="Uploaded Image")
    st.success(f"Predicted Digit: {digit}")
    st.write(f"Confidence: {np.max(prediction)*100:.2f}%")
