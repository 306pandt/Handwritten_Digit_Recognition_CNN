import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.title("Handwritten Digit Recognition")
st.write("Upload an image of a handwritten digit (0-9)")

model = tf.keras.models.load_model("handwritten_digit_cnn.keras")

uploaded_file = st.file_uploader(
    "Upload Digit Image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("L")

    # Convert dark digit into white pixels
    gray = np.array(image)
    binary = np.where(gray < 150, 255, 0).astype(np.uint8)

    digit_image = Image.fromarray(binary)

    # Crop digit from background
    bbox = digit_image.getbbox()

    if bbox:
        digit_image = digit_image.crop(bbox)
        digit_image.thumbnail((20, 20))

        # Center digit on 28x28 black canvas
        canvas = Image.new("L", (28, 28), 0)
        x = (28 - digit_image.width) // 2
        y = (28 - digit_image.height) // 2
        canvas.paste(digit_image, (x, y))

        img_array = np.array(canvas) / 255.0
        img_array = img_array.reshape(1, 28, 28, 1)

        prediction = model.predict(img_array)
        digit = np.argmax(prediction)

        st.image(uploaded_file, caption="Uploaded Image")
        st.success(f"Predicted Digit: {digit}")
        st.write(
            f"Confidence: {np.max(prediction) * 100:.2f}%"
        )
    else:
        st.error("Please upload a clear digit image.")
