
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import center_of_mass, shift

st.title("Handwritten Digit Recognition")
st.write("Upload an image of a handwritten digit (0-9)")

model = tf.keras.models.load_model("handwritten_digit_cnn.keras")

uploaded_file = st.file_uploader(
    "Upload Digit Image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("L")

    st.image(image, caption="Uploaded Image", width=250)

    # Convert dark strokes to white and background to black
    gray = np.array(image)
    binary = np.where(gray < 150, 255, 0).astype(np.uint8)

    # Find digit boundaries
    rows, cols = np.where(binary > 0)

    if len(rows) > 0:
        cropped = binary[
            rows.min():rows.max()+1,
            cols.min():cols.max()+1
        ]

        # Resize while maintaining aspect ratio
        digit = Image.fromarray(cropped)
        digit.thumbnail((20, 20))

        canvas = Image.new("L", (28, 28), 0)
        x = (28 - digit.width) // 2
        y = (28 - digit.height) // 2
        canvas.paste(digit, (x, y))

        # Center the digit by its centre of mass
        arr = np.array(canvas, dtype=np.float32)
        cy, cx = center_of_mass(arr)

        if np.isfinite(cx) and np.isfinite(cy):
            arr = shift(
                arr,
                (13.5 - cy, 13.5 - cx),
                order=1,
                mode="constant",
                cval=0
            )

        arr = np.clip(arr, 0, 255) / 255.0
        img_array = arr.reshape(1, 28, 28, 1)

        st.image(
            arr,
            caption="Processed 28x28 Image",
            width=200
        )

        prediction = model.predict(img_array, verbose=0)
        digit = int(np.argmax(prediction))
        confidence = float(np.max(prediction)) * 100

        st.success(f"Predicted Digit: {digit}")
        st.write(f"Confidence: {confidence:.2f}%")

    else:
        st.error("Please upload a clear handwritten digit.")
