import numpy as np
from tensorflow.keras.models import load_model
import streamlit as st
from PIL import Image

model = load_model("cnn_model.keras")

class_names = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

st.title("Image Classification (Cifar-10)")

st.write("Upload an image, CNN model will predict its class.")

file = st.file_uploader(
  "Choose image", type=["jpeg", "jpg", "png","webp"]
)

if file is not None:
  image = Image.open(file)

  st.image(image, caption="Uploaded Image")
  
  image = image.resize((32,32))
  # convert image to array
  image_arr = np.array(image)
  # normalize image brightness
  image_arr = image_arr/255.0

  image_arr = np.expand_dims(image_arr, axis=0)

  prediction = model.predict(image_arr)
  predicted_class = np.argmax(prediction)

  confidence = np.max(prediction)

  st.subheader(f"Predicted Class : {class_names[predicted_class]}")
  st.write(f"Confidence : {confidence*100:.2f}%")