from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import cifar10
import numpy as np
import matplotlib.pyplot as plt

model = load_model("cnn_model.keras")

(_, _), (x_test, y_test) = cifar10.load_data()

x_test = x_test / 255.0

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

prediction = model.predict(x_test)

predicted_class = np.argmax(prediction[0])

print("Predicted Class : ", class_names[predicted_class])
print("Actual Class : ", class_names[y_test[0][0]])

plt.imshow(x_test[0])

plt.title(
  f"Predicted Class : {class_names[predicted_class]}, Actual Class : {class_names[y_test[0][0]]}"
)

plt.show()