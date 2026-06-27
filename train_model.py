from tensorflow.keras.datasets import cifar10
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten, Dense, Dropout
from tensorflow.keras.regularizers import l2

import numpy as np
import matplotlib.pyplot as plt

(x_train, y_train), (x_test, y_test) = cifar10.load_data()

# print("Training images : ", x_train.shape)
# print("Testing images : ", x_test.shape)

# print("Training labels shape:", y_train.shape)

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

# plt.imshow(x_train[0])

# plt.title(class_names[y_train[0][0]])

# plt.show()

# normalizing the pixels
x_train = x_train / 255.0
x_test = x_test / 255.0

# print(x_train[0].min(), x_train[0].max())

model = Sequential()

# added first convolution layer
model.add(
    Conv2D(32, 
           (3, 3), 
           activation="relu", 
           padding="same", 
           kernel_regularizer=l2(0.001)
    )
)

# Added maxpooling
model.add(MaxPooling2D((2, 2)))

# second convolution layer
model.add(
    Conv2D(
        64,
        (3, 3),
        activation="relu",
        padding="same",
        kernel_regularizer=l2(0.001),
    )
)


model.add(MaxPooling2D((2, 2)))

# convert 2d to 1d
model.add(Flatten())

# dense layer
model.add(Dense(129, activation="relu"))

# dropout
model.add(Dropout(0.5))

# output layer
model.add(Dense(10, activation="softmax"))

model.build(input_shape=(None, 32, 32, 3))

model.summary()

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.fit(x_train,y_train, epochs=10, validation_data=(x_test,y_test))

test_loss, test_accuracy = model.evaluate(x_test,y_test)

print("Test Accuracy : ", test_accuracy)

predictions = model.predict(x_test)

print(predictions[0])

predicted_class = np.argmax(predictions[0])
print("Predicted Class : ", class_names[predicted_class])
print("Actual Class : ", class_names[y_test[0][0]])

plt.imshow(x_test[0])

plt.title(
  f"Predicted : {class_names[predicted_class]}, Actual : {class_names[y_test[0][0]]}"
)
plt.show()

model.save("cnn_model.keras")