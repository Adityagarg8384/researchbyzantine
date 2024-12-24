# pylint: disable=too-many-locals
# pylint: disable-all

"""
high level support for doing this and that.
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras.models import load_model

# Load MNIST dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalize the images
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# Define a simple neural network model
model = keras.Sequential([
    keras.layers.Flatten(input_shape=(28, 28)),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dense(10, activation='softmax')
])

# Compile and train the model
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.fit(x_train, y_train, epochs=5)

# Select an image to attack
img = x_test[0:1]

# Create an adversarial image using a simple perturbation
epsilon = 0.1  # Perturbation factor
perturbation = np.sign(np.random.randn(*img.shape)) * epsilon  # Random perturbation
adversarial_img = img + perturbation  # Adding noise to the image

# Ensure pixel values are within the valid range
adversarial_img = np.clip(adversarial_img, 0, 1)

# Display the original and adversarial images
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.imshow(img[0], cmap='gray')
plt.title("Original Image")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(adversarial_img[0], cmap='gray')
plt.title("Adversarial Image")
plt.axis('off')
plt.show()

# Predict the labels for both images
original_pred = model.predict(img)
adversarial_pred = model.predict(adversarial_img)

print(f"Original prediction: {np.argmax(original_pred)}")
print(f"Adversarial prediction: {np.argmax(adversarial_pred)}")
