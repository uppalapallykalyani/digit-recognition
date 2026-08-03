"""
Train a CNN to recognize handwritten digits (0-9) using the MNIST dataset.
Run this first: it downloads MNIST automatically and saves mnist_model.keras
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ---------------------------------------------------------
# 1. Load data
# MNIST = 70,000 grayscale images (28x28 px) of handwritten digits
# ---------------------------------------------------------
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
print(f"Training samples: {x_train.shape[0]}, Test samples: {x_test.shape[0]}")

# ---------------------------------------------------------
# 2. Preprocess
# Scale pixels from 0-255 to 0-1, and add a "channel" dimension
# (CNNs expect shape: height x width x channels)
# ---------------------------------------------------------
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

# ---------------------------------------------------------
# 3. Build the CNN
# Two convolution+pooling blocks to learn visual features,
# then dense layers to classify into 10 digit classes.
# ---------------------------------------------------------
model = keras.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, kernel_size=3, activation="relu"),
    layers.MaxPooling2D(pool_size=2),
    layers.Conv2D(64, kernel_size=3, activation="relu"),
    layers.MaxPooling2D(pool_size=2),
    layers.Flatten(),
    layers.Dropout(0.5),          # helps prevent overfitting
    layers.Dense(128, activation="relu"),
    layers.Dense(10, activation="softmax"),  # 10 output classes: digits 0-9
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# ---------------------------------------------------------
# 4. Train
# ~10 epochs gets you to ~99% test accuracy in a few minutes on CPU
# ---------------------------------------------------------
model.fit(
    x_train, y_train,
    batch_size=128,
    epochs=10,
    validation_split=0.1,
)

# ---------------------------------------------------------
# 5. Evaluate on unseen test data
# ---------------------------------------------------------
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"\nFinal test accuracy: {test_acc:.4f}")

# ---------------------------------------------------------
# 6. Save the trained model so app.py can load it
# ---------------------------------------------------------
model.save("mnist_model.keras")
print("Model saved as mnist_model.keras")
