"""
Flask web app: serves a page where you draw a digit on a canvas,
sends the drawing to /predict, and returns the model's guess.
Run train_model.py first to generate mnist_model.keras.
"""

import base64
import io

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image
from tensorflow import keras

app = Flask(__name__)

print("Loading model...")
model = keras.models.load_model("mnist_model.keras")
print("Model loaded.")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    # The canvas sends a base64 PNG string like "data:image/png;base64,...."
    image_data = data["image"].split(",")[1]
    image_bytes = base64.b64decode(image_data)
    img = Image.open(io.BytesIO(image_bytes)).convert("L")  # grayscale

    # Resize to MNIST's expected 28x28
    img = img.resize((28, 28))
    img_array = np.array(img).astype("float32") / 255.0

    # The canvas draws a dark stroke on a light background;
    # MNIST digits are light strokes on a dark background, so invert.
    img_array = 1.0 - img_array
    img_array = img_array.reshape(1, 28, 28, 1)

    prediction = model.predict(img_array, verbose=0)[0]
    digit = int(np.argmax(prediction))
    confidence = float(np.max(prediction))
    probabilities = {str(i): float(prediction[i]) for i in range(10)}

    return jsonify({
        "digit": digit,
        "confidence": confidence,
        "probabilities": probabilities,
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
