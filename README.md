# Handwritten Digit Recognizer

A complete beginner-friendly ML project: train a CNN on the MNIST dataset,
then draw digits in a web app and get live predictions.

## Project structure

```
digit-recognition/
├── train_model.py       # Trains the CNN and saves mnist_model.keras
├── app.py                # Flask server + prediction API
├── templates/
│   └── index.html        # Canvas UI (draw a digit, see the prediction)
├── requirements.txt
└── README.md
```

## Setup

1. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Step 1 — Train the model

```bash
python train_model.py
```

This downloads MNIST automatically (needs internet the first time),
trains a CNN for 10 epochs (a few minutes on a normal laptop CPU),
and saves `mnist_model.keras` in the project folder.

You should see test accuracy around **98-99%**.

## Step 2 — Run the web app

```bash
python app.py
```

Then open **http://localhost:5000** in your browser.

Draw a digit with your mouse (or finger on mobile/touch), click **Predict**,
and you'll see:
- The predicted digit
- The model's confidence
- A bar chart of probabilities for all 10 digits

## How it works

- **Model**: A small convolutional neural network (2 conv+pool blocks,
  then dense layers) trained on 60,000 labeled digit images.
- **Preprocessing**: Your canvas drawing gets resized to 28x28 pixels,
  converted to grayscale, and color-inverted to match MNIST's format
  (white digit on black background) before being fed to the model.
- **Serving**: Flask loads the saved model once at startup and exposes
  a `/predict` endpoint that the browser calls via JavaScript `fetch`.

## Ideas to extend this project

- **Improve accuracy**: add batch normalization, data augmentation
  (random rotation/shift), or a deeper network.
- **Better handling of your own handwriting**: MNIST digits are neatly
  centered — try adding center-of-mass cropping/centering to the
  preprocessing step so off-center drawings predict better.
- **Deploy it**: host on Render, Railway, or PythonAnywhere so others can
  try it without running it locally.
- **Show a live histogram** that updates as you draw, using an
  onmouseup debounce instead of only predicting on button click.
- **Swap in EMNIST** to also recognize handwritten letters.

## Troubleshooting

- `mnist_model.keras` not found → run `train_model.py` first.
- Predictions look random/wrong → make sure your stroke is thick and
  roughly centered in the canvas; very thin or off-center strokes
  confuse the model since MNIST digits are bold and centered.
