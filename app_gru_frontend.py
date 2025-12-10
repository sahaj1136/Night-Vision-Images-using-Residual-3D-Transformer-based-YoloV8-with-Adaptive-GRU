"""
Flask frontend for single-image GRU classification.
- Trains a small GRU on Image.npy/Target.npy at startup (default 5 epochs).
- Upload an image and get back the predicted class (index + optional name).

Usage:
  $classes = (Get-Content .\dataset_classes.txt) -join ','
  python app_gru_frontend.py --host 127.0.0.1 --port 5000 --epochs 20 \
      --image-npy Image.npy --target-npy Target.npy --class-names "$classes"

Requires: flask, opencv-python, numpy, tensorflow/keras.
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify, render_template_string
from keras.layers import Dense, Dropout, GRU
from keras.models import Sequential, load_model

# Fix seeds for deterministic runs
SEED = 0
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


def load_dataset(img_path="Image.npy", tgt_path="Target.npy"):
    imgs = np.load(img_path, allow_pickle=True)
    tgts = np.load(tgt_path, allow_pickle=True)
    return imgs, tgts


def preprocess(imgs, size=(48, 48)):
    proc = [cv2.resize(img, size) for img in imgs]
    proc = np.asarray(proc, dtype=np.float32) / 255.0
    flat = proc.reshape(proc.shape[0], -1)
    return flat


def build_gru(input_dim, output_dim):
    m = Sequential()
    m.add(GRU(units=10, return_sequences=False, input_shape=(1, input_dim), activation="tanh"))
    m.add(Dropout(0.0))  # deterministic
    m.add(Dense(output_dim, activation="softmax"))
    m.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return m


def predict_one(model, img_bgr, size=(48, 48)):
    img = cv2.resize(img_bgr, size).astype(np.float32) / 255.0
    flat = img.reshape(1, -1)
    flat = flat.reshape(1, 1, flat.shape[1])
    pred = model.predict(flat, verbose=0).reshape(1, -1)
    return pred


HTML_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>GRU Image Classifier</title>
  <style>
    :root {
      --bg: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
      --card: #0e131a;
      --accent: #4fd1c5;
      --accent-2: #7f5af0;
      --text: #e5e7eb;
      --muted: #9ca3af;
      --border: rgba(255,255,255,0.08);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 32px 16px;
      min-height: 100vh;
      font-family: "Segoe UI", "Inter", system-ui, -apple-system, sans-serif;
      color: var(--text);
      background-image: var(--bg);
      display: flex;
      justify-content: center;
      align-items: flex-start;
    }
    .card {
      width: 720px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 16px;
      box-shadow: 0 20px 50px rgba(0,0,0,0.35);
      padding: 24px;
    }
    h2 { margin: 0 0 12px; letter-spacing: 0.4px; }
    .sub { margin: 0 0 20px; color: var(--muted); font-size: 14px; }
    .row { margin: 12px 0; }
    .file {
      width: 100%;
      padding: 12px;
      border: 1px dashed var(--border);
      border-radius: 12px;
      background: rgba(255,255,255,0.02);
      color: var(--muted);
    }
    button {
      padding: 12px 20px;
      border: none;
      background: linear-gradient(135deg, var(--accent), var(--accent-2));
      color: #0b0f16;
      font-weight: 700;
      border-radius: 10px;
      cursor: pointer;
      transition: transform 120ms ease, box-shadow 120ms ease;
    }
    button:hover { transform: translateY(-1px); box-shadow: 0 10px 20px rgba(127,90,240,0.25); }
    button:disabled { opacity: 0.6; cursor: not-allowed; transform: none; box-shadow: none; }
    #preview {
      width: 100%;
      max-height: 360px;
      object-fit: contain;
      display: none;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: #11161f;
    }
    .result {
      margin-top: 16px;
      padding: 14px;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: rgba(255,255,255,0.04);
      font-family: "JetBrains Mono", "SFMono-Regular", Consolas, monospace;
      font-size: 13px;
      color: var(--text);
      white-space: pre-wrap;
    }
  </style>
</head>
<body>
  <div class="card">
    <h2>GRU Single-Image Classifier</h2>
    <p class="sub">Upload an image, we’ll train a tiny GRU on your dataset and predict the class.</p>
    <div class="row">
      <input class="file" type="file" id="fileInput" accept="image/*" />
    </div>
    <div class="row">
      <button id="btn" onclick="submit()">Predict</button>
    </div>
    <div class="row">
      <img id="preview"/>
    </div>
    <div class="result" id="result">Awaiting input…</div>
  </div>

  <script>
    const preview = document.getElementById('preview');
    const resultBox = document.getElementById('result');
    const btn = document.getElementById('btn');
    const fileInput = document.getElementById('fileInput');

    fileInput.addEventListener('change', (e) => {
      const file = e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (ev) => {
        preview.src = ev.target.result;
        preview.style.display = 'block';
      };
      reader.readAsDataURL(file);
      resultBox.textContent = 'Ready to predict…';
    });

    async function submit() {
      const file = fileInput.files[0];
      if (!file) {
        alert('Please choose an image first.');
        return;
      }
      btn.disabled = true;
      resultBox.textContent = 'Predicting…';
      const formData = new FormData();
      formData.append('image', file);
      try {
        const resp = await fetch('/predict', { method: 'POST', body: formData });
        const data = await resp.json();
        if (data.error) {
          resultBox.textContent = 'Error: ' + data.error;
        } else {
          const probs = JSON.stringify(data.probs);
          resultBox.innerHTML = 'Predicted class index: ' + data.class_idx +
            (data.class_name ? ' (' + data.class_name + ')' : '') +
            '\\nProbs: ' + probs;
        }
      } catch (err) {
        resultBox.textContent = 'Error: ' + err;
      } finally {
        btn.disabled = false;
      }
    }
  </script>
</body>
</html>
"""


def create_app(model, class_names=None):
    app = Flask(__name__)

    @app.route("/", methods=["GET"])
    def index():
        return render_template_string(HTML_TEMPLATE)

    @app.route("/predict", methods=["POST"])
    def predict():
        if "image" not in request.files:
            return jsonify({"error": "no file"}), 400
        file = request.files["image"]
        data = file.read()
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return jsonify({"error": "invalid image"}), 400
        pred = predict_one(model, img, size=(48, 48))
        class_idx = int(np.argmax(pred))
        class_name = class_names[class_idx] if class_names and len(class_names) > class_idx else None
        return jsonify(
            {
                "class_idx": class_idx,
                "class_name": class_name,
                "raw": pred.tolist(),
                "probs": pred.tolist(),
            }
        )

    return app


def main():
    parser = argparse.ArgumentParser(description="Flask frontend for GRU image classifier")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--image-npy", default="Image.npy")
    parser.add_argument("--target-npy", default="Target.npy")
    parser.add_argument("--model-path", default="gru_model.h5", help="Path to saved GRU model (will load if exists)")
    parser.add_argument("--class-names", help="Comma-separated class names matching Target.npy columns")
    args = parser.parse_args()

    if not Path(args.image_npy).exists() or not Path(args.target_npy).exists():
        raise FileNotFoundError("Image.npy/Target.npy not found. Run --prep-dataset first.")

    model = None
    if Path(args.model_path).exists():
        print(f"Loading pre-trained GRU from {args.model_path}")
        model = load_model(args.model_path)
    else:
        images, targets = load_dataset(args.image_npy, args.target_npy)
        images_flat = preprocess(images, size=(48, 48))
        model = build_gru(input_dim=images_flat.shape[1], output_dim=targets.shape[1])
        model.fit(images_flat.reshape(images_flat.shape[0], 1, images_flat.shape[1]), targets, epochs=args.epochs, verbose=0)
        model.save(args.model_path)
        print(f"Saved trained model to {args.model_path}")

    class_names = None
    if args.class_names:
        class_names = [c.strip() for c in args.class_names.split(",")]

    app = create_app(model, class_names)
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
