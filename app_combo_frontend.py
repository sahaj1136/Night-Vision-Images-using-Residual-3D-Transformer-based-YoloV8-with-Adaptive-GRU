"""
Combined frontend: YOLO detections (4 classes) + GRU classification.
- Loads yolov3.weights once for detection (filtered to bus/cup/dog/dining table).
- Loads or trains a GRU on Image.npy/Target.npy for classification.
- Upload an image: shows original, detections (boxed), detections JSON, and GRU class prediction.
"""
import argparse
import base64
import random
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify, render_template_string
from keras.layers import Dense, Dropout, GRU
from keras.models import Sequential, load_model

from Model_yolov8_GRU import build_or_load_yolo_model, decode_netout, correct_yolo_boxes, do_nms

# YOLO constants
ANCHORS = [[116, 90, 156, 198, 373, 326], [30, 61, 62, 45, 59, 119], [10, 13, 16, 30, 33, 23]]
COLORS = [(64, 224, 208), (138, 43, 226), (255, 215, 0), (30, 144, 255)]
DEFAULT_CLASS_IDS = [5, 41, 16, 60]  # bus, cup, dog, dining table (COCO ids)
DEFAULT_CLASS_NAMES = ["bus", "cup", "dog", "dining table"]

# Fix seeds
SEED = 0
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

HTML = """<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>YOLO + GRU</title>
  <style>
    :root { --bg:#0f172a; --card:#0b1220; --text:#e2e8f0; --muted:#94a3b8; --accent:#38bdf8; --accent2:#a855f7; --border:rgba(255,255,255,0.08); }
    body { margin:0; padding:24px; min-height:100vh; font-family: "Segoe UI","Inter",system-ui,sans-serif; background: radial-gradient(circle at 20% 20%, rgba(56,189,248,0.08), transparent 25%), radial-gradient(circle at 80% 0%, rgba(168,85,247,0.08), transparent 25%), var(--bg); color:var(--text); display:flex; align-items:flex-start; justify-content:center; }
    .card { width: 820px; background: var(--card); border:1px solid var(--border); border-radius:16px; padding:20px; box-shadow:0 16px 40px rgba(0,0,0,0.35); }
    h2 { margin:0 0 8px; letter-spacing:0.3px; }
    p { margin:0 0 16px; color:var(--muted); }
    input[type=file] { width:100%; padding:12px; border:1px dashed var(--border); border-radius:12px; background:rgba(255,255,255,0.02); color:var(--muted); }
    button { margin-top:12px; padding:12px 18px; border:none; border-radius:10px; background:linear-gradient(135deg,var(--accent),var(--accent2)); color:#0b1220; font-weight:700; cursor:pointer; transition:transform 120ms ease, box-shadow 120ms ease; }
    button:hover { transform:translateY(-1px); box-shadow:0 12px 24px rgba(56,189,248,0.2); }
    button:disabled { opacity:0.6; cursor:not-allowed; transform:none; box-shadow:none; }
    .imgwrap { display:flex; gap:12px; flex-wrap:wrap; }
    .panel { flex:1 1 380px; }
    .label { color:var(--muted); margin-bottom:6px; }
    #preview, #boxed { width:100%; max-height:360px; object-fit:contain; border-radius:12px; border:1px solid var(--border); display:none; }
    .result { margin-top:14px; padding:12px; border-radius:12px; border:1px solid var(--border); background:rgba(255,255,255,0.04); font-family:"JetBrains Mono","SFMono-Regular",Consolas,monospace; font-size:13px; white-space:pre-wrap; }
  </style>
</head>
<body>
  <div class="card">
    <h2>YOLO + GRU</h2>
    <p>Upload an image to see YOLO detections (4 classes) and GRU class prediction.</p>
    <input type="file" id="fileInput" accept="image/*" />
    <button id="btn" onclick="submit()">Run</button>
    <div class="imgwrap">
      <div class="panel">
        <div class="label">Original</div>
        <img id="preview"/>
      </div>
      <div class="panel">
        <div class="label">Detections</div>
        <img id="boxed"/>
      </div>
    </div>
    <div class="result" id="result">Awaiting input…</div>
  </div>
  <script>
    const preview = document.getElementById('preview');
    const boxed = document.getElementById('boxed');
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
      resultBox.textContent = 'Ready…';
      boxed.style.display = 'none';
    });

    async function submit() {
      const file = fileInput.files[0];
      if (!file) { alert('Please choose an image first.'); return; }
      btn.disabled = true;
      resultBox.textContent = 'Running…';
      const formData = new FormData();
      formData.append('image', file);
      try {
        const resp = await fetch('/predict', { method:'POST', body: formData });
        const data = await resp.json();
        if (data.error) {
          resultBox.textContent = 'Error: ' + data.error;
        } else {
          resultBox.textContent = 'GRU class: ' + data.class_idx + (data.class_name ? ' (' + data.class_name + ')' : '') + '\\n' +
                                  'Detections: ' + JSON.stringify(data.detections || [], null, 2);
          if (data.image_b64) {
            boxed.src = 'data:image/png;base64,' + data.image_b64;
            boxed.style.display = 'block';
          }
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


def prepare_input(img_bgr, size=416):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_rgb = cv2.resize(img_rgb, (size, size))
    arr = img_rgb.astype("float32") / 255.0
    return np.expand_dims(arr, 0)


def filter_detections(boxes, class_ids, class_names, thresh, img_w, img_h, max_total=5):
    dets = []
    for box in boxes:
        for keep_idx, coco_idx in enumerate(class_ids):
            if coco_idx < len(box.classes) and box.classes[coco_idx] > thresh:
                xmin = int(max(0, min(box.xmin, img_w - 1)))
                xmax = int(max(0, min(box.xmax, img_w - 1)))
                ymin = int(max(0, min(box.ymin, img_h - 1)))
                ymax = int(max(0, min(box.ymax, img_h - 1)))
                if xmax <= xmin or ymax <= ymin:
                    continue
                dets.append(
                    {
                        "xmin": xmin,
                        "ymin": ymin,
                        "xmax": xmax,
                        "ymax": ymax,
                        "score": float(box.classes[coco_idx] * 100),
                        "label": class_names[keep_idx],
                    }
                )
    dets = sorted(dets, key=lambda d: d["score"], reverse=True)[:max_total]
    return dets


def build_gru(input_dim, output_dim):
    m = Sequential()
    m.add(GRU(units=10, return_sequences=False, input_shape=(1, input_dim), activation="tanh"))
    m.add(Dropout(0.0))
    m.add(Dense(output_dim, activation="softmax"))
    m.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return m


def preprocess_gru_image(img_bgr, size=(48, 48)):
    img = cv2.resize(img_bgr, size).astype(np.float32) / 255.0
    flat = img.reshape(1, -1)
    flat = flat.reshape(1, 1, flat.shape[1])
    return flat


def create_app(yolo_model, class_ids, class_names, gru_model, gru_class_names, thresh=0.6):
    app = Flask(__name__)

    @app.route("/", methods=["GET"])
    def index():
        return render_template_string(HTML)

    @app.route("/predict", methods=["POST"])
    def predict():
        if "image" not in request.files:
            return jsonify({"error": "no file"}), 400
        file = request.files["image"]
        data = file.read()
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return jsonify({"error": "invalid image"}), 400

        # YOLO
        inp = prepare_input(img, size=416)
        yhat = yolo_model.predict(inp, verbose=0)
        boxes = []
        for i in range(len(yhat)):
            boxes += decode_netout(yhat[i][0], ANCHORS[i], thresh, 416, 416)
        correct_yolo_boxes(boxes, img.shape[0], img.shape[1], 416, 416)
        do_nms(boxes, 0.5)
        filtered = filter_detections(boxes, class_ids, class_names, thresh, img.shape[1], img.shape[0], max_total=5)

        # Draw boxes
        drawn = img.copy()
        for det in filtered:
            color = COLORS[class_names.index(det["label"]) % len(COLORS)]
            cv2.rectangle(drawn, (det["xmin"], det["ymin"]), (det["xmax"], det["ymax"]), color, 2)
            label = f'{det["label"]} {det["score"]:.1f}%'
            cv2.putText(drawn, label, (det["xmin"], max(15, det["ymin"] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        _, buf = cv2.imencode(".png", drawn)
        b64 = base64.b64encode(buf).decode("utf-8")

        # GRU classification
        gru_inp = preprocess_gru_image(img, size=(48, 48))
        pred = gru_model.predict(gru_inp, verbose=0).reshape(1, -1)
        cls_idx = int(np.argmax(pred))
        cls_name = gru_class_names[cls_idx] if gru_class_names and len(gru_class_names) > cls_idx else None

        return jsonify(
            {
                "detections": filtered,
                "image_b64": b64,
                "class_idx": cls_idx,
                "class_name": cls_name,
                "probs": pred.tolist(),
            }
        )

    return app


def main():
    parser = argparse.ArgumentParser(description="Combined YOLO + GRU frontend")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5002)
    parser.add_argument("--weights", default="yolov3.weights")
    parser.add_argument("--classes", default="bus,cup,dog,dining table")
    parser.add_argument("--class-ids", default="5,41,16,60")
    parser.add_argument("--thresh", type=float, default=0.6)
    parser.add_argument("--image-npy", default="Image.npy")
    parser.add_argument("--target-npy", default="Target.npy")
    parser.add_argument("--gru-model", default="gru_model.h5", help="Path to saved GRU model (will train/save if missing)")
    parser.add_argument("--gru-epochs", type=int, default=10)
    parser.add_argument("--class-names", help="Comma-separated GRU class names (Target.npy order)")
    args = parser.parse_args()

    class_names = [c.strip() for c in args.classes.split(",")]
    class_ids = [int(x.strip()) for x in args.class_ids.split(",")]
    if len(class_names) != len(class_ids):
        raise ValueError("YOLO classes and class-ids lengths must match")
    if not Path(args.weights).exists():
        raise FileNotFoundError(f"Weights not found at {args.weights}")

    # YOLO model
    yolo_model = build_or_load_yolo_model(weights_path=args.weights)

    # GRU model
    gru_class_names = None
    if args.class_names:
        gru_class_names = [c.strip() for c in args.class_names.split(",")]
    if Path(args.gru_model).exists():
        gru_model = load_model(args.gru_model)
    else:
        if not Path(args.image_npy).exists() or not Path(args.target_npy).exists():
            raise FileNotFoundError("Image.npy/Target.npy not found. Run --prep-dataset first.")
        imgs = np.load(args.image_npy, allow_pickle=True)
        tgts = np.load(args.target_npy, allow_pickle=True)
        flat = np.asarray([cv2.resize(img, (48, 48)).astype(np.float32) / 255.0 for img in imgs])
        flat = flat.reshape(flat.shape[0], -1)
        gru_model = build_gru(flat.shape[1], tgts.shape[1])
        gru_model.fit(flat.reshape(flat.shape[0], 1, flat.shape[1]), tgts, epochs=args.gru_epochs, verbose=0)
        gru_model.save(args.gru_model)

    app = create_app(yolo_model, class_ids, class_names, gru_model, gru_class_names, thresh=args.thresh)
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
