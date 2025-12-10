import argparse
from pathlib import Path

import random

import cv2
import numpy as np
import tensorflow as tf
from keras.layers import Dense, Dropout, GRU
from keras.models import Sequential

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
    m.add(Dropout(0.0))  # turn off dropout for reproducibility
    m.add(Dense(output_dim, activation="softmax"))
    m.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return m


def predict_one(model, img_bgr, size=(48, 48)):
    img = cv2.resize(img_bgr, size).astype(np.float32) / 255.0
    flat = img.reshape(1, -1)
    flat = flat.reshape(1, 1, flat.shape[1])
    pred = model.predict(flat, verbose=0).reshape(1, -1)
    return pred


def main():
    ap = argparse.ArgumentParser(description="Single-image GRU classifier")
    ap.add_argument("image", help="Path to image file")
    ap.add_argument("--image-npy", default="Image.npy", help="Path to Image.npy")
    ap.add_argument("--target-npy", default="Target.npy", help="Path to Target.npy")
    ap.add_argument("--epochs", type=int, default=5, help="Training epochs for GRU")
    ap.add_argument("--class-names", nargs="*", help="Optional class names in Target.npy column order")
    args = ap.parse_args()

    if not Path(args.image).exists():
        raise FileNotFoundError(f"Image not found: {args.image}")
    if not Path(args.image_npy).exists() or not Path(args.target_npy).exists():
        raise FileNotFoundError("Image.npy/Target.npy not found. Run --prep-dataset first for your classes.")

    imgs, tgts = load_dataset(args.image_npy, args.target_npy)
    flat = preprocess(imgs, size=(48, 48))

    model = build_gru(flat.shape[1], tgts.shape[1])
    model.fit(flat.reshape(flat.shape[0], 1, flat.shape[1]), tgts, epochs=args.epochs, verbose=0)

    raw = cv2.imread(args.image)
    if raw is None:
        raise FileNotFoundError(f"Cannot read image: {args.image}")
    pred = predict_one(model, raw, size=(48, 48))
    bin_pred = (pred >= 0.5).astype(int)
    cls_idx = int(np.argmax(pred))
    cls_name = args.class_names[cls_idx] if args.class_names and len(args.class_names) > cls_idx else None

    print(f"Predicted class index: {cls_idx}" + (f" ({cls_name})" if cls_name else ""))
    print(f"Raw prediction: {pred}")
    print(f"Binarized: {bin_pred}")


if __name__ == "__main__":
    main()
