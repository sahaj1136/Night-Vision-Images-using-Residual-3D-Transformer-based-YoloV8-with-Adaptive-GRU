# Inference-only GRU classifier using a pre-trained model (e.g., gru_model.h5).
# Usage:
#   python predict_model.py path/to/image.jpg --model-path gru_model.h5 --class-names Bus Cup Dog Table

import argparse
from pathlib import Path

import cv2
import numpy as np
from keras.models import load_model


def preprocess_image(img_bgr, size=(48, 48)):
    """Resize and normalize a single image for GRU input."""
    img = cv2.resize(img_bgr, size).astype(np.float32) / 255.0
    flat = img.reshape(1, -1)
    flat = flat.reshape(1, 1, flat.shape[1])
    return flat


def main():
    parser = argparse.ArgumentParser(description="Predict a single image using a pre-trained GRU model (.h5)")
    parser.add_argument("image", help="Path to image file")
    parser.add_argument("--model-path", default="gru_model.h5", help="Path to saved GRU model (.h5)")
    parser.add_argument("--class-names", nargs="*", help="Optional class names in model output order")
    args = parser.parse_args()

    if not Path(args.model_path).exists():
        raise FileNotFoundError(f"Model file not found: {args.model_path}")
    if not Path(args.image).exists():
        raise FileNotFoundError(f"Image not found: {args.image}")

    model = load_model(args.model_path)

    raw = cv2.imread(args.image)
    if raw is None:
        raise FileNotFoundError(f"Cannot read image: {args.image}")

    inp = preprocess_image(raw, size=(48, 48))
    pred = model.predict(inp, verbose=0).reshape(1, -1)
    class_idx = int(np.argmax(pred))
    class_name = args.class_names[class_idx] if args.class_names and len(args.class_names) > class_idx else None

    print(f"Predicted class index: {class_idx}" + (f" ({class_name})" if class_name else ""))
    print(f"Probabilities: {pred}")


if __name__ == "__main__":
    main()
