# Single-image GRU classifier (standalone)
# Trains a small GRU on Image.npy/Target.npy and predicts a single input image.
import argparse
from pathlib import Path

import cv2
import numpy as np
from keras.layers import Dense, Dropout, GRU
from keras.models import Sequential
from matplotlib import pyplot as plt


def load_dataset(image_path="Image.npy", target_path="Target.npy"):
    if not Path(image_path).exists() or not Path(target_path).exists():
        raise FileNotFoundError("Image.npy and/or Target.npy not found. Run --prep-dataset first.")
    images = np.load(image_path, allow_pickle=True)
    targets = np.load(target_path, allow_pickle=True)
    return images, targets


def preprocess_images(images, target_size=(48, 48)):
    images = np.asarray(images)
    if images.ndim < 3:
        raise ValueError("Images array has unexpected shape.")
    proc = [cv2.resize(img, target_size) for img in images]
    proc = np.asarray(proc).astype(np.float16)
    flat = proc.reshape(proc.shape[0], -1)
    return flat


def build_gru(input_dim, output_dim):
    model = Sequential()
    model.add(GRU(units=10, return_sequences=True, input_shape=(1, input_dim), activation="tanh"))
    model.add(Dropout(0.2))
    model.add(Dense(output_dim))
    model.compile(optimizer="adam", loss="mean_squared_error")
    return model


def train_gru(images_flat, targets, epochs=5):
    trainX = images_flat.reshape(images_flat.shape[0], 1, images_flat.shape[1]).astype(np.float16)
    model = build_gru(input_dim=images_flat.shape[1], output_dim=targets.shape[1])
    model.fit(trainX, targets, epochs=epochs, verbose=0)
    return model


def predict_single(model, img_bgr, target_size=(48, 48)):
    img = cv2.resize(img_bgr, target_size).astype(np.float16)
    flat = img.reshape(1, -1)
    flat = flat.reshape(1, 1, flat.shape[1])
    pred = model.predict(flat, verbose=0)
    pred = pred.reshape(pred.shape[0], pred.shape[2])
    return pred


def main():
    parser = argparse.ArgumentParser(description="Single-image GRU classifier")
    parser.add_argument("image", help="Path to image file")
    parser.add_argument("--epochs", type=int, default=5, help="GRU training epochs")
    parser.add_argument("--image-npy", default="Image.npy", help="Path to Image.npy")
    parser.add_argument("--target-npy", default="Target.npy", help="Path to Target.npy")
    parser.add_argument("--class-names", nargs="*", help="Optional list of class names matching Target.npy columns")
    args = parser.parse_args()

    if not Path(args.image).exists():
        raise FileNotFoundError(f"Image not found: {args.image}")

    images, targets = load_dataset(args.image_npy, args.target_npy)
    images_flat = preprocess_images(images, target_size=(48, 48))
    model = train_gru(images_flat, targets, epochs=args.epochs)

    raw = cv2.imread(args.image)
    if raw is None:
        raise FileNotFoundError(f"Cannot read image: {args.image}")
    pred = predict_single(model, raw, target_size=(48, 48))
    pred_labels = (pred >= 0.5).astype(int)
    class_idx = int(np.argmax(pred))
    class_name = None
    if args.class_names and len(args.class_names) > class_idx:
        class_name = args.class_names[class_idx]
    print(f"Predicted class index: {class_idx}")
    if class_name:
        print(f"Predicted class name: {class_name}")
    print(f"Raw prediction vector: {pred}")
    print(f"Binarized prediction: {pred_labels}")

    # Display the image with the predicted class (if provided)
    plt.figure(figsize=(6, 4))
    title = f"Predicted idx: {class_idx}" + (f" ({class_name})" if class_name else "")
    plt.title(title)
    plt.imshow(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
