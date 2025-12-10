import argparse
from pathlib import Path

import cv2
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

from Model_yolov8_GRU import (
    build_or_load_yolo_model,
    decode_netout,
    correct_yolo_boxes,
    do_nms,
    get_boxes,
)
from keras_preprocessing.image import img_to_array


def load_labels(path="coco.names"):
    with open(path, "r") as f:
        return [line.strip() for line in f.readlines()]


def enhance_image(img_bgr, size=416):
    """Simple enhancement: resize + light denoise."""
    img_bgr = cv2.resize(img_bgr, (size, size))
    img_bgr = cv2.fastNlMeansDenoisingColored(img_bgr, None, 3, 3, 7, 21)
    return img_bgr


def prepare_input(img_bgr, size=416):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_rgb = cv2.resize(img_rgb, (size, size))
    arr = img_to_array(img_rgb).astype("float32") / 255.0
    return np.expand_dims(arr, 0)


def run_single_image(image_path, weights_path="yolov3.weights", class_path="coco.names", thresh=0.6):
    labels = load_labels(class_path)
    model = build_or_load_yolo_model(weights_path=weights_path)

    raw = cv2.imread(image_path)
    if raw is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    enhanced = enhance_image(raw)
    inp = prepare_input(enhanced, size=416)
    yhat = model.predict(inp, verbose=0)

    anchors = [[116, 90, 156, 198, 373, 326], [30, 61, 62, 45, 59, 119], [10, 13, 16, 30, 33, 23]]
    boxes = []
    for i in range(len(yhat)):
        boxes += decode_netout(yhat[i][0], anchors[i], thresh, 416, 416)
    correct_yolo_boxes(boxes, raw.shape[0], raw.shape[1], 416, 416)
    do_nms(boxes, 0.5)
    v_boxes, v_labels, v_scores = get_boxes(boxes, labels, thresh)

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    ax.imshow(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB))
    for i, box in enumerate(v_boxes):
        y1, x1, y2, x2 = box.ymin, box.xmin, box.ymax, box.xmax
        rect = Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color="lime", linewidth=2)
        ax.add_patch(rect)
        ax.text(
            x1,
            max(0, y1 - 5),
            f"{v_labels[i]} {v_scores[i]:.1f}%",
            color="yellow",
            fontsize=8,
            bbox=dict(facecolor="black", alpha=0.5),
        )
    plt.axis("off")
    plt.tight_layout()
    plt.show()
    return v_boxes, v_labels, v_scores


def main():
    parser = argparse.ArgumentParser(description="Single-image YOLOv3 inference")
    parser.add_argument("image", help="Path to image file")
    parser.add_argument("--weights", default="yolov3.weights", help="Path to yolov3.weights")
    parser.add_argument("--classes", default="coco.names", help="Path to class names file")
    parser.add_argument("--thresh", type=float, default=0.6, help="Confidence threshold")
    args = parser.parse_args()

    if not Path(args.image).exists():
        raise FileNotFoundError(f"Image not found: {args.image}")
    run_single_image(args.image, weights_path=args.weights, class_path=args.classes, thresh=args.thresh)


if __name__ == "__main__":
    main()
