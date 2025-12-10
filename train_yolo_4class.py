"""
Fine-tune YOLOv8 on your 4 classes (bus, cup, dog, dining table) using Ultralytics.

Prereqs:
- Your dataset in YOLO format (images + labels/*.txt) with 4 class ids (0..3) matching the names below.
- A data YAML file pointing to your train/val splits (example shown in comments).
- ultralytics is already installed in this env (see pip list).

Example data.yaml (save it as data_4class.yaml):
------------------------------------------------
path: ./dataset_4class          # root dir with images/labels subfolders
train: images/train
val: images/val
names:
  0: bus
  1: cup
  2: dog
  3: dining table
------------------------------------------------

Run:
  python train_yolo_4class.py --data data_4class.yaml --epochs 50 --img 640 --weights yolov8n.pt

Outputs:
- Trained weights under runs/detect/<name>/weights/best.pt
- Use best.pt in your frontend (swap yolov3.weights for best.pt and use ultralytics YOLO inference).
"""
import argparse
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8 on 4 classes")
    parser.add_argument("--data", default="data_4class.yaml", help="Path to data YAML (YOLO format)")
    parser.add_argument("--weights", default="yolov8n.pt", help="Base weights to fine-tune")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--img", type=int, default=640, help="Image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--name", default="yolo4class", help="Run name")
    args = parser.parse_args()

    model = YOLO(args.weights)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.img,
        batch=args.batch,
        name=args.name,
        project="runs/detect",
        pretrained=True,
    )


if __name__ == "__main__":
    main()
