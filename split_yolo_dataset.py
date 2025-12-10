#!/usr/bin/env python3
import argparse, shutil, random
from pathlib import Path

def gather_files(src_root, dest_dir, exts):
    dest_dir.mkdir(parents=True, exist_ok=True)
    collected = []
    for p in src_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            collected.append(p)
            target = dest_dir / p.name
            if not target.exists():
                shutil.copy2(p, target)
    return collected

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="Dataset_old", help="Root with (possibly classed) images/labels")
    ap.add_argument("--train-ratio", type=float, default=0.8, help="Fraction for train split")
    ap.add_argument("--img-exts", nargs="+", default=[".jpg", ".jpeg", ".png"], help="Image extensions")
    args = ap.parse_args()

    root = Path(args.data_root)
    img_dir = root / "images"
    lbl_dir = root / "labels"

    # Flatten any class subfolders into images/ and labels/
    imgs = gather_files(root, img_dir, set(args.img_exts))
    lbls = gather_files(root, lbl_dir, {".txt"})

    if not imgs:
        raise SystemExit(f"No images found under {root}")
    if not lbls:
        print("[warn] No labels found; YOLO training needs txt labels with same stems")

    # Build stem map for matching labels
    img_map = {p.stem: p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in args.img_exts}
    label_map = {p.stem: p for p in lbl_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"}

    # Only keep pairs with matching label
    paired = [img for stem, img in img_map.items() if stem in label_map]
    if not paired:
        raise SystemExit("No image/label pairs found (stems must match).")

    random.shuffle(paired)
    split_idx = int(len(paired) * args.train_ratio)
    train_set, val_set = paired[:split_idx], paired[split_idx:]

    train_img = img_dir / "train"; val_img = img_dir / "val"
    train_lbl = lbl_dir / "train"; val_lbl = lbl_dir / "val"
    for d in [train_img, val_img, train_lbl, val_lbl]:
        d.mkdir(parents=True, exist_ok=True)

    def copy_pair(img_path, dest_img_dir, dest_lbl_dir):
        stem = img_path.stem
        lbl_path = label_map.get(stem)
        if not lbl_path:
            return
        shutil.copy2(img_path, dest_img_dir / img_path.name)
        shutil.copy2(lbl_path, dest_lbl_dir / lbl_path.name)

    for p in train_set:
        copy_pair(p, train_img, train_lbl)
    for p in val_set:
        copy_pair(p, val_img, val_lbl)

    print(f"Done. Train images: {len(list(train_img.glob('*')))} | Val images: {len(list(val_img.glob('*')))}")

if __name__ == "__main__":
    main()
