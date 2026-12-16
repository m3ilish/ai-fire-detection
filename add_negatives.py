"""
add_negatives.py — Add your own webcam negatives into the training dataset.

Takes a folder of "not fire" images (hands, faces, warm objects, room scenes)
and splits them 70/15/15 into dataset/{train,val,test}/no_fire, so retraining
picks them up AND you can measure whether they fixed the palm false-positive.

USAGE:
    python add_negatives.py --src /path/to/your/300_negatives --data dataset

It COPIES (never moves), so your originals stay put. Run a dry run first:
    python add_negatives.py --src /path/to/negatives --data dataset --dry-run
"""

import os
import shutil
import random
import argparse

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(folder):
    found = []
    for root, _d, files in os.walk(folder):
        for f in files:
            if os.path.splitext(f)[1].lower() in IMG_EXT:
                found.append(os.path.join(root, f))
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Folder with your negative images.")
    ap.add_argument("--data", default="dataset", help="Dataset root (has train/val/test).")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    imgs = list_images(args.src)
    if not imgs:
        raise SystemExit(f"No images found in {args.src}")
    print(f"Found {len(imgs)} negative images.")

    rng = random.Random(42)
    rng.shuffle(imgs)
    n = len(imgs)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)
    splits = {
        "train": imgs[:n_train],
        "val": imgs[n_train:n_train + n_val],
        "test": imgs[n_train + n_val:],
    }

    for split, paths in splits.items():
        dest = os.path.join(args.data, split, "no_fire")
        print(f"  {split}/no_fire  += {len(paths)} images")
        if not args.dry_run:
            os.makedirs(dest, exist_ok=True)
            for i, src in enumerate(paths):
                ext = os.path.splitext(src)[1].lower()
                shutil.copy2(src, os.path.join(dest, f"myneg_{split}_{i:04d}{ext}"))

    if args.dry_run:
        print("\nDry run — nothing copied. Re-run without --dry-run to add them.")
    else:
        print(f"\nDone. Negatives added to {args.data}.")
        print("Next: back up weights, then retrain:")
        print("  cp visual_weights.pt visual_weights_backup.pt")
        print(f"  python -m training.train_visual --data {args.data}")


if __name__ == "__main__":
    main()