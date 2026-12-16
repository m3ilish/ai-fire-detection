"""
prepare_dataset.py
------------------
Turns a downloaded fire dataset into the folder layout train_visual.py expects:

    dataset/
      train/  fire/  no_fire/
      val/    fire/  no_fire/
      test/   fire/  no_fire/

STEP 1 - See what you downloaded:
    python prepare_dataset.py --inspect /path/to/downloaded_folder

STEP 2 - Build the split. List which source folders are FIRE and which are NO_FIRE:
    python prepare_dataset.py \
        --fire  /path/raw/fire  /path/raw/smoke  /path/raw/flame \
        --nofire /path/raw/non_fire  /path/other/neutral \
        --out dataset

Notes:
  * Images are COPIED, not moved, so your download stays intact.
  * Split is 70% train / 15% val / 15% test, shuffled with a fixed seed.
  * Smoke counts as FIRE here (it is what you want to detect early).
"""

import os
import shutil
import random
import argparse

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(folder):
    """All image files under a folder, searched recursively."""
    found = []
    for root, _dirs, files in os.walk(folder):
        for f in files:
            if os.path.splitext(f)[1].lower() in IMG_EXT:
                found.append(os.path.join(root, f))
    return found


def inspect(path):
    """Print the folder tree with image counts so you can see the structure."""
    if not os.path.isdir(path):
        raise SystemExit(f"Not a folder: {path}")

    print(f"\nInspecting: {path}\n")
    total = 0
    for root, dirs, files in os.walk(path):
        imgs = [f for f in files if os.path.splitext(f)[1].lower() in IMG_EXT]
        depth = root.replace(path, "").count(os.sep)
        if depth > 3:
            continue
        indent = "  " * depth
        name = os.path.basename(root) or path
        if imgs:
            print(f"{indent}{name}/  ->  {len(imgs)} images")
            total += len(imgs)
        elif dirs:
            print(f"{indent}{name}/")
    print(f"\nTOTAL IMAGES: {total}")
    print("\nNext: decide which of these folders are FIRE and which are NO_FIRE,")
    print("then re-run with --fire ... --nofire ... --out dataset\n")


def build(fire_dirs, nofire_dirs, out_dir, seed=42):
    fire_imgs, nofire_imgs = [], []
    for d in fire_dirs:
        found = list_images(d)
        print(f"  FIRE    {d}  ->  {len(found)} images")
        fire_imgs += found
    for d in nofire_dirs:
        found = list_images(d)
        print(f"  NO_FIRE {d}  ->  {len(found)} images")
        nofire_imgs += found

    if not fire_imgs:
        raise SystemExit("No fire images found — check your --fire paths.")
    if not nofire_imgs:
        raise SystemExit(
            "No no_fire images found. A fire-only dataset will train a model that\n"
            "says 'fire' to everything. Add a negatives source via --nofire."
        )

    print(f"\nTotals: {len(fire_imgs)} fire, {len(nofire_imgs)} no_fire")
    ratio = max(len(fire_imgs), len(nofire_imgs)) / min(len(fire_imgs), len(nofire_imgs))
    if ratio > 3:
        print(f"WARNING: classes are imbalanced ({ratio:.1f}:1). Consider adding more of the\n"
              f"smaller class, or keep it in mind when reading your results.")

    rng = random.Random(seed)
    for label, imgs in (("fire", fire_imgs), ("no_fire", nofire_imgs)):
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
            dest = os.path.join(out_dir, split, label)
            os.makedirs(dest, exist_ok=True)
            for i, src in enumerate(paths):
                ext = os.path.splitext(src)[1].lower()
                shutil.copy2(src, os.path.join(dest, f"{label}_{split}_{i:05d}{ext}"))
            print(f"  {split}/{label}: {len(paths)} images")

    print(f"\nDone. Dataset ready at: {out_dir}")
    print(f"Now run:  python train_visual.py --data {out_dir}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", help="Show the structure of a downloaded folder.")
    ap.add_argument("--fire", nargs="*", default=[], help="Folders containing FIRE/smoke images.")
    ap.add_argument("--nofire", nargs="*", default=[], help="Folders containing NO-FIRE images.")
    ap.add_argument("--out", default="dataset", help="Output dataset root.")
    args = ap.parse_args()

    if args.inspect:
        inspect(args.inspect)
    elif args.fire or args.nofire:
        build(args.fire, args.nofire, args.out)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()