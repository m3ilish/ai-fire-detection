"""
sort_yolo_dataset.py
--------------------
Converts a YOLO object-detection fire dataset into the classification layout
that train_visual.py expects.

A YOLO dataset looks like this:

    dataset2/
      data.yaml                 <- lists the class names
      train/  images/  labels/
      valid/  images/  labels/
      test/   images/  labels/

Each image has a matching .txt in labels/. The rule used here:
  * label file has at least one annotation  ->  FIRE
  * label file is empty or missing          ->  NO_FIRE  (background image)

The existing train/valid/test split is preserved (valid -> val).

USAGE
    Step 1, look before you leap:
        python sort_yolo_dataset.py --src C:\\dataset2 --dry-run

    Step 2, actually build it:
        python sort_yolo_dataset.py --src C:\\dataset2 --out dataset

    If a class should count as NO_FIRE (rare, e.g. a "normal" class), pass its id:
        python sort_yolo_dataset.py --src C:\\dataset2 --out dataset --nofire-class-ids 2
"""

import os
import shutil
import argparse

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_MAP = {"train": "train", "valid": "val", "val": "val", "test": "test"}


def read_class_names(src):
    """Best-effort read of class names from data.yaml (no yaml dependency needed)."""
    for cand in ("data.yaml", "data.yml", "dataset.yaml"):
        path = os.path.join(src, cand)
        if not os.path.isfile(path):
            continue
        try:
            text = open(path, encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        if "names:" in text:
            after = text.split("names:", 1)[1]
            # Inline list form:  names: ['fire', 'smoke']
            if "[" in after.split("\n", 1)[0]:
                inside = after.split("[", 1)[1].split("]", 1)[0]
                names = [n.strip().strip("'\"") for n in inside.split(",") if n.strip()]
                if names:
                    return names, path
            # Block form:  names:\n  0: fire\n  1: smoke
            names = []
            for line in after.splitlines()[1:]:
                s = line.strip()
                if not s or not (s[0].isdigit() or s.startswith("-")):
                    break
                if ":" in s:
                    names.append(s.split(":", 1)[1].strip().strip("'\""))
                else:
                    names.append(s.lstrip("- ").strip().strip("'\""))
            if names:
                return names, path
    return None, None


def label_path_for(img_path):
    """images/foo.jpg -> labels/foo.txt"""
    parts = img_path.split(os.sep)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    else:
        return None
    stem = os.path.splitext(parts[-1])[0]
    parts[-1] = stem + ".txt"
    return os.sep.join(parts)


def classify(img_path, nofire_ids):
    """Return ('fire' | 'no_fire', class_ids_found)."""
    lbl = label_path_for(img_path)
    if not lbl or not os.path.isfile(lbl):
        return "no_fire", []          # no annotation file = background
    ids = []
    try:
        for line in open(lbl, encoding="utf-8", errors="ignore"):
            line = line.strip()
            if line:
                try:
                    ids.append(int(float(line.split()[0])))
                except (ValueError, IndexError):
                    pass
    except OSError:
        return "no_fire", []
    if not ids:
        return "no_fire", []          # empty file = explicit background
    positive = [i for i in ids if i not in nofire_ids]
    return ("fire" if positive else "no_fire"), ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Root of the YOLO dataset.")
    ap.add_argument("--out", default="dataset", help="Output classification dataset root.")
    ap.add_argument("--nofire-class-ids", nargs="*", type=int, default=[],
                    help="Class ids that should count as NO_FIRE instead of fire.")
    ap.add_argument("--dry-run", action="store_true", help="Report counts, copy nothing.")
    args = ap.parse_args()

    nofire_ids = set(args.nofire_class_ids)

    names, yaml_path = read_class_names(args.src)
    if names:
        print(f"\nClasses from {os.path.basename(yaml_path)}:")
        for i, n in enumerate(names):
            tag = "  -> treated as NO_FIRE" if i in nofire_ids else ""
            print(f"  {i}: {n}{tag}")
    else:
        print("\nNo data.yaml found — every annotated image will count as FIRE.")

    totals = {}
    class_hits = {}
    for split_dir in sorted(os.listdir(args.src)):
        split_key = SPLIT_MAP.get(split_dir.lower())
        img_dir = os.path.join(args.src, split_dir, "images")
        if not split_key or not os.path.isdir(img_dir):
            continue

        images = []
        for root, _d, files in os.walk(img_dir):
            for f in files:
                if os.path.splitext(f)[1].lower() in IMG_EXT:
                    images.append(os.path.join(root, f))

        counts = {"fire": 0, "no_fire": 0}
        for src_img in images:
            label, ids = classify(src_img, nofire_ids)
            counts[label] += 1
            for i in ids:
                class_hits[i] = class_hits.get(i, 0) + 1
            if not args.dry_run:
                dest_dir = os.path.join(args.out, split_key, label)
                os.makedirs(dest_dir, exist_ok=True)
                dest = os.path.join(dest_dir, os.path.basename(src_img))
                if os.path.exists(dest):  # avoid name clashes across subfolders
                    stem, ext = os.path.splitext(os.path.basename(src_img))
                    dest = os.path.join(dest_dir, f"{stem}_{counts[label]}{ext}")
                shutil.copy2(src_img, dest)
        totals[split_key] = counts
        print(f"\n{split_dir}  ->  {split_key}")
        print(f"  fire    : {counts['fire']}")
        print(f"  no_fire : {counts['no_fire']}")

    if class_hits:
        print("\nAnnotations seen per class id:")
        for i in sorted(class_hits):
            label = names[i] if names and i < len(names) else f"class {i}"
            print(f"  {i} ({label}): {class_hits[i]} annotations")

    total_fire = sum(c["fire"] for c in totals.values())
    total_nofire = sum(c["no_fire"] for c in totals.values())
    print(f"\nTOTAL: {total_fire} fire, {total_nofire} no_fire")

    if total_nofire == 0:
        print(
            "\nWARNING: this dataset has NO negative images. Every image contains fire or\n"
            "smoke, so a model trained on it would learn to answer 'fire' every time.\n"
            "Add negatives (ordinary indoor/outdoor photos, sunsets, lamps) before training."
        )
    elif total_fire and total_nofire:
        ratio = max(total_fire, total_nofire) / min(total_fire, total_nofire)
        if ratio > 3:
            print(f"\nNOTE: classes are imbalanced ({ratio:.1f}:1). Watch recall and precision,\n"
                  f"not accuracy, when you read the training output.")

    if args.dry_run:
        print("\nDry run — nothing was copied. Re-run without --dry-run to build it.")
    else:
        print(f"\nDone. Now run:  python train_visual.py --data {args.out}")


if __name__ == "__main__":
    main()