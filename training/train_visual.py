"""
train_visual.py
---------------
Fine-tunes the visual branch (MobileNetV3 Small) on fire / no-fire images
using transfer learning.

EXPECTED DATASET LAYOUT (proper held-out splits — easiest to defend):

    dataset/
      train/
        fire/        <- images with visible fire/flames
        no_fire/     <- normal scenes + HARD negatives (sunsets, lights, orange objects)
      val/
        fire/
        no_fire/
      test/
        fire/
        no_fire/

OUTPUT:
  * visual_weights.pt  -> trained weights (load this in mobilenet_model.py)

RUN:
    python train_visual.py --data dataset
    python train_visual.py --data dataset --finetune   # optional phase 2
"""

import os
import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.models as models
from torchvision.models import MobileNet_V3_Small_Weights
from torchvision import datasets, transforms

from utils.config import DEVICE


# ---------------------------------------------------------------------------
# Build the SAME architecture as mobilenet_model.py so the saved weights load
# ---------------------------------------------------------------------------
def build_model():
    weights = MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, 1)
    return model, weights


def get_loaders(data_dir, weights, batch_size):
    # Validation/test: use the model's official preprocessing only.
    base = weights.transforms()
    # Training: same preprocessing + light augmentation to fight overfitting.
    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        base,
    ])

    train_ds = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=train_tf)
    val_ds = datasets.ImageFolder(os.path.join(data_dir, "val"), transform=base)
    test_ds = datasets.ImageFolder(os.path.join(data_dir, "test"), transform=base)

    # ImageFolder labels are alphabetical (fire=0, no_fire=1). We want fire=1,
    # so remember the fire index and flip targets to floats during training.
    fire_idx = train_ds.class_to_idx["fire"]

    def loader(ds, shuffle):
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=2)

    return loader(train_ds, True), loader(val_ds, False), loader(test_ds, False), fire_idx


def to_fire_label(targets, fire_idx):
    """Convert ImageFolder class index -> float fire label (1.0 = fire)."""
    return (targets == fire_idx).float().unsqueeze(1)


def evaluate(model, loader, fire_idx):
    model.eval()
    tp = fp = fn = tn = 0
    with torch.no_grad():
        for xb, tb in loader:
            xb = xb.to(DEVICE)
            yb = to_fire_label(tb, fire_idx).squeeze(1)
            preds = (torch.sigmoid(model(xb)).cpu().squeeze(1) > 0.5).float()
            for p, t in zip(preds, yb):
                if p == 1 and t == 1: tp += 1
                elif p == 1 and t == 0: fp += 1
                elif p == 0 and t == 1: fn += 1
                else: tn += 1
    total = tp + fp + fn + tn
    acc = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return acc, precision, recall, f1


def train_phase(model, train_loader, val_loader, fire_idx, params, epochs, lr, patience, tag):
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(params, lr=lr)
    best_val = float("inf")
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for xb, tb in train_loader:
            xb = xb.to(DEVICE)
            yb = to_fire_label(tb, fire_idx).to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, tb in val_loader:
                xb = xb.to(DEVICE)
                yb = to_fire_label(tb, fire_idx).to(DEVICE)
                val_loss += criterion(model(xb), yb).item() * xb.size(0)
        val_loss /= max(len(val_loader.dataset), 1)

        acc, prec, rec, f1 = evaluate(model, val_loader, fire_idx)
        print(f"[{tag}] Epoch {epoch:02d} | train {train_loss:.4f} | val {val_loss:.4f} "
              f"| val acc {acc:.3f} prec {prec:.3f} rec {rec:.3f} f1 {f1:.3f}")

        if val_loss < best_val:
            best_val = val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), "visual_weights.pt")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"[{tag}] Early stopping at epoch {epoch}.")
                break


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Dataset root (train/val/test).")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--finetune", action="store_true",
                        help="Run optional phase 2: unfreeze backbone at a tiny LR.")
    args = parser.parse_args()

    model, weights = build_model()
    model = model.to(DEVICE)
    train_loader, val_loader, test_loader, fire_idx = get_loaders(
        args.data, weights, args.batch_size
    )

    # --- Phase 1: freeze the backbone, train ONLY the new head ---
    for p in model.parameters():
        p.requires_grad = False
    for p in model.classifier[3].parameters():
        p.requires_grad = True

    print("=== Phase 1: training classifier head (backbone frozen) ===")
    train_phase(model, train_loader, val_loader, fire_idx,
                params=model.classifier[3].parameters(),
                epochs=args.epochs, lr=args.lr, patience=args.patience, tag="head")

    # --- Phase 2 (optional): unfreeze everything, fine-tune at a tiny LR ---
    if args.finetune:
        model.load_state_dict(torch.load("visual_weights.pt", map_location=DEVICE))
        for p in model.parameters():
            p.requires_grad = True
        print("\n=== Phase 2: fine-tuning full network (tiny LR) ===")
        train_phase(model, train_loader, val_loader, fire_idx,
                    params=model.parameters(),
                    epochs=args.epochs, lr=args.lr * 0.1, patience=args.patience, tag="finetune")

    # --- Final test report on the best saved model ---
    model.load_state_dict(torch.load("visual_weights.pt", map_location=DEVICE))
    acc, prec, rec, f1 = evaluate(model, test_loader, fire_idx)
    print("\n=== TEST RESULTS ===")
    print(f"accuracy  {acc:.3f}")
    print(f"precision {prec:.3f}")
    print(f"recall    {rec:.3f}   <- most important: did we catch real fires?")
    print(f"f1        {f1:.3f}")
    print("Saved best model -> visual_weights.pt")


if __name__ == "__main__":
    main()
