
import os
import json
import argparse

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader

from models.attention_model import SensorAttentionModel
from losses import TimeWeightedEarlyDetectionLoss
from utils.config import WINDOW_SIZE, NUM_FEATURES, DEVICE

FEATURE_COLS = ["temperature", "humidity", "mq2"]


def build_windows(df, sessions, window_size):
    """Per-timestep labels: each window keeps ALL labels inside it."""
    X, Y = [], []
    for sid in sessions:
        group = df[df["session"] == sid].reset_index(drop=True)
        feats = group[FEATURE_COLS].values.astype(np.float32)
        labels = group["label"].values.astype(np.float32)
        for i in range(len(group) - window_size + 1):
            X.append(feats[i:i + window_size])
            Y.append(labels[i:i + window_size])   # (window_size,)
    if not X:
        return (np.empty((0, window_size, NUM_FEATURES), np.float32),
                np.empty((0, window_size), np.float32))
    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)


def evaluate(model, loader):
    """Metrics on the LAST-timestep prediction (the deployment decision)."""
    model.eval()
    tp = fp = fn = tn = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(DEVICE)
            logits = model(xb)                       # (B, T, 1)
            preds = (torch.sigmoid(logits[:, -1, 0]).cpu() > 0.5).float()
            labels = yb[:, -1]                       # last-timestep label
            for p, t in zip(preds, labels):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--lambda_early", type=float, default=5.0)
    parser.add_argument("--gamma", type=float, default=1.0)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    for col in ["session", "label"] + FEATURE_COLS:
        if col not in df.columns:
            raise ValueError(f"CSV is missing required column: '{col}'")

       
    # Stratify by session type so train/val/test all contain
    # both fire and non-fire sessions.

    rng = np.random.default_rng(42)

    session_info = []

    for sid in df["session"].unique():
        labels = df.loc[df["session"] == sid, "label"].unique()

        # A session is considered a fire session if it contains any fire label.
        is_fire = 1 in labels

        session_info.append((sid, is_fire))

    fire_sessions = [sid for sid, is_fire in session_info if is_fire]
    nonfire_sessions = [sid for sid, is_fire in session_info if not is_fire]

    rng.shuffle(fire_sessions)
    rng.shuffle(nonfire_sessions)

    print(f"Total fire sessions: {len(fire_sessions)}")
    print(f"Total non-fire sessions: {len(nonfire_sessions)}")

    # 5 fire + 8 non-fire sessions:
    #
    # Train: 3 fire + 5 non-fire = 8 sessions
    # Val:   1 fire + 1 non-fire = 2 sessions
    # Test:  1 fire + 2 non-fire = 3 sessions

    n_train_fire = 3
    n_val_fire = 1

    n_train_nonfire = 5
    n_val_nonfire = 1

    train_s = (
        fire_sessions[:n_train_fire]
        + nonfire_sessions[:n_train_nonfire]
    )

    val_s = (
        fire_sessions[n_train_fire:n_train_fire + n_val_fire]
        + nonfire_sessions[n_train_nonfire:n_train_nonfire + n_val_nonfire]
    )

    test_s = (
        fire_sessions[n_train_fire + n_val_fire:]
        + nonfire_sessions[n_train_nonfire + n_val_nonfire:]
    )

    # Shuffle each split so the ordering isn't class-based.
    rng.shuffle(train_s)
    rng.shuffle(val_s)
    rng.shuffle(test_s)

    print(f"Sessions -> train {len(train_s)}, val {len(val_s)}, test {len(test_s)}")
    print(f"Train sessions: {train_s}")
    print(f"Val sessions:   {val_s}")
    print(f"Test sessions:  {test_s}")

    X_train, Y_train = build_windows(df, train_s, WINDOW_SIZE)
    X_val, Y_val = build_windows(df, val_s, WINDOW_SIZE)
    X_test, Y_test = build_windows(df, test_s, WINDOW_SIZE)
    print(f"Windows  -> train {len(X_train)}, val {len(X_val)}, test {len(X_test)}")
    if len(X_train) == 0:
        raise ValueError("No training windows — check WINDOW_SIZE vs session length.")

    # Normalize with TRAIN stats only, then SAVE them.
    mean = X_train.reshape(-1, NUM_FEATURES).mean(axis=0)
    std = X_train.reshape(-1, NUM_FEATURES).std(axis=0) + 1e-6

    def normalize(arr):
        return (arr - mean) / std

    X_train, X_val, X_test = normalize(X_train), normalize(X_val), normalize(X_test)
    with open("sensor_norm.json", "w") as f:
        json.dump({"mean": mean.tolist(), "std": std.tolist()}, f, indent=2)
    print("Saved normalization stats -> sensor_norm.json")

    def make_loader(X, Y, shuffle):
        ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(Y))
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle)

    train_loader = make_loader(X_train, Y_train, True)
    val_loader = make_loader(X_val, Y_val, False)
    test_loader = make_loader(X_test, Y_test, False)

    model = SensorAttentionModel().to(DEVICE)

    # Class imbalance from per-timestep labels.
    n_pos = max(int(Y_train.sum()), 1)
    n_neg = max(int(Y_train.size - Y_train.sum()), 1)
    pos_weight = n_neg / n_pos
    print(f"pos_weight = {pos_weight:.2f}  ({n_neg} non-fire vs {n_pos} fire timesteps)")

    criterion = TimeWeightedEarlyDetectionLoss(
        lambda_early=args.lambda_early, gamma=args.gamma, pos_weight=pos_weight
    ).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val = float("inf")
    epochs_no_improve = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                val_loss += criterion(model(xb), yb).item() * xb.size(0)
        val_loss /= max(len(val_loader.dataset), 1)

        acc, prec, rec, f1 = evaluate(model, val_loader)
        print(f"Epoch {epoch:02d} | train {train_loss:.4f} | val {val_loss:.4f} "
              f"| val acc {acc:.3f} prec {prec:.3f} rec {rec:.3f} f1 {f1:.3f}")

        if val_loss < best_val:
            best_val = val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), "sensor_weights.pt")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    model.load_state_dict(torch.load("sensor_weights.pt", map_location=DEVICE))
    acc, prec, rec, f1 = evaluate(model, test_loader)
    print("\n=== TEST RESULTS (last-timestep decision) ===")
    print(f"accuracy  {acc:.3f}")
    print(f"precision {prec:.3f}")
    print(f"recall    {rec:.3f}   <- most important: did we catch real fires?")
    print(f"f1        {f1:.3f}")
    print("Saved best model -> sensor_weights.pt")


if __name__ == "__main__":
    main()
