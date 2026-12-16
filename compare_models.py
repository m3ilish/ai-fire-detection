"""
compare_models.py — Attention vs LSTM vs Threshold, for the defense.

Trains three detectors on the SAME sensor_data_mine.csv with the SAME
stratified session split, then produces three figures:

  1. early_detection.png  — fire probability per timestep on a held-out fire
                            session (attention vs LSTM vs threshold). Shows the
                            attention model alarms EARLIER.
  2. metrics_comparison.png — accuracy / precision / recall / F1 bar chart.
  3. attention_heatmap.png — which timesteps the attention model focused on.

Also prints a results table for the slide.

Run from the project root:
    python3 compare_models.py --csv sensor_data_mine.csv

Everything is matched to train_sensor.py: same split (seed 42, 3+5/1+1/1+2),
same window, same train-only normalization, same TimeWeightedEarlyDetectionLoss,
same pos_weight, same optimizer/epochs/patience.
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models.attention_model import SensorAttentionModel
from losses import TimeWeightedEarlyDetectionLoss
from utils.config import WINDOW_SIZE, NUM_FEATURES, DEVICE

FEATURE_COLS = ["temperature", "humidity", "mq2"]

# Palette matching the dashboard/deck
C_ATTN = "#FF5A1F"   # orange
C_LSTM = "#19C7C0"   # cyan
C_THRESH = "#9AA0AE" # grey
C_FIRE = "#FF3B30"


# ------------------------------------------------------------------ LSTM baseline
class SensorLSTMModel(nn.Module):
    """A 'normal' recurrent baseline — same input/output shape as the attention
    model, so the ONLY difference is recurrence vs attention. Returns per-timestep
    logits (batch, seq, 1)."""
    def __init__(self, num_features=NUM_FEATURES, hidden=64, layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(num_features, hidden, num_layers=layers,
                            batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.classifier = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)          # (batch, seq, hidden)
        return self.classifier(out)    # (batch, seq, 1)


# ------------------------------------------------------------------ data utils (copied from train_sensor.py)
def build_windows(df, sessions, window_size):
    X, Y = [], []
    for sid in sessions:
        g = df[df["session"] == sid].reset_index(drop=True)
        feats = g[FEATURE_COLS].values.astype(np.float32)
        labels = g["label"].values.astype(np.float32)
        for i in range(len(g) - window_size + 1):
            X.append(feats[i:i + window_size])
            Y.append(labels[i:i + window_size])
    if not X:
        return (np.empty((0, window_size, NUM_FEATURES), np.float32),
                np.empty((0, window_size), np.float32))
    return np.array(X, np.float32), np.array(Y, np.float32)


def stratified_split(df):
    rng = np.random.default_rng(42)
    info = []
    for sid in df["session"].unique():
        labels = df.loc[df["session"] == sid, "label"].unique()
        info.append((sid, 1 in labels))
    fire = [s for s, f in info if f]
    nonfire = [s for s, f in info if not f]
    rng.shuffle(fire); rng.shuffle(nonfire)
    train = fire[:3] + nonfire[:5]
    val = fire[3:4] + nonfire[5:6]
    test = fire[4:] + nonfire[6:]
    rng.shuffle(train); rng.shuffle(val); rng.shuffle(test)
    return train, val, test, fire, nonfire


def metrics_from_preds(preds, labels):
    tp = fp = fn = tn = 0
    for p, t in zip(preds, labels):
        if p == 1 and t == 1: tp += 1
        elif p == 1 and t == 0: fp += 1
        elif p == 0 and t == 1: fn += 1
        else: tn += 1
    total = tp + fp + fn + tn
    acc = (tp + tn) / total if total else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return acc, prec, rec, f1


def eval_model(model, loader):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(DEVICE)
            logits = model(xb)
            p = (torch.sigmoid(logits[:, -1, 0]).cpu() > 0.5).float()
            preds.extend(p.tolist()); labels.extend(yb[:, -1].tolist())
    return metrics_from_preds(preds, labels)


def train_model(model, train_loader, val_loader, pos_weight, epochs=50, lr=1e-3, patience=7,
                lambda_early=5.0, gamma=1.0, name="model"):
    crit = TimeWeightedEarlyDetectionLoss(lambda_early=lambda_early, gamma=gamma,
                                          pos_weight=pos_weight).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best = float("inf"); no_imp = 0; best_state = None
    for ep in range(1, epochs + 1):
        model.train(); tl = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward(); opt.step()
            tl += loss.item() * xb.size(0)
        tl /= len(train_loader.dataset)
        model.eval(); vl = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                vl += crit(model(xb), yb).item() * xb.size(0)
        vl /= max(len(val_loader.dataset), 1)
        if vl < best:
            best = vl; no_imp = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= patience:
                break
    if best_state:
        model.load_state_dict(best_state)
    print(f"  [{name}] trained, best val loss {best:.4f}")
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    train_s, val_s, test_s, fire_s, nonfire_s = stratified_split(df)
    print(f"Split -> train {train_s}, val {val_s}, test {test_s}")

    Xtr, Ytr = build_windows(df, train_s, WINDOW_SIZE)
    Xva, Yva = build_windows(df, val_s, WINDOW_SIZE)
    Xte, Yte = build_windows(df, test_s, WINDOW_SIZE)

    mean = Xtr.reshape(-1, NUM_FEATURES).mean(axis=0)
    std = Xtr.reshape(-1, NUM_FEATURES).std(axis=0) + 1e-6
    norm = lambda a: (a - mean) / std
    XtrN, XvaN, XteN = norm(Xtr), norm(Xva), norm(Xte)

    def loader(X, Y, sh):
        return DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(Y)),
                          batch_size=args.batch_size, shuffle=sh)
    tl, vl, tel = loader(XtrN, Ytr, True), loader(XvaN, Yva, False), loader(XteN, Yte, False)

    n_pos = max(int(Ytr.sum()), 1); n_neg = max(int(Ytr.size - Ytr.sum()), 1)
    pw = n_neg / n_pos
    print(f"pos_weight = {pw:.2f}")

    # ---- train the two learned models ----
    print("Training attention model...")
    attn = train_model(SensorAttentionModel().to(DEVICE), tl, vl, pw,
                       epochs=args.epochs, name="attention")
    print("Training LSTM baseline...")
    lstm = train_model(SensorLSTMModel().to(DEVICE), tl, vl, pw,
                       epochs=args.epochs, name="lstm")

    # ---- threshold baseline: alarm if normalized gas exceeds a tuned cutoff ----
    # Tune the cutoff on TRAIN to maximize F1, then apply to test. Uses raw mq2.
    gas_tr = Xtr[:, -1, 2]  # last-timestep raw gas of each train window
    lab_tr = Ytr[:, -1]
    best_t, best_f1 = None, -1
    for t in np.linspace(gas_tr.min(), gas_tr.max(), 100):
        p = (gas_tr > t).astype(float)
        _, _, _, f1 = metrics_from_preds(p, lab_tr)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    gas_te = Xte[:, -1, 2]; lab_te = Yte[:, -1]
    thr_preds = (gas_te > best_t).astype(float)
    thr_metrics = metrics_from_preds(thr_preds, lab_te)

    # ---- metrics ----
    attn_m = eval_model(attn, tel)
    lstm_m = eval_model(lstm, tel)
    names = ["Attention", "LSTM", "Threshold"]
    results = [attn_m, lstm_m, thr_metrics]

    print("\n=== TEST RESULTS ===")
    print(f"{'Model':<12}{'Acc':>8}{'Prec':>8}{'Rec':>8}{'F1':>8}")
    for n, m in zip(names, results):
        print(f"{n:<12}{m[0]:>8.3f}{m[1]:>8.3f}{m[2]:>8.3f}{m[3]:>8.3f}")

    # ============================== GRAPH 2: metrics bar chart
    labels_metric = ["Accuracy", "Precision", "Recall", "F1"]
    x = np.arange(len(labels_metric)); w = 0.26
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - w, attn_m, w, label="Attention", color=C_ATTN)
    ax.bar(x, lstm_m, w, label="LSTM", color=C_LSTM)
    ax.bar(x + w, thr_metrics, w, label="Threshold", color=C_THRESH)
    ax.set_xticks(x); ax.set_xticklabels(labels_metric)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
    ax.set_title("Sensor branch: model comparison (test set)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig("metrics_comparison.png", dpi=150)
    print("Saved metrics_comparison.png")

    # ============================== GRAPH 1: early detection over time
    # Pick the test fire session, take its FIRST window, and slide the model
    # across the whole session timestep by timestep to get a probability curve.
    test_fire = [s for s in test_s if s in fire_s]
    if test_fire:
        sid = test_fire[0]
        g = df[df["session"] == sid].reset_index(drop=True)
        feats = norm(g[FEATURE_COLS].values.astype(np.float32))
        labels = g["label"].values.astype(int)
        # For each timestep t >= WINDOW_SIZE-1, feed the trailing window and read last prob.
        ts, p_attn, p_lstm = [], [], []
        attn.eval(); lstm.eval()
        with torch.no_grad():
            for t in range(WINDOW_SIZE - 1, len(g)):
                win = torch.from_numpy(feats[t - WINDOW_SIZE + 1:t + 1]).unsqueeze(0).to(DEVICE)
                p_attn.append(torch.sigmoid(attn(win)[0, -1, 0]).item())
                p_lstm.append(torch.sigmoid(lstm(win)[0, -1, 0]).item())
                ts.append(t)
        # threshold curve on raw gas
        raw_gas = g["mq2"].values.astype(float)[WINDOW_SIZE - 1:]
        p_thr = (raw_gas > best_t).astype(float)
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.plot(ts, p_attn, color=C_ATTN, lw=2.4, label="Attention")
        ax.plot(ts, p_lstm, color=C_LSTM, lw=2.0, label="LSTM")
        ax.plot(ts, p_thr, color=C_THRESH, lw=1.6, ls="--", label="Threshold")
        ax.axhline(0.5, color="white", lw=0.8, ls=":", alpha=0.5)
        ax.text(ts[0], 0.52, "alarm line (0.5)", fontsize=8, color="gray")
        # shade where ground truth is fire
        fire_ts = [ts[i] for i in range(len(ts)) if labels[ts[i]] == 1]
        if fire_ts:
            ax.axvspan(min(fire_ts), max(fire_ts), color=C_FIRE, alpha=0.10, label="actual fire")
        ax.set_xlabel("Time (sensor reading #)"); ax.set_ylabel("Fire probability")
        ax.set_ylim(-0.05, 1.05); ax.set_title("Early detection: probability over time (test fire session)")
        ax.legend(loc="center right"); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig("early_detection.png", dpi=150)
        print("Saved early_detection.png")

    # ============================== GRAPH 3: attention heatmap
    # Take one fire window from the test set, get attention weights, average over heads.
    if len(Xte) > 0:
        # find a test window whose last label is fire, else use the last window
        idx = None
        for i in range(len(Yte)):
            if Yte[i, -1] == 1:
                idx = i; break
        if idx is None:
            idx = len(Xte) - 1
        win = torch.from_numpy(XteN[idx]).unsqueeze(0).to(DEVICE)
        attn.eval()
        with torch.no_grad():
            _, w = attn(win, return_attn=True)   # w: (batch, seq, seq) averaged over heads by torch
        w = w[0].cpu().numpy()  # (seq, seq): row = query timestep, col = attended timestep
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        im = ax.imshow(w, aspect="auto", cmap="inferno")
        ax.set_xlabel("Attended timestep (past →)")
        ax.set_ylabel("Query timestep")
        ax.set_title("Attention weights on a fire window\n(brighter = more focus)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout(); fig.savefig("attention_heatmap.png", dpi=150)
        print("Saved attention_heatmap.png")

    # ---- save a table for the slide ----
    with open("comparison_results.json", "w") as f:
        json.dump({n: {"accuracy": m[0], "precision": m[1], "recall": m[2], "f1": m[3]}
                   for n, m in zip(names, results)}, f, indent=2)
    print("Saved comparison_results.json")


if __name__ == "__main__":
    main()