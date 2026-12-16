"""
plot_heatmap.py  — standalone attention heatmap (15-timestep crop)
Run from ~/GP:
    python plot_heatmap.py --csv sensor_data_mine.csv
"""

import argparse
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models.attention_model import SensorAttentionModel
from losses import TimeWeightedEarlyDetectionLoss
from torch.utils.data import TensorDataset, DataLoader
from utils.config import WINDOW_SIZE, NUM_FEATURES, DEVICE

FEATURE_COLS = ["temperature", "humidity", "mq2"]

def build_windows(df, sessions):
    X, Y = [], []
    for sid in sessions:
        g = df[df["session"] == sid].reset_index(drop=True)
        feats = g[FEATURE_COLS].values.astype(np.float32)
        labels = g["label"].values.astype(np.float32)
        for i in range(len(g) - WINDOW_SIZE + 1):
            X.append(feats[i:i + WINDOW_SIZE])
            Y.append(labels[i:i + WINDOW_SIZE])
    return np.array(X, np.float32), np.array(Y, np.float32)

def stratified_split(df):
    rng = np.random.default_rng(42)
    info = [(sid, 1 in df.loc[df["session"]==sid,"label"].unique())
            for sid in df["session"].unique()]
    fire    = [s for s,f in info if f]
    nonfire = [s for s,f in info if not f]
    rng.shuffle(fire); rng.shuffle(nonfire)
    train = fire[:3] + nonfire[:5]
    val   = fire[3:4] + nonfire[5:6]
    test  = fire[4:]  + nonfire[6:]
    return train, val, test

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--epochs", type=int, default=50)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    train_s, val_s, test_s = stratified_split(df)

    Xtr, Ytr = build_windows(df, train_s)
    Xva, Yva = build_windows(df, val_s)
    Xte, Yte = build_windows(df, test_s)

    mean = Xtr.reshape(-1, NUM_FEATURES).mean(0)
    std  = Xtr.reshape(-1, NUM_FEATURES).std(0) + 1e-6
    norm = lambda a: (a - mean) / std
    XtrN, XvaN, XteN = norm(Xtr), norm(Xva), norm(Xte)

    # --- train attention model ---
    pw = max(int(Ytr.size - Ytr.sum()), 1) / max(int(Ytr.sum()), 1)
    model = SensorAttentionModel().to(DEVICE)
    crit  = TimeWeightedEarlyDetectionLoss(pos_weight=pw).to(DEVICE)
    opt   = torch.optim.Adam(model.parameters(), lr=1e-3)

    tl = DataLoader(TensorDataset(torch.from_numpy(XtrN), torch.from_numpy(Ytr)),
                    batch_size=32, shuffle=True)
    vl = DataLoader(TensorDataset(torch.from_numpy(XvaN), torch.from_numpy(Yva)),
                    batch_size=32, shuffle=False)

    best, no_imp, best_state = float("inf"), 0, None
    for ep in range(1, args.epochs + 1):
        model.train()
        for xb, yb in tl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(); crit(model(xb), yb).backward(); opt.step()
        model.eval(); vl_loss = 0.0
        with torch.no_grad():
            for xb, yb in vl:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                vl_loss += crit(model(xb), yb).item() * xb.size(0)
        vl_loss /= max(len(vl.dataset), 1)
        if vl_loss < best:
            best = vl_loss; no_imp = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= 7: break
    model.load_state_dict(best_state)
    print(f"Trained. Best val loss: {best:.4f}")

    # --- pick a fire window from test set ---
    idx = next((i for i in range(len(Yte)) if Yte[i, -1] == 1), len(Xte) - 1)
    win = torch.from_numpy(XteN[idx]).unsqueeze(0).to(DEVICE)

    model.eval()
    with torch.no_grad():
        _, w = model(win, return_attn=True)
    w = w[0].cpu().numpy()  # (30, 30)

    # --- plot: first 15 timesteps only ---
    N = 15
    w15 = w[:N, :N]

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(w15, aspect="equal", cmap="inferno",
                   vmin=0, vmax=w15.max())
    ax.set_xticks(range(N))
    ax.set_yticks(range(N))
    ax.set_xlabel("Attended timestep (past →)", fontsize=12)
    ax.set_ylabel("Query timestep", fontsize=12)
    ax.set_title("Attention weights on a fire window\n(brighter = more focus)", fontsize=13)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig("attention_heatmap.png", dpi=150, bbox_inches="tight")
    print("Saved attention_heatmap.png")

if __name__ == "__main__":
    main()