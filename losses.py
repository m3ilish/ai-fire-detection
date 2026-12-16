"""
losses.py
---------
Time-weighted early-detection loss for the sensor branch.

Idea (adapted from the reference implementation):
  * Start from a standard per-timestep BCEWithLogitsLoss.
  * Add an "earliness" penalty that is LARGEST early in the sequence and decays
    over time, applied only to fire timesteps. This pushes the model to raise the
    alarm as soon as the readings look like fire, instead of waiting until the end.

Expected shapes:
  * logits : (batch, seq_len) or (batch, seq_len, 1)   <- per-timestep outputs
  * targets: (batch, seq_len) or (batch, seq_len, 1)   <- per-timestep labels (0/1)

pos_weight handles class imbalance (fire windows are far rarer than non-fire);
the reference noted roughly 5.6x more non-fire than fire events.
"""

import torch
import torch.nn as nn


class TimeWeightedEarlyDetectionLoss(nn.Module):
    def __init__(self, lambda_early: float = 5.0, gamma: float = 1.0, pos_weight=None):
        super().__init__()
        self.lambda_early = lambda_early
        self.gamma = gamma

        if pos_weight is not None and not isinstance(pos_weight, torch.Tensor):
            pos_weight = torch.tensor([float(pos_weight)])
        self.register_buffer("pos_weight", pos_weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.dim() == 3:
            logits = logits.squeeze(-1)
        if targets.dim() == 3:
            targets = targets.squeeze(-1)
        targets = targets.float()

        bce = nn.BCEWithLogitsLoss(reduction="none", pos_weight=self.pos_weight)
        loss_bce = bce(logits, targets)               # (batch, seq_len)

        # Earliness weight: highest at t=0, decaying across the window.
        seq_len = logits.shape[1]
        t = torch.arange(1, seq_len + 1, device=logits.device, dtype=torch.float32)
        time_progress = t / seq_len
        earliness_weight = torch.exp(-self.gamma * time_progress).unsqueeze(0)

        # Apply the extra penalty only on fire timesteps.
        fire_mask = (targets > 0).float()
        early_penalty = (loss_bce * earliness_weight * fire_mask).sum() / (
            fire_mask.sum() + 1e-6
        )

        base_loss = loss_bce.mean()
        return base_loss + self.lambda_early * early_penalty
