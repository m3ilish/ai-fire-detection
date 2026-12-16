

import math
import torch
import torch.nn as nn

from utils.config import (
    EMBED_DIM,
    NUM_HEADS,
    NUM_FEATURES,
)


class SensorAttentionModel(nn.Module):
    def __init__(
        self,
        num_features: int = NUM_FEATURES,
        embed_dim: int = EMBED_DIM,
        num_heads: int = NUM_HEADS,
        ff_dim: int | None = None,
        dropout: float = 0.1,
        max_len: int = 512,
    ):
        super().__init__()

        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})."
            )

        ff_dim = ff_dim or (4 * embed_dim)

        self.embedding = nn.Linear(num_features, embed_dim)

        # Sublayer 1: causal multi-head self-attention over the time dimension.
        self.attention = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(embed_dim)

        # Sublayer 2: position-wise feed-forward network.
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim),
        )
        self.norm2 = nn.LayerNorm(embed_dim)

        self.input_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(embed_dim, 1)

        # Fixed sinusoidal positional encoding, precomputed once. As a buffer it
        # moves with .to(device) automatically.
        self.register_buffer(
            "positional_encoding",
            self._build_positional_encoding(max_len, embed_dim),
            persistent=False,
        )

    @staticmethod
    def _build_positional_encoding(max_len: int, embed_dim: int) -> torch.Tensor:
        pe = torch.zeros(max_len, embed_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embed_dim, 2, dtype=torch.float)
            * (-math.log(10000.0) / embed_dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].size(1)])
        return pe.unsqueeze(0)  # (1, max_len, embed_dim)

    def forward(self, sensor_tensor: torch.Tensor, return_attn: bool = False):
        if sensor_tensor.dim() != 3:
            raise ValueError(
                "Expected (batch, sequence_length, num_features), "
                f"got shape {tuple(sensor_tensor.shape)}."
            )
        if torch.isnan(sensor_tensor).any():
            raise ValueError("Input contains NaN — check for failed sensor reads.")

        seq_len = sensor_tensor.size(1)
        if seq_len > self.positional_encoding.size(1):
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_len "
                f"{self.positional_encoding.size(1)}."
            )

        # Causal mask: float mask with -inf above the diagonal, so timestep i
        # cannot attend to any future timestep j > i.
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(
            sensor_tensor.device
        )

        # 1. Embed + positional information.
        x = self.embedding(sensor_tensor)
        x = x + self.positional_encoding[:, :seq_len, :]
        x = self.input_dropout(x)

        # 2. Causal attention sublayer (residual + post-norm).
        #    NOTE: we pass an explicit attn_mask and do NOT also set is_causal=True,
        #    to avoid the redundant-mask conflict some torch versions warn about.
        attn_out, attn_weights = self.attention(
            x, x, x, attn_mask=causal_mask, need_weights=return_attn
        )
        x = self.norm1(x + attn_out)

        # 3. Feed-forward sublayer (residual + post-norm).
        x = self.norm2(x + self.feed_forward(x))

        # 4. Classify at EVERY timestep -> (batch, seq_len, 1).
        logits = self.classifier(x)

        if return_attn:
            return logits, attn_weights
        return logits


@torch.no_grad()
def predict_fire(model: SensorAttentionModel, sensor_tensor: torch.Tensor) -> torch.Tensor:
    """LIVE inference: returns the CURRENT-moment fire probability, shape (batch, 1).

    The model produces a prediction at every timestep; for a real-time decision we
    take the most recent one (last timestep). This keeps main.py unchanged.
    """
    model.eval()
    logits = model(sensor_tensor)          # (batch, seq_len, 1)
    last_logit = logits[:, -1, :]          # (batch, 1) -> the "now" prediction
    return torch.sigmoid(last_logit)
