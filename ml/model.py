#!/usr/bin/env python3
"""BiGRU / BiLSTM architectures for 29-class TSL-51 landmark classification."""

from __future__ import annotations

import torch
import torch.nn as nn


class SignRNN(nn.Module):
    def __init__(
        self,
        in_dim: int,
        num_classes: int = 29,
        rnn_type: str = "gru",
        hidden_size: int = 128,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.num_classes = num_classes
        self.rnn_type = rnn_type.lower()
        self.hidden_size = hidden_size

        self.input_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_size),
            nn.GELU(),
            nn.Dropout(0.2),
        )

        if self.rnn_type == "gru":
            rnn_cls = nn.GRU
        elif self.rnn_type == "lstm":
            rnn_cls = nn.LSTM
        else:
            raise ValueError(f"Unsupported rnn_type: {rnn_type}")

        self.rnn = rnn_cls(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3,
        )

        pooled_dim = hidden_size * 4  # mean_pool (2H) + max_pool (2H)
        self.head = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Dropout(0.35),
            nn.Linear(pooled_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, in_dim)
        h = self.input_proj(x)
        out, _ = self.rnn(h)  # (B, T, 2*hidden_size)
        mean_pool = out.mean(dim=1)
        max_pool = out.amax(dim=1)
        pooled = torch.cat([mean_pool, max_pool], dim=-1)
        return self.head(pooled)
