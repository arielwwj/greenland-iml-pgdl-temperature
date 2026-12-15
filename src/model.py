# -*- coding: utf-8 -*-
"""Residual Physics-Guided Deep Learning (PGDL) LSTM architecture and loss."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset


class TimeSeriesDataset(Dataset):
    def __init__(self, x, y, s, ts_phys, ta_c, w_phys, lake_idx):
        self.x = torch.as_tensor(x, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32)
        self.s = torch.as_tensor(s, dtype=torch.float32)
        self.ts = torch.as_tensor(ts_phys, dtype=torch.float32)
        self.ta_c = torch.as_tensor(ta_c, dtype=torch.float32)
        self.w = torch.as_tensor(w_phys, dtype=torch.float32)
        self.idx = torch.as_tensor(np.asarray(lake_idx), dtype=torch.long)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i: int):
        return (
            self.x[i], self.y[i], self.s[i], self.ts[i],
            self.ta_c[i], self.w[i], self.idx[i],
        )


class PGDL_LSTM(nn.Module):
    """Residual LSTM with static lake attributes and learned lake embedding.

    T_pred = Ts_phys + delta_time(LSTM(x, s_full)) + static_branch_scale * delta_static(s_full)
    Only the time-varying residual delta_time is penalized toward zero by the physics loss.
    """

    def __init__(
        self,
        input_size: int,
        static_dim: int,
        n_lakes: int,
        emb_dim: int = 8,
        hidden_size: int = 128,
        dropout: float = 0.3,
        static_branch_scale: float = 1.0,
        use_embedding: bool = True,
        lstm_static: bool = True,
    ):
        super().__init__()
        self.use_embedding = bool(use_embedding) and emb_dim > 0
        self.lstm_static = bool(lstm_static)
        self.static_branch_scale = float(static_branch_scale)
        extra = emb_dim if self.use_embedding else 0
        if self.use_embedding:
            self.emb = nn.Embedding(n_lakes, emb_dim)
            nn.init.normal_(self.emb.weight, mean=0.0, std=0.05)

        lstm_extra = (static_dim + extra) if self.lstm_static else 0
        self.lstm = nn.LSTM(input_size + lstm_extra, hidden_size, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head_time = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        if self.lstm_static:
            self.head_static = nn.Sequential(
                nn.Linear(static_dim + extra, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )
        else:
            self.head_static = nn.Linear(static_dim, 1)
            nn.init.zeros_(self.head_static.weight)
            nn.init.zeros_(self.head_static.bias)

    def forward(self, x, s, ts_phys, lake_idx):
        _, seq_len, _ = x.shape
        if self.use_embedding:
            s_full = torch.cat([s, self.emb(lake_idx)], dim=1)
        else:
            s_full = s
        if self.lstm_static:
            s_rep = s_full.unsqueeze(1).expand(-1, seq_len, -1)
            lstm_in = torch.cat([x, s_rep], dim=2)
        else:
            lstm_in = x
        out, _ = self.lstm(lstm_in)
        h = self.drop(out[:, -1, :])
        delta_time = self.head_time(h).squeeze(1)
        delta_static = self.head_static(s_full if self.lstm_static else s).squeeze(1)
        t_pred = ts_phys.squeeze(1) + delta_time + self.static_branch_scale * delta_static
        return t_pred.unsqueeze(1), delta_time.unsqueeze(1)


def summer_weight(ta_c: torch.Tensor, alpha: float = 0.5, t0: float = 6.0, scale: float = 3.0):
    return 1.0 + alpha * torch.sigmoid((ta_c - t0) / scale)


def pgdl_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    ta_c: torch.Tensor,
    delta_residual: torch.Tensor,
    w_phys: torch.Tensor,
    delta_huber: float = 1.0,
    lambda_phys: float = 0.05,
    summer_alpha: float = 0.5,
    summer_t0: float = 6.0,
    summer_scale: float = 3.0,
) -> torch.Tensor:
    diff = pred.squeeze(1) - target.squeeze(1)
    abs_diff = torch.abs(diff)
    huber = torch.where(
        abs_diff <= delta_huber,
        0.5 * diff * diff,
        delta_huber * (abs_diff - 0.5 * delta_huber),
    )
    w_sum = summer_weight(ta_c.squeeze(1), alpha=summer_alpha, t0=summer_t0, scale=summer_scale)
    data_loss = (w_sum * huber).mean()
    phys_loss = (w_phys.squeeze(1) * (delta_residual.squeeze(1) ** 2)).mean()
    return data_loss + lambda_phys * phys_loss


@torch.no_grad()
def predict_numpy(model: nn.Module, x, s, ts_phys, lake_idx, device, batch_size: int = 2048) -> np.ndarray:
    model.eval()
    preds = []
    lake_idx = np.asarray(lake_idx, dtype=np.int64)
    for i in range(0, len(x), batch_size):
        xb = torch.as_tensor(x[i : i + batch_size], dtype=torch.float32, device=device)
        sb = torch.as_tensor(s[i : i + batch_size], dtype=torch.float32, device=device)
        tsb = torch.as_tensor(ts_phys[i : i + batch_size], dtype=torch.float32, device=device)
        ib = torch.as_tensor(lake_idx[i : i + batch_size], dtype=torch.long, device=device)
        yp, _ = model(xb, sb, tsb, ib)
        preds.append(yp.detach().cpu().numpy())
    return np.concatenate(preds, axis=0).reshape(-1)
