"""Deep Learning forecasters (PyTorch): LSTM, GRU, 1D-CNN (dilated causal, TCN-style), CNN-LSTM.

Every network maps a window [batch, window, n_features] -> one predicted (scaled) return.
"""
from __future__ import annotations

import torch
from torch import nn


class RNNNet(nn.Module):
    def __init__(self, n_feat: int, units: int, layers: int, dropout: float, cell: str):
        super().__init__()
        rnn = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn(n_feat, units, num_layers=layers, batch_first=True,
                       dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(units, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(self.drop(out[:, -1])).squeeze(-1)


class CausalConv(nn.Module):
    def __init__(self, c_in, c_out, k, dilation, dropout):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(c_in, c_out, k, dilation=dilation)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):  # x: [B, C, T]
        y = self.conv(nn.functional.pad(x, (self.pad, 0)))  # left padding only = causal
        return self.drop(self.act(y)) + self.res(x)


class CNNNet(nn.Module):
    """TCN-style stack of dilated causal convolutions (dilations 1, 2, 4, ...)."""

    def __init__(self, n_feat: int, units: int, layers: int, dropout: float, kernel: int = 3):
        super().__init__()
        blocks, c = [], n_feat
        for i in range(layers):
            blocks.append(CausalConv(c, units, kernel, 2 ** i, dropout))
            c = units
        self.tcn = nn.Sequential(*blocks)
        self.head = nn.Linear(units, 1)

    def forward(self, x):
        h = self.tcn(x.transpose(1, 2))
        return self.head(h[:, :, -1]).squeeze(-1)


class CNNLSTMNet(nn.Module):
    def __init__(self, n_feat: int, units: int, layers: int, dropout: float, kernel: int = 3):
        super().__init__()
        self.conv = CausalConv(n_feat, units, kernel, 1, dropout)
        self.lstm = nn.LSTM(units, units, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(units, 1)

    def forward(self, x):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.lstm(h)
        return self.head(self.drop(out[:, -1])).squeeze(-1)


def make_net(kind: str, n_feat: int, hp: dict) -> nn.Module:
    u, L, d = hp["units"], hp["layers"], hp["dropout"]
    if kind in ("lstm", "gru"):
        return RNNNet(n_feat, u, L, d, kind)
    if kind == "cnn":
        return CNNNet(n_feat, u, L, d)
    if kind == "cnn_lstm":
        return CNNLSTMNet(n_feat, u, L, d)
    raise ValueError(kind)
