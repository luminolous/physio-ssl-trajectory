"""Tiny encoder following the job 3 ``ExternalEncoder`` contract, for tests and smokes (no pretrained weights).

Input float32 (batch, 32, 200), channels in ``ch_names`` order. ``encode``: per-channel linear filter over the window
(mixing only samples inside the window), mean over channels after a fixed channel embedding -> (batch, feat_dim).
"""

from __future__ import annotations

import torch
from torch import nn

WAY_EEG_GAL_CHANNELS = ("FP1 FP2 F7 F3 FZ F4 F8 FC5 FC1 FC2 FC6 T7 C3 CZ C4 T8 TP9 CP5 CP1 CP2 CP6 TP10 P7 P3 PZ P4 "
                        "P8 PO9 O1 OZ O2 PO10").split()


class ExternalEncoder(nn.Module):
    feat_dim: int = 16

    def __init__(self, ch_names: list[str], out_dim: int = 128, weights_path: str | None = None, frozen: bool = True):
        super().__init__()
        names = [n.strip().upper() for n in ch_names]
        if sorted(names) != sorted(WAY_EEG_GAL_CHANNELS):
            raise ValueError("expected the 32 WAY-EEG-GAL channels")
        if weights_path is not None:
            raise ValueError("the dummy encoder has no weights")
        self.frozen = frozen
        self.register_buffer("_order", torch.tensor([names.index(c) for c in WAY_EEG_GAL_CHANNELS]), persistent=False)
        self.temporal = nn.Linear(200, self.feat_dim)
        self.channel = nn.Parameter(torch.randn(32, self.feat_dim) * 0.1)
        self.dropout = nn.Dropout(0.1)
        self.proj = nn.Linear(self.feat_dim, out_dim)
        if frozen:
            for p in (*self.temporal.parameters(), self.channel):
                p.requires_grad_(False)

    def train(self, mode: bool = True) -> "ExternalEncoder":
        super().train(mode)
        if self.frozen:
            self.dropout.eval()
        return self

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != torch.float32 or x.ndim != 3 or x.shape[1:] != (32, 200):
            raise ValueError("expected float32 (batch, 32, 200)")
        h = torch.tanh(self.temporal(x.index_select(1, self._order)) + self.channel)
        out = self.dropout(h.mean(dim=1))
        return out.detach() if self.frozen else out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.encode(x))
