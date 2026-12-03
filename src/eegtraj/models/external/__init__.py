"""External EEG encoders behind the job 3 contract (``ExternalEncoder``; contributor-jobs.md, SSL-25 / SSL-26).

:class:`ExternalTokenEncoder` lets ``StreamDecoder`` use such an encoder like the stage 1 ``CausalEncoder``: one token per
0.2 s patch from the 2 s window that ends at the patch's last sample (window 200, patch 20 at 100 Hz), so the decoder
stays causal. The pooled features ``encode(x)`` are the frozen-cacheable part; the contract's projection ``proj``
(feat_dim -> out_dim) is applied by the decoder after the tokens and trains in both settings.

Registered models (``model.encoder.model``): ``labram`` (LaBraM-Base, ``labram_encoder.py``) and ``dummy``
(a tiny contract-following encoder for tests and smokes).
"""

from __future__ import annotations

import importlib

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

MODELS = {"labram": "eegtraj.models.external.labram_encoder", "dummy": "eegtraj.models.external.dummy_encoder"}


class ExternalTokenEncoder(nn.Module):
    """Wraps a contract ``ExternalEncoder`` for ``StreamDecoder``.

    ``forward(win)`` (B, 32, 200) -> (B, 1, feat_dim): pooled features before the projection (cacheable when frozen).
    ``project(feat)`` -> (..., out_dim): the contract's trainable ``proj``. ``frozen`` follows the decoder setting.
    ``chunk``: windows per ``encode`` call without gradients (frozen setting, evaluation).
    ``grad_chunk``: windows per ``encode`` call when gradients reach the encoder (fine-tune training). Each such chunk is
    gradient-checkpointed: only its input is kept and the forward is recomputed in backward (same values and RNG
    state), so memory scales with ``grad_chunk`` instead of with every window of the batch.
    """

    patch = 20
    window = 200

    def __init__(self, external: nn.Module, frozen: bool, chunk: int = 512, grad_chunk: int = 64):
        super().__init__()
        self.external, self.frozen, self.chunk, self.grad_chunk = external, frozen, int(chunk), int(grad_chunk)
        self.d_feat = int(external.feat_dim)
        self.d_out = int(external.proj.out_features)

    def forward(self, win: torch.Tensor) -> torch.Tensor:
        win = win.float()
        grads = torch.is_grad_enabled() and any(p.requires_grad for n, p in self.external.named_parameters()
                                                if not n.startswith("proj."))
        if not grads:
            parts = [self.external.encode(win[i:i + self.chunk]) for i in range(0, win.shape[0], self.chunk)]
        else:
            parts = [checkpoint(self.external.encode, win[i:i + self.grad_chunk], use_reentrant=False)
                     for i in range(0, win.shape[0], self.grad_chunk)]
        return torch.cat(parts).unsqueeze(1)

    def project(self, feat: torch.Tensor) -> torch.Tensor:
        return self.external.proj(feat)

    def projection_parameters(self):
        return self.external.proj.parameters()

    def train(self, mode: bool = True) -> "ExternalTokenEncoder":
        super().train(mode)
        self.external.train(mode)  # the contract keeps a frozen backbone in eval mode
        return self


def build_external(enc_cfg: dict, ch_names: list[str], setting: str) -> tuple[ExternalTokenEncoder, dict]:
    """Build from ``enc_cfg``: ``model`` (key of MODELS), ``weights_path`` (None: random weights, SSL-26 control),
    ``random_seed`` (seeds every random part, also ``proj``, so repeated builds are identical), ``out_dim``, ``chunk``,
    ``grad_chunk``."""
    name = enc_cfg["model"]
    module = importlib.import_module(MODELS[name])
    weights = enc_cfg.get("weights_path")
    torch.manual_seed(int(enc_cfg.get("random_seed", 0)))
    ext = module.ExternalEncoder(list(ch_names), out_dim=int(enc_cfg.get("out_dim", 128)), weights_path=weights,
                                 frozen=setting == "frozen")
    info = {"source": "external", "model": name, "module": MODELS[name], "weights_path": weights,
            "random_seed": int(enc_cfg.get("random_seed", 0)), "feat_dim": int(ext.feat_dim),
            "upstream_revision": getattr(module, "UPSTREAM_REVISION", None),
            "checkpoint_sha256": getattr(module, "CHECKPOINT_SHA256", None) if weights else None}
    enc = ExternalTokenEncoder(ext, frozen=setting == "frozen", chunk=int(enc_cfg.get("chunk", 512)),
                               grad_chunk=int(enc_cfg.get("grad_chunk", 64)))
    return enc, info
