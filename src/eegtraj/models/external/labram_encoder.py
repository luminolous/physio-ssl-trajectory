"""LaBraM-Base adapter for WAY-EEG-GAL. Dependencies: torch, numpy, scipy.

Upstream: https://github.com/935963004/LaBraM, revision
c431221e6cfd23dbfa9950e0180682fb322b0548. The backbone is a specialization
of ``modeling_finetune.py`` to the released Base checkpoint and its official
mean-pooling path. The code keeps upstream parameter names and operations,
with native Torch equivalents for the required timm/einops operations.

Input is float32 (B, 32, 200), at 100 Hz, CAR and per-subject z-scored.
All 32 electrodes are selected by name and sorted in upstream montage order.
Resampling is a window-local 2x polyphase FIR on an endpoint-aligned grid.
The 400 samples form two 200-sample time patches per channel. The FIR can mix
samples within the available history, extending its boundaries with edge
values from the same window. The final resampled value equals the measured
endpoint. Upsampling cannot restore information lost in prior downsampling.

Upstream expects one input unit to represent 100 microvolts. Here the input
values are dimensionless z-scores. CONFIG['input_gain'] numerically adapts
them to the encoder's input scale with a provisional gain of 1.0. This is
an amplitude-domain assumption. Recovering the post-CAR physical scale would
require the original mean, standard deviation, and verified source units.
The distribution can differ from pretraining. Any gain calibration must be
chosen using only training/validation subjects inside the evaluation fold.

The owner's transductive SSL protocol uses unlabeled WAY-EEG-GAL from all 12
subjects and keeps held-out trajectory labels out of training/model selection.
LaBraM's paper (Appendix D) also lists Grasp and Lift EEG Challenge data;
exact overlap of subjects/recordings in this checkpoint is unverified. This
adapter sees only the supplied window and uses no labels. Upstream research
normalization may use future EEG. Synthetic checks establish engineering
behavior only.

LaBraM code by Wei-Bang Jiang, based on BEiT-v2, timm, DeiT, and DINO:
https://github.com/microsoft/unilm/tree/master/beitv2
https://github.com/rwightman/pytorch-image-models/tree/master/timm
https://github.com/facebookresearch/deit/
https://github.com/facebookresearch/dino

MIT License

Copyright (c) 2024 Weibang Jiang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
import shutil
from argparse import Namespace
from collections.abc import Mapping
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import torch
from scipy.signal import resample_poly
from torch import nn

try:
    from numpy._core.multiarray import scalar as _numpy_scalar
except ImportError:  # NumPy 1.x uses the original module path.
    from numpy.core.multiarray import scalar as _numpy_scalar


CONFIG = {
    "input_hz": 100,
    "model_hz": 200,
    "input_samples": 200,
    "patch_samples": 200,
    "input_gain": 1.0,  # not stated in paper: gain for dimensionless input
    "resample_padtype": "edge",  # not stated in paper: window-only extension
    "feat_dim": 200,
    "out_dim": 128,
    "conv_width": 8,
    "depth": 12,
    "attention_heads": 10,
    "mlp_ratio": 4,
    "channel_slots": 128,
    "time_slots": 16,
    "norm_eps": 1e-6,
    "init_std": 0.02,
    "layer_scale": 0.1,
    "dropout": 0.0,
    "attention_dropout": 0.0,
    "drop_path_rate": 0.1,  # official Base fine-tuning recipe
    "download_timeout_s": 60,
    "download_chunk_bytes": 1024 * 1024,
}

WAY_EEG_GAL_CHANNELS = tuple(
    "FP1 FP2 F7 F3 FZ F4 F8 FC5 FC1 FC2 FC6 T7 C3 CZ C4 T8 "
    "TP9 CP5 CP1 CP2 CP6 TP10 P7 P3 PZ P4 P8 PO9 O1 OZ O2 PO10".split()
)
# Exact order of the upstream utils.py montage, restricted to its prefix
# through the last electrode required by WAY-EEG-GAL. Slot zero is CLS.
_OFFICIAL_MONTAGE_PREFIX = (
    "FP1 FPZ FP2 AF9 AF7 AF5 AF3 AF1 AFZ AF2 AF4 AF6 AF8 AF10 "
    "F9 F7 F5 F3 F1 FZ F2 F4 F6 F8 F10 "
    "FT9 FT7 FC5 FC3 FC1 FCZ FC2 FC4 FC6 FT8 FT10 "
    "T9 T7 C5 C3 C1 CZ C2 C4 C6 T8 T10 "
    "TP9 TP7 CP5 CP3 CP1 CPZ CP2 CP4 CP6 TP8 TP10 "
    "P9 P7 P5 P3 P1 PZ P2 P4 P6 P8 P10 "
    "PO9 PO7 PO5 PO3 PO1 POZ PO2 PO4 PO6 PO8 PO10 O1 OZ O2"
).split()
_CHANNEL_IDS = {name: index for index, name in enumerate(_OFFICIAL_MONTAGE_PREFIX, 1)}
_CANONICAL_CHANNELS = tuple(sorted(WAY_EEG_GAL_CHANNELS, key=_CHANNEL_IDS.__getitem__))

UPSTREAM_REVISION = "c431221e6cfd23dbfa9950e0180682fb322b0548"
CHECKPOINT_NAME = "labram-base.pth"
CHECKPOINT_URL = (
    f"https://raw.githubusercontent.com/935963004/LaBraM/{UPSTREAM_REVISION}"
    f"/checkpoints/{CHECKPOINT_NAME}"
)
CHECKPOINT_BYTES = 96_612_769
CHECKPOINT_GIT_BLOB = "221148b5af403e9178629bb61e94b2e7d89ef172"
# Locally computed from the user-downloaded copy after verifying its size
# and pinned upstream Git blob. Windows file timestamps show 2026-12-02 UTC
# (creation and last write); the exact browser download time is unverified.
CHECKPOINT_SHA256 = "7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c"


def _verified_sha256(path: Path, expected_sha256: str | None = None) -> str:
    """Verify the exact checkpoint bytes and return their raw SHA-256."""
    size = path.stat().st_size
    if size != CHECKPOINT_BYTES:
        raise ValueError(f"Unexpected LaBraM checkpoint size: {size} bytes")
    sha256 = hashlib.sha256()
    blob_id = hashlib.sha1(f"blob {size}\0".encode("ascii"), usedforsecurity=False)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CONFIG["download_chunk_bytes"]), b""):
            sha256.update(chunk)
            blob_id.update(chunk)
    digest = sha256.hexdigest()
    for expected in (CHECKPOINT_SHA256, expected_sha256):
        if expected is not None and digest != expected:
            raise ValueError("LaBraM checkpoint SHA-256 mismatch")
    if blob_id.hexdigest() != CHECKPOINT_GIT_BLOB:
        raise ValueError("LaBraM checkpoint Git blob checksum mismatch")
    return digest


def download_weights(target_dir: str) -> str:
    """Download verified upstream weights and a provenance JSON outside the research repo.

    Return the absolute path to the complete checkpoint. The JSON records the
    actual download time (UTC), URL, byte count, upstream blob ID, and the
    locally computed raw file SHA-256.
    """
    directory = Path(target_dir).expanduser().resolve()
    for parent in (directory, *directory.parents):
        if (parent / ".git").exists() and (parent / "src" / "eegtraj").is_dir():
            raise ValueError("Use a checkpoint directory outside the research repository")
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / CHECKPOINT_NAME
    provenance = checkpoint.with_suffix(".pth.json")

    if checkpoint.exists():
        if provenance.exists():
            metadata = json.loads(provenance.read_text(encoding="utf-8"))
            if metadata.get("url") != CHECKPOINT_URL or not isinstance(metadata.get("sha256"), str):
                raise ValueError("LaBraM checkpoint provenance is invalid")
            _verified_sha256(checkpoint, metadata["sha256"])
            return str(checkpoint)
        if provenance.is_symlink():
            raise ValueError("LaBraM checkpoint provenance must be a regular file")
        # Validate a pre-existing user copy before doing anything with it.
        # A verified fresh download supplies the missing provenance timestamp.
        _verified_sha256(checkpoint)

    temporary_checkpoint = temporary_metadata = None
    try:
        with NamedTemporaryFile(dir=directory, suffix=".part", delete=False) as stream:
            temporary_checkpoint = Path(stream.name)
            with urlopen(CHECKPOINT_URL, timeout=CONFIG["download_timeout_s"]) as response:
                shutil.copyfileobj(response, stream, length=CONFIG["download_chunk_bytes"])
        downloaded_at = datetime.now(timezone.utc).isoformat()
        metadata = {
            "url": CHECKPOINT_URL,
            "upstream_revision": UPSTREAM_REVISION,
            "downloaded_at_utc": downloaded_at,
            "size_bytes": temporary_checkpoint.stat().st_size,
            "git_blob_sha1": CHECKPOINT_GIT_BLOB,
            "sha256": _verified_sha256(temporary_checkpoint),
        }
        with NamedTemporaryFile(dir=directory, suffix=".part", delete=False,
                                mode="w", encoding="utf-8") as stream:
            temporary_metadata = Path(stream.name)
            json.dump(metadata, stream, indent=2)
            stream.write("\n")
        temporary_checkpoint.replace(checkpoint)
        temporary_metadata.replace(provenance)
    finally:
        if temporary_checkpoint is not None:
            temporary_checkpoint.unlink(missing_ok=True)
        if temporary_metadata is not None:
            temporary_metadata.unlink(missing_ok=True)
    return str(checkpoint)


@lru_cache(maxsize=4)
def _resampling_matrix(samples: int, up: int, down: int, padtype: str) -> torch.Tensor:
    """Build a (samples, output_samples) linear FIR operator in float32."""
    basis = np.eye(samples, dtype=np.float64)
    # not stated in paper: reverse the axis to anchor the polyphase grid to t=0.
    matrix = resample_poly(basis[:, ::-1], up, down, axis=-1, padtype=padtype)[:, ::-1]
    matrix[:, -1] = basis[:, -1]  # preserve the measured prediction endpoint exactly
    return torch.from_numpy(matrix.astype(np.float32, order="C"))


class _TemporalConv(nn.Module):
    """Official Base convolutional embedding, (B, C, A, 200) -> (B, C*A, 200)."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, width, (1, 15), stride=(1, 8), padding=(0, 7))
        self.norm1 = nn.GroupNorm(4, width)
        self.gelu1 = nn.GELU()
        self.conv2 = nn.Conv2d(width, width, (1, 3), padding=(0, 1))
        self.norm2 = nn.GroupNorm(4, width)
        self.gelu2 = nn.GELU()
        self.conv3 = nn.Conv2d(width, width, (1, 3), padding=(0, 1))
        self.norm3 = nn.GroupNorm(4, width)
        self.gelu3 = nn.GELU()

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        x = patches.flatten(1, 2).unsqueeze(1)
        x = self.gelu1(self.norm1(self.conv1(x)))
        x = self.gelu2(self.norm2(self.conv2(x)))
        x = self.gelu3(self.norm3(self.conv3(x)))
        return x.permute(0, 2, 3, 1).flatten(2)


class _Attention(nn.Module):
    """Base attention with Q/K LayerNorm and bias-free QKV projection."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        head_dim = dim // heads
        self.scale = head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = nn.LayerNorm(head_dim, eps=CONFIG["norm_eps"])
        self.k_norm = nn.LayerNorm(head_dim, eps=CONFIG["norm_eps"])
        self.attn_drop = nn.Dropout(CONFIG["attention_dropout"])
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(CONFIG["dropout"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, dim = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = self.q_norm(q).type_as(v) * self.scale
        k = self.k_norm(k).type_as(v)
        attention = self.attn_drop((q @ k.transpose(-2, -1)).softmax(dim=-1))
        x = (attention @ v).transpose(1, 2).reshape(batch, tokens, dim)
        return self.proj_drop(self.proj(x))


class _Mlp(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        width = dim * CONFIG["mlp_ratio"]
        self.fc1 = nn.Linear(dim, width)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(width, dim)
        self.drop = nn.Dropout(CONFIG["dropout"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.act(self.fc1(x))))


class _DropPath(nn.Module):
    def __init__(self, probability: float) -> None:
        super().__init__()
        self.probability = probability

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.probability == 0:
            return x
        keep = 1 - self.probability
        mask = torch.rand((x.shape[0], 1, 1), device=x.device, dtype=x.dtype)
        return x.div(keep) * (mask + keep).floor()


class _Block(nn.Module):
    def __init__(self, dim: int, drop_path: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=CONFIG["norm_eps"])
        self.attn = _Attention(dim, CONFIG["attention_heads"])
        self.norm2 = nn.LayerNorm(dim, eps=CONFIG["norm_eps"])
        self.mlp = _Mlp(dim)
        self.drop_path = _DropPath(drop_path)
        self.gamma_1 = nn.Parameter(torch.full((dim,), CONFIG["layer_scale"]))
        self.gamma_2 = nn.Parameter(torch.full((dim,), CONFIG["layer_scale"]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        return x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))


class _LaBraMBase(nn.Module):
    """Pinned upstream Base feature path with absolute positions and no classifier."""

    def __init__(self) -> None:
        super().__init__()
        dim = CONFIG["feat_dim"]
        self.patch_embed = _TemporalConv(CONFIG["conv_width"])
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, CONFIG["channel_slots"] + 1, dim))
        self.time_embed = nn.Parameter(torch.zeros(1, CONFIG["time_slots"], dim))
        self.pos_drop = nn.Dropout(CONFIG["dropout"])
        drop_paths = torch.linspace(0, CONFIG["drop_path_rate"], CONFIG["depth"]).tolist()
        self.blocks = nn.ModuleList(_Block(dim, rate) for rate in drop_paths)
        self.fc_norm = nn.LayerNorm(dim, eps=CONFIG["norm_eps"])

        for embedding in (self.cls_token, self.pos_embed, self.time_embed):
            nn.init.trunc_normal_(embedding, std=CONFIG["init_std"])
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=CONFIG["init_std"])
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        with torch.no_grad():
            for layer, block in enumerate(self.blocks, start=1):
                block.attn.proj.weight.div_(math.sqrt(2 * layer))
                block.mlp.fc2.weight.div_(math.sqrt(2 * layer))

    def forward_features(self, patches: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        """(B, 32, 2, 200) and (33,) IDs -> (B, 200) pooled encoder features."""
        batch, channels, windows, _ = patches.shape
        tokens = self.patch_embed(patches)
        tokens = torch.cat((self.cls_token.expand(batch, -1, -1), tokens), dim=1)
        position = self.pos_embed.index_select(1, position_ids)
        spatial = position[:, 1:].unsqueeze(2).expand(batch, -1, windows, -1).flatten(1, 2)
        tokens = tokens + torch.cat((position[:, :1].expand(batch, -1, -1), spatial), dim=1)
        temporal = self.time_embed[:, :windows].unsqueeze(1).expand(batch, channels, -1, -1)
        tokens[:, 1:] += temporal.flatten(1, 2)
        tokens = self.pos_drop(tokens)
        for block in self.blocks:
            tokens = block(tokens)
        return self.fc_norm(tokens[:, 1:].mean(dim=1))


_PRETRAIN_ONLY_STUDENT_KEYS = {
    "mask_token", "norm.weight", "norm.bias", "lm_head.weight", "lm_head.bias",
}


def _load_backbone_state(backbone: _LaBraMBase, checkpoint: object) -> None:
    """Use the upstream model/module and student prefixes, with strict backbone validation."""
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Expected an upstream LaBraM checkpoint mapping")
    state = checkpoint.get("model", checkpoint.get("module", checkpoint))
    if not isinstance(state, Mapping):
        raise ValueError("Expected a LaBraM model state dictionary")
    prefix = "student."
    student = {
        key.removeprefix(prefix): value
        for key, value in state.items()
        if isinstance(key, str) and key.startswith(prefix)
    }
    expected = backbone.state_dict()
    # The fine-tuning backbone has an identity token norm and a post-mean
    # fc_norm. The pretraining token norm is excluded. fc_norm starts with
    # weight 1, bias 0, as in official fine-tuning and can train with the backbone.
    downstream_norm = {"fc_norm.weight", "fc_norm.bias"}
    pretrained_keys = expected.keys() - downstream_norm
    missing = pretrained_keys - student.keys()
    unexpected = student.keys() - pretrained_keys - _PRETRAIN_ONLY_STUDENT_KEYS
    incompatible = [
        key for key in sorted(pretrained_keys & student.keys())
        if not isinstance(student[key], torch.Tensor) or student[key].shape != expected[key].shape
    ]
    if missing or unexpected or incompatible:
        raise ValueError(
            f"Invalid LaBraM-Base backbone: missing={sorted(missing)}, "
            f"unexpected={sorted(unexpected)}, invalid_tensor_or_shape={incompatible}"
        )
    state_to_load = {key: student[key] for key in pretrained_keys}
    state_to_load.update({key: expected[key] for key in downstream_norm})
    backbone.load_state_dict(state_to_load, strict=True)


class ExternalEncoder(nn.Module):
    """LaBraM-Base and a trainable linear projection for 32-channel WAY-EEG-GAL."""

    feat_dim: int = CONFIG["feat_dim"]

    def __init__(
        self,
        ch_names: list[str],
        out_dim: int = CONFIG["out_dim"],
        weights_path: str | None = None,
        frozen: bool = True,
    ) -> None:
        super().__init__()
        if any(not isinstance(name, str) for name in ch_names):
            raise TypeError("All EEG channel names must be strings")
        names = [name.strip().upper() for name in ch_names]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate EEG channel names after normalization")
        missing = set(WAY_EEG_GAL_CHANNELS) - set(names)
        unknown = set(names) - set(WAY_EEG_GAL_CHANNELS)
        if missing or unknown:
            raise ValueError(f"Invalid WAY-EEG-GAL montage: missing={sorted(missing)}, unknown={sorted(unknown)}")
        if not isinstance(out_dim, int) or isinstance(out_dim, bool) or out_dim <= 0:
            raise ValueError("out_dim must be a positive integer")

        self.frozen = frozen
        self.input_gain = float(CONFIG["input_gain"])
        if not math.isfinite(self.input_gain) or self.input_gain <= 0:
            raise ValueError("Configured EEG input gain must be positive and finite")
        self.register_buffer("_channel_order", torch.tensor([names.index(ch) for ch in _CANONICAL_CHANNELS]),
                             persistent=False)
        self.register_buffer("_position_ids", torch.tensor([0, *(_CHANNEL_IDS[ch] for ch in _CANONICAL_CHANNELS)]),
                             persistent=False)
        samples = CONFIG["input_samples"]
        divisor = math.gcd(CONFIG["model_hz"], CONFIG["input_hz"])
        matrix = _resampling_matrix(samples, CONFIG["model_hz"] // divisor,
                                    CONFIG["input_hz"] // divisor, CONFIG["resample_padtype"])
        self.register_buffer("_resample", matrix, persistent=False)
        self.backbone = _LaBraMBase()
        self.proj = nn.Linear(self.feat_dim, out_dim)

        if weights_path is not None:
            path = Path(weights_path).expanduser()
            _verified_sha256(path)
            try:
                # The verified checkpoint stores a Namespace and a float64
                # optimizer learning rate using NumPy's legacy pickle path.
                with torch.serialization.safe_globals([
                    Namespace,
                    (_numpy_scalar, "numpy.core.multiarray.scalar"),
                    np.dtype,
                    type(np.dtype(np.float64)),
                ]):
                    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            except pickle.UnpicklingError as exc:
                raise ValueError("The official checkpoint could not be loaded with weights_only=True") from exc
            _load_backbone_state(self.backbone, checkpoint)
        if self.frozen:
            self.backbone.requires_grad_(False).eval()

    def train(self, mode: bool = True) -> ExternalEncoder:
        """Preserve deterministic frozen features when any parent enters train mode."""
        super().train(mode)
        if self.frozen:
            self.backbone.eval()
        return self

    def _adapt_input(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 32, 200) z-scores at 100 Hz -> (B, 32, 2, 200) model-input patches."""
        if not isinstance(x, torch.Tensor) or x.dtype != torch.float32:
            raise TypeError("x must be a float32 torch.Tensor")
        shape = (len(WAY_EEG_GAL_CHANNELS), CONFIG["input_samples"])
        if x.ndim != 3 or x.shape[0] == 0 or x.shape[1:] != shape:
            raise ValueError(f"Expected x with shape (nonempty batch, {shape[0]}, {shape[1]})")
        channels = x.index_select(1, self._channel_order)
        resampled = (channels @ self._resample) * self.input_gain
        return resampled.unflatten(-1, (-1, CONFIG["patch_samples"]))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Map (B, 32, 200) dimensionless float32 EEG windows to (B, 200) features."""
        if self.frozen:
            with torch.no_grad():
                return self.backbone.forward_features(self._adapt_input(x), self._position_ids)
        return self.backbone.forward_features(self._adapt_input(x), self._position_ids)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project (B, 32, 200) input windows to (B, out_dim) features."""
        return self.proj(self.encode(x))
