"""External encoder (contributor job 3, LaBraM-Base adapter) and its hook into StreamDecoder.

The contributor's own acceptance checks (tests/contrib/labram_encoder_demo.py) run here on the copied module, plus:
same seed -> same random weights, the pretrained checkpoint (if present), frozen vs fine-tune gradients through the
decoder (proj always trainable), cached frozen features equal the direct path, and causality in the streaming decoder.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from eegtraj.models.decoder import StreamDecoder
from eegtraj.models.external import ExternalTokenEncoder, build_external
from eegtraj.models.external import labram_encoder as lab

CHANNELS = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6", "T7", "C3", "Cz", "C4", "T8", "TP9",
            "CP5", "CP1", "CP2", "CP6", "TP10", "P7", "P3", "Pz", "P4", "P8", "PO9", "O1", "Oz", "O2", "PO10"]
WEIGHTS = Path("../weights/labram/labram-base.pth")
DEMO = Path("tests/contrib/labram_encoder_demo.py")


@pytest.fixture(scope="module")
def demo():
    """The contributor's demo module, importing the copied adapter as ``labram_encoder``."""
    sys.modules["labram_encoder"] = lab
    spec = importlib.util.spec_from_file_location("labram_encoder_demo", DEMO)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    yield mod
    sys.modules.pop("labram_encoder", None)


def test_contributor_contract_checks(demo):
    torch.manual_seed(2026)
    adapter, _ = demo._check_contract(None)
    demo._check_signal_and_input_validation(adapter)
    demo._check_integrity_workflow()
    demo._check_checkpoint_schema(lab.ExternalEncoder(list(lab.WAY_EEG_GAL_CHANNELS)))


def test_same_seed_same_random_weights():
    torch.manual_seed(5)
    a = lab.ExternalEncoder(CHANNELS)
    torch.manual_seed(5)
    b = lab.ExternalEncoder(CHANNELS)
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
    assert sum(p.numel() for p in a.backbone.parameters()) == 5_819_936


@pytest.mark.skipif(not WEIGHTS.exists(), reason="LaBraM checkpoint not downloaded")
def test_pretrained_checkpoint_loads_strictly():
    enc = lab.ExternalEncoder(CHANNELS, weights_path=str(WEIGHTS))
    torch.manual_seed(0)
    rnd = lab.ExternalEncoder(CHANNELS)
    assert not torch.equal(enc.backbone.blocks[0].attn.qkv.weight, rnd.backbone.blocks[0].attn.qkv.weight)
    f = enc.encode(torch.randn(2, 32, 200))
    assert f.shape == (2, 200) and torch.isfinite(f).all()


def decoder(model: str, setting: str) -> StreamDecoder:
    enc, info = build_external({"model": model, "weights_path": None, "random_seed": 0, "out_dim": 16, "chunk": 7},
                               CHANNELS, setting)
    assert isinstance(enc, ExternalTokenEncoder) and info["source"] == "external"
    return StreamDecoder("direct", enc, ocular=False, freeze_encoder=setting == "frozen", d_fused=16, dropout=0.0)


@pytest.mark.parametrize("model", ["dummy", "labram"])
def test_frozen_trains_only_projection_finetune_trains_all(model):
    torch.manual_seed(0)
    eeg = torch.randn(2, 32, 180 + 20 * 2)
    out_idx = torch.tensor([[10, 30], [5, 39]])
    for setting in ("frozen", "finetune"):
        m = decoder(model, setting).train()
        m(eeg, None, out_idx)["y"].square().mean().backward()
        ext = m.encoder.external
        proj = list(ext.proj.parameters())
        backbone = [p for n, p in ext.named_parameters() if not n.startswith("proj.")]
        assert all(p.requires_grad and p.grad is not None and p.grad.abs().sum() > 0 for p in proj)
        if setting == "frozen":
            assert all(not p.requires_grad and p.grad is None for p in backbone)
        else:
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in backbone)


@pytest.mark.parametrize("model", ["dummy", "labram"])
def test_cached_frozen_tokens_equal_direct_path(model):
    torch.manual_seed(1)
    m = decoder(model, "frozen").eval()
    eeg = torch.randn(2, 32, 180 + 20 * 3)
    with torch.no_grad():
        tok = m.neural_tokens(eeg)
        assert tok.shape == (2, 3, m.encoder.d_feat)  # cached features are before the projection
        direct = m.features(eeg, None)
        cached = m.features(None, None, tokens=tok)
    torch.testing.assert_close(direct, cached)


@pytest.mark.parametrize("model", ["dummy", "labram"])
def test_streaming_decoder_is_causal(model):
    torch.manual_seed(2)
    m = decoder(model, "finetune").eval()
    eeg = torch.randn(1, 32, 180 + 20 * 4)
    later = eeg.clone()
    cut = 180 + 20 * 2  # patches 0 and 1 end before this sample
    later[:, :, cut:] = torch.randn_like(later[:, :, cut:]) * 100
    with torch.no_grad():
        a, b = m.neural_tokens(eeg), m.neural_tokens(later)
    torch.testing.assert_close(a[:, :2], b[:, :2])
    assert not torch.allclose(a[:, 2:], b[:, 2:])


def test_channel_order_follows_names():
    """Permuting the input channels together with ch_names gives the same features (mapping by name)."""
    torch.manual_seed(3)
    a = lab.ExternalEncoder(CHANNELS)
    perm = np.random.default_rng(0).permutation(32)
    b = lab.ExternalEncoder([CHANNELS[i] for i in perm])
    b.load_state_dict(a.state_dict())
    x = torch.randn(2, 32, 200)
    torch.testing.assert_close(a.encode(x), b.encode(x[:, perm]))


@pytest.mark.parametrize("model", ["dummy", "labram"])
def test_checkpointed_finetune_gradients_equal_plain(model):
    """Gradient checkpointing in the fine-tune setting gives the same gradients as the same chunks without it."""
    torch.manual_seed(4)
    eeg = torch.randn(2, 32, 180 + 20 * 3)
    out_idx = torch.tensor([[10, 50], [5, 59]])
    grads = {}
    for name in ("ckpt", "plain"):
        m = decoder(model, "finetune").train()
        m.encoder.grad_chunk = 2
        if name == "plain":
            m.encoder.forward = lambda win, enc=m.encoder: torch.cat(
                [enc.external.encode(win[i:i + 2].float()) for i in range(0, win.shape[0], 2)]).unsqueeze(1)
        torch.manual_seed(9)
        m(eeg, None, out_idx)["y"].square().mean().backward()
        grads[name] = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    assert grads["ckpt"].keys() == grads["plain"].keys()
    for n in grads["ckpt"]:
        torch.testing.assert_close(grads["ckpt"][n], grads["plain"][n], rtol=1e-4, atol=1e-6)
