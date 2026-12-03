"""CPU acceptance tests for the LaBraM-Base adapter on synthetic EEG windows.

Run ``python -B demo.py`` offline. For pretrained checks use
``--weights PATH`` or ``--download-dir PATH``. For parity checking, add
``--reference-source /path/to/pinned/modeling_finetune.py``. The optional
upstream reference imports timm and einops, which the adapter itself does
not require.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from torch import nn

import labram_encoder as labram
from labram_encoder import ExternalEncoder, WAY_EEG_GAL_CHANNELS, download_weights


# Reference IDs from pinned upstream utils.py, in the canonical 32-channel order.
OFFICIAL_POSITION_IDS = (
    0, 1, 3, 16, 18, 20, 22, 24, 28, 30, 32, 34, 38, 40, 42, 44, 46,
    48, 50, 52, 54, 56, 58, 60, 62, 64, 66, 68, 70, 80, 81, 82, 83,
)
OFFICIAL_MODEL_BLOB = "611bf7a8a36a25f7035cc45fcff0ca47fe971f79"


def _assert_raises(
    exception_type: type[Exception], message: str, operation: Callable[..., object], *args: object
) -> None:
    try:
        operation(*args)
    except exception_type as exc:
        assert message in str(exc), str(exc)
    else:
        raise AssertionError(f"Expected {exception_type.__name__}: {message}")


def _assert_gradients(module: nn.Module) -> None:
    grads = [parameter.grad for parameter in module.parameters()]
    assert grads and all(grad is not None and torch.isfinite(grad).all() for grad in grads)
    assert any(torch.count_nonzero(grad).item() > 0 for grad in grads if grad is not None)


def _check_contract(weights_path: str | None) -> tuple[ExternalEncoder, torch.Tensor]:
    """Check outputs, backbone shapes, deterministic caching, mapping, and gradients."""
    channels = [name.lower() for name in WAY_EEG_GAL_CHANNELS]
    x = torch.randn(2, len(channels), 200, dtype=torch.float32)
    if weights_path is None:
        with patch.object(labram, "urlopen", side_effect=AssertionError("Unexpected network access")):
            frozen = ExternalEncoder(channels)
    else:
        frozen = ExternalEncoder(channels, weights_path=weights_path)

    assert frozen.feat_dim == 200
    assert isinstance(frozen.proj, nn.Linear)
    assert frozen.proj.in_features == 200 and frozen.proj.out_features == 128
    assert not any(parameter.requires_grad for parameter in frozen.backbone.parameters())
    assert all(parameter.requires_grad for parameter in frozen.proj.parameters())
    features = frozen.encode(x)
    predictions = frozen(x)
    assert features.shape == (2, 200) and predictions.shape == (2, 128)
    assert torch.isfinite(features).all() and torch.isfinite(predictions).all()
    assert torch.equal(predictions, frozen.proj(features))
    assert torch.equal(features, frozen.encode(x))

    parent = nn.Sequential(frozen).eval()
    assert torch.equal(features, frozen.encode(x))
    parent.train()
    assert frozen.training and frozen.proj.training
    assert not any(module.training for module in frozen.backbone.modules())
    assert torch.equal(features, frozen.encode(x))
    parent(x).square().mean().backward()
    assert all(parameter.grad is None for parameter in frozen.backbone.parameters())
    _assert_gradients(frozen.proj)

    permutation = torch.randperm(len(channels))
    permuted_names = [f" {channels[index]} " for index in permutation.tolist()]
    permuted = ExternalEncoder(permuted_names)
    permuted.load_state_dict(frozen.state_dict(), strict=True)
    assert tuple(frozen._position_ids.tolist()) == OFFICIAL_POSITION_IDS
    assert sorted(frozen._channel_order.tolist()) == list(range(32))
    original_patches = frozen._adapt_input(x)
    assert original_patches.shape == (2, 32, 2, 200)
    assert frozen.backbone.patch_embed(original_patches).shape == (2, 64, 200)
    block_input_shapes: list[torch.Size] = []
    hook = frozen.backbone.blocks[0].register_forward_pre_hook(
        lambda _module, inputs: block_input_shapes.append(inputs[0].shape)
    )
    try:
        frozen.encode(x)
    finally:
        hook.remove()
    assert block_input_shapes == [torch.Size((2, 65, 200))]
    permuted_x = x.index_select(1, permutation)
    assert torch.equal(original_patches, permuted._adapt_input(permuted_x))
    assert torch.equal(features, permuted.encode(permuted_x))
    assert torch.equal(predictions, permuted(permuted_x))

    fine_tuned = ExternalEncoder(channels, weights_path=weights_path, frozen=False).train()
    assert fine_tuned.backbone.training
    assert all(parameter.requires_grad for parameter in fine_tuned.backbone.parameters())
    fine_output = fine_tuned(x[:1])
    assert torch.isfinite(fine_output).all()
    fine_output.square().mean().backward()
    _assert_gradients(fine_tuned.backbone)
    _assert_gradients(fine_tuned.proj)
    assert torch.count_nonzero(fine_tuned.backbone.patch_embed.conv1.weight.grad).item() > 0
    return frozen, x


def _check_signal_and_input_validation(model: ExternalEncoder) -> None:
    """Check validation, channel preservation, FIR alignment, and future isolation."""
    channels = list(WAY_EEG_GAL_CHANNELS)
    _assert_raises(ValueError, "Duplicate", ExternalEncoder, channels[:-1] + [channels[0].lower()])
    _assert_raises(ValueError, "unknown=['F9']", ExternalEncoder, channels[:-1] + ["F9"])
    _assert_raises(ValueError, "missing=['PO10']", ExternalEncoder, channels[:-1])
    _assert_raises(ValueError, "out_dim", ExternalEncoder, channels, 0)
    _assert_raises(TypeError, "float32", model.encode, torch.zeros(1, 32, 200, dtype=torch.float64))
    for invalid_shape in ((32, 200), (1, 31, 200), (1, 32, 199), (0, 32, 200)):
        _assert_raises(ValueError, "shape", model.encode, torch.zeros(invalid_shape))

    series = torch.randn(1, 32, 240)
    window = series[:, :, :200]
    variant = series.clone()
    variant[:, :, 200:] = torch.randn_like(variant[:, :, 200:]) * 1000
    patches = model._adapt_input(window)
    assert patches.flatten(2).shape == (1, 32, 400)
    assert torch.equal(patches[:, :, -1, -1], window[:, model._channel_order, -1] * model.input_gain)
    assert torch.equal(patches, model._adapt_input(variant[:, :, :200]))
    assert torch.equal(model.encode(window), model.encode(variant[:, :, :200]))
    constant = torch.arange(1, 33, dtype=torch.float32).reshape(1, 32, 1).expand(-1, -1, 200)
    actual = model._adapt_input(constant).flatten(2)
    expected = constant[:, model._channel_order, :1].expand_as(actual) * model.input_gain
    torch.testing.assert_close(actual, expected, rtol=0.002, atol=0)
    impulse = torch.zeros(1, 32, 200)
    impulse[:, :, 49] = 1  # source sample is 1.50 s before the endpoint
    resampled = model._adapt_input(impulse).flatten(2)
    assert torch.equal(resampled.argmax(-1), torch.full((1, 32), 99))

    small = ExternalEncoder(channels, out_dim=17)
    assert small(window).shape == (1, 17)


def _check_integrity_workflow() -> None:
    """Check provenance pinning and rejection using mocked bytes, without a network."""
    payload = b"synthetic checkpoint bytes for a checksum test"
    blob_id = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload, usedforsecurity=False).hexdigest()
    with tempfile.TemporaryDirectory() as target:
        with patch.multiple(labram, CHECKPOINT_BYTES=len(payload), CHECKPOINT_GIT_BLOB=blob_id,
                            CHECKPOINT_SHA256=None):
            with patch.object(labram, "urlopen", return_value=io.BytesIO(payload)) as remote:
                path = Path(download_weights(target))
                assert path.read_bytes() == payload
                assert download_weights(target) == str(path)
                assert remote.call_count == 1
            _assert_raises(ValueError, "SHA-256 mismatch", labram._verified_sha256, path, "0" * 64)
            path.write_bytes(b"x" * len(payload))
            _assert_raises(ValueError, "SHA-256 mismatch", download_weights, target)
            assert all(file.suffix != ".part" for file in Path(target).iterdir())
            with patch.object(labram, "urlopen", return_value=io.BytesIO(b"x" * len(payload))):
                fresh_target = str(Path(target) / "fresh")
                _assert_raises(ValueError, "Git blob checksum mismatch", download_weights, fresh_target)
                assert not list(Path(fresh_target).iterdir())


def _check_checkpoint_schema(model: ExternalEncoder) -> None:
    """Check strict loading with an upstream-shaped synthetic model dictionary."""
    original = model.backbone.state_dict()
    student = {f"student.{key}": value for key, value in original.items() if not key.startswith("fc_norm.")}
    student.update({
        "student.mask_token": torch.zeros(1, 1, 200),
        "student.norm.weight": torch.zeros(200),
        "student.norm.bias": torch.ones(200),
        "lm_head.bias": torch.zeros(1),
    })
    clone = ExternalEncoder(list(WAY_EEG_GAL_CHANNELS))
    labram._load_backbone_state(clone.backbone, {"model": student})
    for key, value in original.items():
        assert torch.equal(clone.backbone.state_dict()[key], value), key
    bad = dict(student, **{"student.cls_token": torch.zeros(200), "student.unknown": torch.zeros(1)})
    del bad["student.time_embed"]
    _assert_raises(ValueError, "missing=['time_embed'], unexpected=['unknown']", labram._load_backbone_state,
                   clone.backbone, {"model": bad})

    # Exercise the real safe deserializer on a local fixture, independent of the
    # separate validation against the released checkpoint.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "synthetic.pth"
        torch.save({"model": student, "args": argparse.Namespace(epochs=1)}, path)
        payload = path.read_bytes()
        blob_id = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload, usedforsecurity=False).hexdigest()
        with patch.multiple(labram, CHECKPOINT_BYTES=len(payload), CHECKPOINT_GIT_BLOB=blob_id,
                            CHECKPOINT_SHA256=hashlib.sha256(payload).hexdigest()):
            loaded = ExternalEncoder(list(WAY_EEG_GAL_CHANNELS), weights_path=str(path))
        for key, value in original.items():
            assert torch.equal(loaded.backbone.state_dict()[key], value), key


def _check_upstream_reference(model: ExternalEncoder, x: torch.Tensor, source: Path) -> None:
    """Compare features and state schema with the verified pinned upstream code."""
    source_bytes = source.read_bytes()
    header = f"blob {len(source_bytes)}\0".encode()
    blob_id = hashlib.sha1(header + source_bytes, usedforsecurity=False).hexdigest()
    if blob_id != OFFICIAL_MODEL_BLOB:
        raise ValueError("Reference source must match the pinned upstream modeling_finetune.py Git blob")
    spec = importlib.util.spec_from_file_location("pinned_labram_reference", source)
    if spec is None or spec.loader is None:
        raise ValueError("Cannot import the upstream modeling_finetune.py reference")
    upstream = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {spec.name: upstream}):
        spec.loader.exec_module(upstream)
    reference = upstream.labram_base_patch200_200(
        num_classes=0, init_values=labram.CONFIG["layer_scale"], qkv_bias=False,
        use_abs_pos_emb=True, use_rel_pos_bias=False, use_mean_pooling=True,
        drop_path_rate=labram.CONFIG["drop_path_rate"],
    ).eval()
    reference.load_state_dict(model.backbone.state_dict(), strict=True)
    adapted = model._adapt_input(x)
    with torch.no_grad():
        expected = reference.forward_features(adapted, input_chans=model._position_ids.tolist())
    torch.testing.assert_close(model.encode(x), expected, atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    checkpoint_args = parser.add_mutually_exclusive_group()
    checkpoint_args.add_argument("--weights", help="Path to the exact official checkpoint")
    checkpoint_args.add_argument("--download-dir", help="Download to a directory outside the research repo")
    parser.add_argument("--reference-source", type=Path, help="Pinned upstream modeling_finetune.py")
    args = parser.parse_args()

    torch.set_num_threads(2)
    torch.manual_seed(2026)
    weights = download_weights(args.download_dir) if args.download_dir else args.weights
    started = perf_counter()
    adapter, input_window = _check_contract(weights)
    mode = "pretrained" if weights else "random-init"
    print(f"PASS {mode} CPU: shapes, projection equivalence, both gradient modes, frozen determinism, mapping")
    _check_signal_and_input_validation(adapter)
    print("PASS engineering: input validation, nondefault dimension, endpoint, window isolation")
    _check_integrity_workflow()
    _check_checkpoint_schema(ExternalEncoder(list(WAY_EEG_GAL_CHANNELS)))
    print("PASS engineering: mocked downloader integrity and strict synthetic checkpoint mapping")
    if args.reference_source:
        _check_upstream_reference(adapter, input_window, args.reference_source)
        print(f"PASS upstream feature parity with {mode} parameters")
    print(f"CPU tests completed in {perf_counter() - started:.2f} s (torch {torch.__version__})")
