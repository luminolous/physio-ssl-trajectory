# Extra libraries: none (numpy, scipy, torch only).
"""Reproduction of ESI-GAL, sensor-domain path, inter-subject setting, rEEGNet decoder.

Paper: A. Jain and L. Kumar, "ESI-GAL: EEG source imaging-based trajectory estimation for
grasp and lift task", Computers in Biology and Medicine 186 (2025) 109608.
Version used: the journal version (the PDF supplied by the research owner), not arXiv 2406.11500.

Scope: sensor domain only, rEEGNet only. Source imaging (sLORETA) is not implemented.
The mLR baseline is NOT implemented: the paper gives no description of its features or
formulation (only that it is "multiple linear regression"), so it cannot be reproduced faithfully.

Experiments (what the owner runs on real data)
  * Lag: PROTOCOL["lags_ms"] = [50] ms. The paper's inter-subject analysis (Sec. III-B, Table V) uses
    only the 50 ms lag; the 50-200 ms grid belongs to the intra-subject Table IV. Changed from the
    contributor's 4-lag grid by the repository (SSL-31, user decision 2026-12-03).
  * Window grid: PROTOCOL["windows_ms"] = 250 ... 450 ms (paper grid).
  * 4-fold cross-validation over the 12 subjects: 9 subjects train + validation, 3 subjects test
    (make_folds, run_fold, run_cv). Paper does not say how subjects are assigned to folds
    # not stated in paper -> random permutation with a fixed seed, 4 groups of 3.

Window choice (the item the brief asks to decide): ONE rEEGNet per window (the paper's model has a
single 3-neuron output, so it predicts x, y, z jointly), and for each axis the final prediction uses
the window with the best Pearson r on the VALIDATION trials of the TRAINING subjects. This follows
the paper's "best window per axis" idea but never looks at the test subjects: the paper picked its
per-axis windows from test-fold results, which the no-leak rule forbids. Test scores for every
window are returned too (test_scores_by_window) for comparison with the paper's tables, but they
are never used for any selection.

Deviations from the paper (also marked inline)
  1. ICA: the paper removes 3-6 independent components per subject, chosen manually in EEGLAB
     (EOG/EMG components projecting mostly over frontal areas). Here: symmetric FastICA (tanh) on
     the subject's own data, and an automatic choice of 3-6 components (see ica_remove_artifacts).
     Both the algorithm and the automatic choice are # not stated in paper. ICA runs at the raw
     rate before downsampling, in the paper's order (repository change, SSL-31; the contributor ran
     it after downsampling).
  2. Window position: the paper says "EEG data up to 650 ms prior to movement onset" with windows
     250-450 ms and lags 50-200 ms (450 + 200 = 650). Implemented as: for the target position at
     time t, input = EEG in samples [t - lag - window, t - lag). Targets cover onset .. hand_stop.

EEG normalisation (Eq. 2): each of the 18 channels is z-scored with the mean and standard deviation
of that channel's own preprocessed signal (each subject, each recording passed to preprocess), as in
the paper. This is transductive for the test subject (unlabelled EEG statistics only, same class as
the repository protocol D9). The Normalizer is therefore the identity. Repository change, SSL-31: the
contributor fitted the z-score on the training subjects' samples instead.

Input to the model: (n, 18, W) float32, 100 Hz. Output: (n, 3) in [0, 1]-scaled units (min-max
per subject, per axis), so Pearson r is unaffected by that scaling.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from scipy import signal
from torch import nn
from torch.nn import functional as F

PROTOCOL: dict = {
    # --- channels: the paper (Sec. II-B) gives "eighteen EEG sensors around the motor-cortex region"
    # but no names  # not stated in paper: Jain & Kumar 2023's montage without O1, Oz, O2
    "channels": ["F3", "Fz", "F4", "FC5", "FC1", "FC2", "FC6", "C3", "Cz", "C4",
                 "CP5", "CP1", "CP2", "CP6", "P7", "P3", "Pz", "P4"],
    # --- sampling
    "raw_fs_hz": 500,            # EEG and kinematics as given in the data files
    "fs_hz": 100,                # downsampled rate (paper)
    # --- EEG filter / reference
    "band_hz": (0.1, 40.0),      # zero-phase Hamming-windowed sinc FIR band-pass (paper)
    "fir_transition_hz": 0.1,    # not stated in paper (sets FIR length: 3.3 * fs / transition)
    "reference": "CAR",          # common average over all 32 channels, before ICA and channel selection (paper order)
    # --- ICA (paper: EEGLAB ICA, 3-6 components removed per subject, chosen manually)
    "ica": {
        "method": "fastica_symmetric_tanh",  # not stated in paper (EEGLAB algorithm not given)
        "seed": 0, "max_iter": 200, "tol": 1e-4,          # not stated in paper
        "rank_tol": 1e-6,                    # eigenvalue cut-off for rank after CAR (CAR removes one rank)
        "n_remove_min": 3, "n_remove_max": 6,             # paper: "three to six across subjects"
        "eog_proxy_pos": ["Fp1", "Fp2"],     # vertical eye proxy = mean(Fp1, Fp2)
        "eog_proxy_lateral": ["F7", "F8"],   # horizontal eye proxy = F7 - F8
        "eog_thr": 0.3,                      # not stated in paper: |corr(component, eye proxy)|
        "emg_band_hz": (20.0, 40.0), "emg_ref_band_hz": (1.0, 40.0),
        "emg_thr": 0.4,                      # not stated in paper: power ratio of the EMG band
    },
    # --- kinematics
    "kin_lowpass_hz": 2.0,       # paper
    "kin_lowpass_order": 4,      # not stated in paper (zero-phase Butterworth assumed)
    "kin_minmax": "per_subject_per_axis",  # not stated in paper whether per subject; r is invariant to it
    # --- windowing / experiments
    "lags_ms": [50],                       # inter-subject: 50 ms only (paper Sec. III-B, Table V; SSL-31)
    "windows_ms": [250, 300, 350, 400, 450],  # window grid; per-axis window picked on validation (see docstring)
    "window_ms": 400,            # default only for direct make_samples calls; run_fold does not use it
    "lag_ms": 50,                # default only for direct make_samples calls; run_fold takes lag_ms explicitly
    "stride_samples": 1,         # not stated in paper (1 = a target every 10 ms; large: tens of GB for 12 subjects)
    # --- cross-validation (paper Sec. 2.5)
    "n_folds": 4,                # 4-fold: 9 subjects train+val, 3 subjects test
    "fold_seed": 0,              # not stated in paper (subject -> fold assignment)
    # --- normalization (paper: per-channel z-score); statistics from training samples only
    "normalization": "zscore_per_channel_train_only",
    # --- scoring
    "score_mode": "pooled",      # not stated in paper: "pooled" (Eq. 4 over all samples) or "per_trial"
    # --- model (paper Table 1)
    "model": {
        "f1": 32, "depth_multiplier": 3, "f2": 96,
        "k_temporal": 32,        # Conv2D (1, 32)
        "k_separable": 16,       # SeparableConv2D (1, 16)
        "pool1": 2, "pool2": 4,
        "dropout": 0.5,          # Table 1 lists dropout after both pooling layers (text mentions only the first)
        "max_norm_depthwise": 1.0,
        "bn_eps": 1e-3,          # not stated in paper (Keras default assumed)
        "bn_momentum": 0.01,     # not stated in paper (Keras 0.99 assumed -> torch 0.01)
        "n_outputs": 3,
    },
    # --- training (paper Sec. 2.5)
    "training": {
        "batch_size": 64,
        "max_epochs": 400,
        "patience": 5,           # early stopping on validation MSE
        "lr": 1e-3,              # not stated in paper (Adam default)
        "val_fraction": 0.1,     # not stated in paper for inter-subject; trial-wise hold-out from train subjects (see split_by_trial)
        "restore_best": True,    # not stated in paper
        "device": "auto",
    },
}


# --------------------------------------------------------------------------- ICA
def _sym_decorrelate(W: np.ndarray) -> np.ndarray:
    s, u = np.linalg.eigh(W @ W.T)
    return (u / np.sqrt(np.maximum(s, 1e-12))) @ u.T @ W


def _fastica(Z: np.ndarray, cfg: dict) -> np.ndarray:
    """Symmetric FastICA with tanh nonlinearity on whitened data Z (r, T). Returns orthogonal W (r, r)."""
    r, T = Z.shape
    rng = np.random.default_rng(cfg["seed"])
    W = _sym_decorrelate(rng.normal(size=(r, r)))
    for _ in range(cfg["max_iter"]):
        G = np.tanh(W @ Z)
        Wn = (G @ Z.T) / T - (1.0 - G ** 2).mean(axis=1)[:, None] * W
        Wn = _sym_decorrelate(Wn)
        lim = float(np.max(np.abs(np.abs(np.einsum("ij,ij->i", Wn, W)) - 1.0)))
        W = Wn
        if lim < cfg["tol"]:
            break
    return W


def _abs_corr_rows(S: np.ndarray, v: np.ndarray) -> np.ndarray:
    v = v - v.mean()
    S0 = S - S.mean(axis=1, keepdims=True)
    den = np.linalg.norm(S0, axis=1) * np.linalg.norm(v)
    return np.abs((S0 @ v) / np.maximum(den, 1e-12))


def ica_remove_artifacts(x: np.ndarray, fs_hz: float, ch_names: list[str]) -> tuple[np.ndarray, list[int]]:
    """Remove EOG/EMG-like independent components from one subject's EEG.

    Args:
        x: float (n_channel, n_sample), microvolts, already band-passed and common-average referenced.
        fs_hz: sampling rate of ``x`` in Hz.
        ch_names: channel names for the rows of ``x`` (must include Fp1, Fp2, F7, F8).
    Returns:
        (x_clean, removed): float64 (n_channel, n_sample), and the indices of the removed components.
    Fits ICA on this subject only (no cross-subject statistics). PCA-whitening keeps the full rank
    (CAR removes one dimension). A component is scored as max(eog / eog_thr, emg / emg_thr):
      eog = max |corr| of the component with mean(Fp1, Fp2) and with (F7 - F8);
      emg = power in 20-40 Hz divided by power in 1-40 Hz.
    The paper removes 3-6 components per subject; here the number removed is the number of components
    with score >= 1, clipped to [3, 6], taking the highest scores  # not stated in paper.
    """
    cfg = PROTOCOL["ica"]
    x = np.asarray(x, dtype=np.float64)
    _, T = x.shape
    xc = x - x.mean(axis=1, keepdims=True)

    evals, evecs = np.linalg.eigh(xc @ xc.T / T)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    r = int((evals > cfg["rank_tol"] * evals[0]).sum())
    E, d = evecs[:, :r], evals[:r]
    Z = (E / np.sqrt(d)).T @ xc                  # whitened (r, T)
    W = _fastica(Z, cfg)
    S = W @ Z                                    # component activations (r, T)
    A = (E * np.sqrt(d)) @ W.T                   # mixing matrix (n_channel, r)

    lookup = {n.strip().lower(): i for i, n in enumerate(ch_names)}
    need = cfg["eog_proxy_pos"] + cfg["eog_proxy_lateral"]
    missing = [c for c in need if c.lower() not in lookup]
    if missing:
        raise ValueError(f"channels needed for ICA artifact scoring not found: {missing}")
    vert = xc[[lookup[c.lower()] for c in cfg["eog_proxy_pos"]]].mean(axis=0)
    a, b = cfg["eog_proxy_lateral"]
    horiz = xc[lookup[a.lower()]] - xc[lookup[b.lower()]]
    eog = np.maximum(_abs_corr_rows(S, vert), _abs_corr_rows(S, horiz))

    f, p = signal.welch(S, fs=fs_hz, nperseg=min(256, T), axis=-1)
    lo, hi = cfg["emg_band_hz"]
    rlo, rhi = cfg["emg_ref_band_hz"]
    emg = p[:, (f >= lo) & (f <= hi)].sum(axis=1) / np.maximum(p[:, (f >= rlo) & (f <= rhi)].sum(axis=1), 1e-20)

    score = np.maximum(eog / cfg["eog_thr"], emg / cfg["emg_thr"])
    n_rm = int(np.clip(int((score >= 1.0).sum()), cfg["n_remove_min"], min(cfg["n_remove_max"], r)))
    bad = np.argsort(-score)[:n_rm]
    x_clean = x - A[:, bad] @ S[bad]
    return x_clean, sorted(int(i) for i in bad)


# --------------------------------------------------------------------------- preprocessing
def preprocess(eeg: np.ndarray, fs_hz: float, ch_names: list[str]) -> tuple[np.ndarray, float, list[str]]:
    """Band-pass, common average reference, ICA artifact removal, downsample, select 18 channels, z-score.

    Args:
        eeg: float32 (n_channel, n_sample), microvolts, continuous raw EEG at ``fs_hz`` (Hz).
        fs_hz: sampling rate of ``eeg`` in Hz (500 expected).
        ch_names: the 32 channel names, same order as ``eeg``.
    Returns:
        (eeg_pp, fs_out, ch_out): float32 (18, n_sample_out), z-scored per channel (Eq. 2), 100.0 Hz,
        selected names.
    Uses only this subject's own signal; no cross-subject statistics.
    """
    cfg = PROTOCOL
    x = np.asarray(eeg, dtype=np.float64)

    # zero-phase linear-phase FIR: symmetric odd-length kernel, centred ("same") convolution
    numtaps = int(round(3.3 * fs_hz / cfg["fir_transition_hz"]))
    numtaps += 1 - numtaps % 2
    h = signal.firwin(numtaps, list(cfg["band_hz"]), pass_zero=False, window="hamming", fs=fs_hz)
    x = signal.oaconvolve(x, h[None, :], mode="same", axes=-1)

    # common average reference over all channels (paper order: before ICA / channel selection)
    x = x - x.mean(axis=0, keepdims=True)

    # ICA on this subject only, at the raw rate, before downsampling (paper order; SSL-31)
    x, _ = ica_remove_artifacts(x, fs_hz, ch_names)

    fs_out = float(cfg["fs_hz"])
    if abs(fs_hz - fs_out) > 1e-9:
        ratio = fs_hz / fs_out
        down = int(round(ratio))
        if abs(ratio - down) > 1e-9:
            raise ValueError(f"fs_hz={fs_hz} is not an integer multiple of {fs_out}")
        x = signal.resample_poly(x, up=1, down=down, axis=-1)

    lookup = {n.strip().lower(): i for i, n in enumerate(ch_names)}
    missing = [c for c in cfg["channels"] if c.lower() not in lookup]
    if missing:
        raise ValueError(f"channels not found in ch_names: {missing}")
    idx = [lookup[c.lower()] for c in cfg["channels"]]
    x = x[idx]
    # Eq. 2: per-channel z-score with this signal's own mean and SD (SSL-31)
    x = (x - x.mean(axis=1, keepdims=True)) / np.maximum(x.std(axis=1, keepdims=True), 1e-8)
    return x.astype(np.float32), fs_out, list(cfg["channels"])


def _prep_kinematics(kin: np.ndarray, raw_fs_hz: float, fs_out_hz: float) -> np.ndarray:
    """Low-pass 2 Hz, min-max to [0, 1] per axis, downsample. kin: (n_raw, 3) -> (n_out, 3)."""
    cfg = PROTOCOL
    sos = signal.butter(cfg["kin_lowpass_order"], cfg["kin_lowpass_hz"], btype="low",
                        fs=raw_fs_hz, output="sos")
    k = signal.sosfiltfilt(sos, np.asarray(kin, dtype=np.float64), axis=0)
    kmin, kmax = k.min(axis=0), k.max(axis=0)
    # Per-subject scaling only rescales y_true for the test subject; Pearson r is invariant to it.
    k = (k - kmin) / np.where(kmax > kmin, kmax - kmin, 1.0)
    down = int(round(raw_fs_hz / fs_out_hz))
    return k[::down].astype(np.float32)


def make_samples(eeg_pp: np.ndarray, fs_hz: float, kin: np.ndarray, trials: list[dict],
                 window_ms: int | None = None, lag_ms: int | None = None,
                 stride_samples: int | None = None,
                 ref_window_ms: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (window, position) pairs for every target time between onset and hand_stop.

    Args:
        eeg_pp: float32 (18, n_sample) preprocessed EEG at ``fs_hz`` (100 Hz).
        fs_hz: sampling rate of ``eeg_pp`` in Hz.
        kin: float32 (n_raw, 3) wrist position (x, y, z) at the RAW rate (PROTOCOL["raw_fs_hz"], 500 Hz).
        trials: list of dicts with sample indices at the RAW rate; keys used: "onset", "hand_stop".
        window_ms / lag_ms / stride_samples: optional overrides of the PROTOCOL defaults.
        ref_window_ms: if given, a target is kept only if a window of max(window_ms, ref_window_ms)
            would fit; run_fold passes the largest window of the grid so that every window size
            is evaluated on exactly the same targets.
    Returns:
        X float32 (n, 18, W), y float32 (n, 3) scaled to [0, 1] (per-axis min-max), trial_id int (n,)
        (index of the trial in ``trials``; unique only within one subject).
    For a target at sample t (at ``fs_hz``), X = EEG samples (t - lag - W) ... (t - lag - 1);
    nothing at or after t - lag is used.
    """
    cfg = PROTOCOL
    win_ms = cfg["window_ms"] if window_ms is None else window_ms
    lg_ms = cfg["lag_ms"] if lag_ms is None else lag_ms
    stride = cfg["stride_samples"] if stride_samples is None else stride_samples
    W = int(round(win_ms * fs_hz / 1000.0))
    L = int(round(lg_ms * fs_hz / 1000.0))
    W_keep = W if ref_window_ms is None else max(W, int(round(ref_window_ms * fs_hz / 1000.0)))
    raw_fs = float(cfg["raw_fs_hz"])
    down = int(round(raw_fs / fs_hz))

    kin_pp = _prep_kinematics(kin, raw_fs, fs_hz)
    n_tot = min(eeg_pp.shape[1], kin_pp.shape[0])

    t_all, id_all = [], []
    for i, tr in enumerate(trials):
        s = int(tr["onset"]) // down
        e = min(int(tr["hand_stop"]) // down, n_tot - 1)
        t = np.arange(s, e + 1, stride, dtype=np.int64)
        t = t[(t - L - W_keep) >= 0]
        t_all.append(t)
        id_all.append(np.full(t.shape, i, dtype=np.int64))
    t_all = np.concatenate(t_all) if t_all else np.zeros(0, dtype=np.int64)
    trial_id = np.concatenate(id_all) if id_all else np.zeros(0, dtype=np.int64)

    if t_all.size == 0:
        return (np.zeros((0, eeg_pp.shape[0], W), np.float32), np.zeros((0, 3), np.float32), trial_id)
    starts = t_all - L - W
    win = np.lib.stride_tricks.sliding_window_view(eeg_pp, W, axis=1)  # (C, T-W+1, W)
    X = np.ascontiguousarray(win[:, starts, :].transpose(1, 0, 2), dtype=np.float32)
    y = kin_pp[t_all].astype(np.float32)
    return X, y, trial_id


def split_by_trial(group_id: np.ndarray, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Split sample indices into train / validation by whole groups (trials), never by single sample.

    Windows from the same trial overlap heavily, so a sample-wise split would leak into validation.
    ``group_id`` (n,) must be unique per (subject, trial), e.g. subject_index * 10_000 + trial_id.
    Returns (train_idx, val_idx).
    """
    groups = np.unique(group_id)
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n_val = max(1, int(round(len(groups) * val_fraction)))
    val_groups = groups[:n_val]
    is_val = np.isin(group_id, val_groups)
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)


def make_folds(subject_ids: list[int], n_folds: int | None = None,
               seed: int | None = None) -> list[tuple[list[int], list[int]]]:
    """k-fold split over subjects. Returns [(train_ids, test_ids), ...]; every subject is tested once.

    12 subjects and 4 folds -> 9 train(+val) subjects and 3 test subjects per fold (paper).
    The paper does not say how subjects are assigned to folds  # not stated in paper:
    a random permutation with PROTOCOL["fold_seed"], cut into n_folds near-equal groups.
    """
    k = PROTOCOL["n_folds"] if n_folds is None else n_folds
    rng = np.random.default_rng(PROTOCOL["fold_seed"] if seed is None else seed)
    ids = np.array(sorted(subject_ids))
    chunks = np.array_split(rng.permutation(ids), k)
    folds = []
    for c in chunks:
        test = sorted(int(i) for i in c)
        folds.append(([int(i) for i in ids if int(i) not in test], test))
    return folds


# --------------------------------------------------------------------------- normalization
class Normalizer:
    """Identity: the paper's z-score (Eq. 2) is applied per signal in preprocess (SSL-31).

    Kept for the contract; fit() learns nothing, so no statistics cross subjects.
    """

    def fit(self, X_train: np.ndarray) -> "Normalizer":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float32)


# --------------------------------------------------------------------------- model (rEEGNet, Table 1)
class Model(torch.nn.Module):
    """rEEGNet: EEGNet with a 3-neuron linear output (regression of x, y, z).

    Input: (batch, C, W) float32 (C = 18). Output: (batch, 3).
    Layers: Conv2D(1x32, 32 filters, linear) -> BN -> DepthwiseConv2D(Cx1, depth 3, max-norm 1)
    -> BN -> ELU -> AvgPool(1x2) -> Dropout(0.5) -> SeparableConv2D(1x16, 96 filters, zero padding)
    -> BN -> ELU -> AvgPool(1x4) -> Dropout(0.5) -> Flatten -> Dense(3, linear).
    """

    def __init__(self, n_channels: int, n_times: int, config: dict | None = None) -> None:
        super().__init__()
        m = (PROTOCOL["model"] if config is None else config["model"])
        self.max_norm = m["max_norm_depthwise"]
        f1, d, f2 = m["f1"], m["depth_multiplier"], m["f2"]
        bn = dict(eps=m["bn_eps"], momentum=m["bn_momentum"])
        self.conv_t = nn.Conv2d(1, f1, (1, m["k_temporal"]), padding="same", bias=False)  # padding not stated in paper (EEGNet 'same')
        self.bn1 = nn.BatchNorm2d(f1, **bn)
        self.depthwise = nn.Conv2d(f1, f1 * d, (n_channels, 1), groups=f1, bias=False)
        self.bn2 = nn.BatchNorm2d(f1 * d, **bn)
        self.pool1 = nn.AvgPool2d((1, m["pool1"]), stride=(1, m["pool1"]))
        self.drop1 = nn.Dropout(m["dropout"])
        self.sep_depth = nn.Conv2d(f1 * d, f1 * d, (1, m["k_separable"]), groups=f1 * d,
                                   padding="same", bias=False)
        self.sep_point = nn.Conv2d(f1 * d, f2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(f2, **bn)
        self.pool2 = nn.AvgPool2d((1, m["pool2"]), stride=(1, m["pool2"]))
        self.drop2 = nn.Dropout(m["dropout"])
        with torch.no_grad():
            n_flat = self._features(torch.zeros(2, n_channels, n_times)).shape[1]
        self.dense = nn.Linear(n_flat, m["n_outputs"])

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)                       # (B, 1, C, W)
        x = self.bn1(self.conv_t(x))
        x = F.elu(self.bn2(self.depthwise(x)))   # (B, 96, 1, W)
        x = self.drop1(self.pool1(x))
        x = F.elu(self.bn3(self.sep_point(self.sep_depth(x))))
        x = self.drop2(self.pool2(x))
        return x.flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dense(self._features(x))

    @torch.no_grad()
    def apply_max_norm(self) -> None:
        w = self.depthwise.weight
        w.copy_(torch.renorm(w, p=2, dim=0, maxnorm=self.max_norm))


# --------------------------------------------------------------------------- training / inference
def _device(config: dict) -> torch.device:
    name = config["training"]["device"]
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


@torch.no_grad()
def _batched_forward(model: nn.Module, X: torch.Tensor, dev: torch.device, bs: int) -> torch.Tensor:
    model.eval()
    out = [model(X[i:i + bs].to(dev)).cpu() for i in range(0, X.shape[0], bs)]
    return torch.cat(out) if out else torch.zeros(0, 3)


def fit(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
        config: dict, seed: int) -> Model:
    """Train rEEGNet: MSE loss, Adam, batch 64, up to 400 epochs, early stopping on validation MSE.

    Args:
        X_train: float32 (n, C, W), already normalized (Normalizer fitted on training subjects).
        y_train: float32 (n, 3) in [0, 1] units.
        X_val, y_val: same format; must come from TRAINING subjects only (use split_by_trial).
        config: a PROTOCOL-like dict (uses config["model"] and config["training"]).
        seed: random seed for init, shuffling and dropout.
    Returns:
        The trained Model on CPU (best-validation weights if restore_best).
    """
    t = config["training"]
    dev = _device(config)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    Xt = torch.from_numpy(np.ascontiguousarray(X_train, dtype=np.float32))
    yt = torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.float32))
    Xv = torch.from_numpy(np.ascontiguousarray(X_val, dtype=np.float32))
    yv = torch.from_numpy(np.ascontiguousarray(y_val, dtype=np.float32))

    model = Model(Xt.shape[1], Xt.shape[2], config).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=t["lr"])
    bs, n = t["batch_size"], Xt.shape[0]

    best, best_state, bad = float("inf"), None, 0
    history: list[float] = []  # validation MSE per epoch
    for _ in range(t["max_epochs"]):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if idx.numel() < 2:  # BatchNorm needs more than one sample
                continue
            xb, yb = Xt[idx].to(dev), yt[idx].to(dev)
            opt.zero_grad(set_to_none=True)
            F.mse_loss(model(xb), yb).backward()
            opt.step()
            model.apply_max_norm()
        val = float(F.mse_loss(_batched_forward(model, Xv, dev, bs), yv))
        history.append(val)
        if val < best:
            best, bad = val, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= t["patience"]:
                break
    if t["restore_best"] and best_state is not None:
        model.load_state_dict(best_state)
    model.training_history = {"epochs": len(history), "best_epoch": int(np.argmin(history)) + 1,
                              "best_val_mse": float(min(history)), "val_mse": history,
                              "stopped_by": "patience" if bad >= t["patience"] else "max_epochs"}  # logged by the runner
    return model.cpu().eval()


def predict(model: Model, X: np.ndarray, config: dict | None = None) -> np.ndarray:
    """Predict (x, y, z). X: float32 (n, C, W) normalized -> (n, 3) float32 in [0, 1] units."""
    cfg = PROTOCOL if config is None else config
    dev = _device(cfg)
    model = model.to(dev)
    out = _batched_forward(model, torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)),
                           dev, cfg["training"]["batch_size"])
    model.cpu()
    return out.numpy().astype(np.float32)


# --------------------------------------------------------------------------- scoring
def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt(float((a * a).sum()) * float((b * b).sum()))
    return float((a * b).sum() / den) if den > 0 else float("nan")


def score(y_true: np.ndarray, y_pred: np.ndarray, trial_id: np.ndarray) -> dict:
    """Pearson r per axis between measured and predicted trajectories.

    y_true, y_pred: (n, 3); trial_id: (n,). Call once per TEST SUBJECT and average the results
    across subjects (the paper reports the mean across subjects); do not pool several subjects.
    The paper does not say whether r is taken over all samples or per trial, so:
      PROTOCOL["score_mode"] == "pooled"    -> r over all samples of the subject (Eq. 4 literally)
      PROTOCOL["score_mode"] == "per_trial" -> r per trial, then mean over trials  # not stated in paper
    Returns r_x, r_y, r_z, r_mean for the chosen mode, plus pooled_r_* and per_trial_r_* for both.
    """
    axes = ["x", "y", "z"]
    pooled = [_pearson(y_true[:, k], y_pred[:, k]) for k in range(3)]
    per_trial = []
    ids = np.unique(trial_id)
    for k in range(3):
        rs = [_pearson(y_true[trial_id == i, k], y_pred[trial_id == i, k]) for i in ids]
        per_trial.append(float(np.nanmean(rs)) if len(rs) else float("nan"))
    chosen = pooled if PROTOCOL["score_mode"] == "pooled" else per_trial
    out = {f"r_{a}": chosen[k] for k, a in enumerate(axes)}
    out["r_mean"] = float(np.mean(chosen))
    for k, a in enumerate(axes):
        out[f"pooled_r_{a}"] = pooled[k]
        out[f"per_trial_r_{a}"] = per_trial[k]
    return out


# --------------------------------------------------------------------------- one fold / full CV
def _mean_scores(per_subject: dict) -> dict:
    keys = ("r_x", "r_y", "r_z", "r_mean")
    return {k: float(np.nanmean([v[k] for v in per_subject.values()])) for k in keys}


def run_fold(subjects: dict, train_ids: list[int], test_ids: list[int], lag_ms: int,
             config: dict | None = None, seed: int = 0, fs_hz: float = 100.0) -> dict:
    """One cross-validation fold for one lag: train one rEEGNet per window, pick the window per axis.

    Args:
        subjects: {subject_id: (eeg_pp, kin, trials)}; eeg_pp is the output of preprocess()
            (float32 (18, n) at ``fs_hz``), kin the RAW float32 (n_raw, 3), trials the raw trial list.
        train_ids: subjects used for training + validation. test_ids: held-out subjects (disjoint).
        lag_ms: EEG lag in ms (one of the 4 lag experiments).
        config: PROTOCOL-like dict (uses windows_ms, training, model); defaults to PROTOCOL.
    Returns dict with:
        best_window_ms: [wx, wy, wz], chosen by validation Pearson r on training subjects only;
        val_r: {window: [r_x, r_y, r_z]} on the validation trials;
        per_subject: {test_subject: score dict} using the per-axis windows; mean: mean over test subjects;
        test_scores_by_window: {window: mean score over test subjects}, FOR REPORTING ONLY.
    Test subjects contribute nothing except their EEG at prediction time and their kinematics as y_true.
    """
    cfg = PROTOCOL if config is None else config
    if set(train_ids) & set(test_ids):
        raise ValueError("train_ids and test_ids overlap")
    windows = list(cfg["windows_ms"])
    ref = max(windows)  # every window size is evaluated on the same targets

    val_r: dict = {}
    pred: dict = {}
    truth: dict = {}
    tids: dict = {}
    for w in windows:
        Xs, ys, gs = [], [], []
        for s in train_ids:
            eeg_pp, kin, trials = subjects[s]
            X, y, t = make_samples(eeg_pp, fs_hz, kin, trials, window_ms=w, lag_ms=lag_ms, ref_window_ms=ref)
            Xs.append(X), ys.append(y), gs.append(t + s * 10_000)
        X, y, gid = np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs)
        del Xs
        tr, va = split_by_trial(gid, cfg["training"]["val_fraction"], seed)
        norm = Normalizer().fit(X[tr])  # training portion of the training subjects only
        Xtr, Xva = norm.transform(X[tr]), norm.transform(X[va])
        model = fit(Xtr, y[tr], Xva, y[va], cfg, seed)
        pv = predict(model, Xva, cfg)
        val_r[w] = [_pearson(y[va][:, k], pv[:, k]) for k in range(3)]
        for s in test_ids:
            eeg_pp, kin, trials = subjects[s]
            Xt, yt, tt = make_samples(eeg_pp, fs_hz, kin, trials, window_ms=w, lag_ms=lag_ms, ref_window_ms=ref)
            pred[(w, s)] = predict(model, norm.transform(Xt), cfg)
            truth[(w, s)], tids[(w, s)] = yt, tt
        del X, y, Xtr, Xva

    best = []
    for k in range(3):
        vals = [(-np.inf if np.isnan(val_r[w][k]) else val_r[w][k]) for w in windows]
        best.append(windows[int(np.argmax(vals))])

    per_subject = {}
    for s in test_ids:
        base = (windows[0], s)
        for w in windows:
            if not np.array_equal(truth[(w, s)], truth[base]):
                raise ValueError("targets differ between windows; cannot combine per-axis predictions")
        y_pred = np.stack([pred[(best[k], s)][:, k] for k in range(3)], axis=1)
        per_subject[s] = score(truth[base], y_pred, tids[base])
    by_window = {w: _mean_scores({s: score(truth[(w, s)], pred[(w, s)], tids[(w, s)]) for s in test_ids})
                 for w in windows}
    return {"lag_ms": lag_ms, "best_window_ms": best, "val_r": val_r, "per_subject": per_subject,
            "mean": _mean_scores(per_subject), "test_scores_by_window": by_window}


def run_cv(subjects: dict, config: dict | None = None, seed: int = 0, fs_hz: float = 100.0) -> dict:
    """All lag experiments x all folds. Returns {lag_ms: {"folds": [run_fold result], "mean": {...}}}.

    ``mean`` averages the per-subject scores over every test subject of every fold (each subject is
    tested once per lag). Folds come from make_folds(list(subjects)).
    """
    cfg = PROTOCOL if config is None else config
    folds = make_folds(list(subjects), cfg["n_folds"], cfg["fold_seed"])
    out = {}
    for lag in cfg["lags_ms"]:
        res = [run_fold(subjects, tr, te, lag, cfg, seed, fs_hz) for tr, te in folds]
        allsub = {s: v for r in res for s, v in r["per_subject"].items()}
        out[lag] = {"folds": res, "mean": _mean_scores(allsub)}
    return out


def default_config() -> dict:
    """A deep copy of PROTOCOL, safe to modify (e.g. fewer epochs for tests)."""
    return copy.deepcopy(PROTOCOL)