# extra libraries: none (numpy, scipy, torch only)
"""Reproduction of Jain & Kumar (2023), inter-subject setting (LOSO), CNN-LSTM model + mLR baseline.

Paper : A. Jain, L. Kumar, "Subject-independent trajectory prediction using pre-movement EEG
        during grasp and lift task", Biomed. Signal Process. Control 86 (2023) 105160.
        The arXiv version 2209.01932 (v2) is used to compare numbers. Protocol details are taken from
        the journal version (Sec. 2.2, 3.1-3.6, 4.2, Tables 2 and 5).

Reproduced LOSO protocol (paper Table 5): delta band FB1 (0.5-3 Hz), 350 ms EEG window that ends
EXACTLY at the current kinematic sample (lag 0, "-350 to 0 ms"), 21 channels, 100 Hz. One sample
= one kinematic time point inside the [onset, hand_stop] segment of a trial. So "pre-movement"
holds only for the first point of the segment; for later points the EEG window moves with the movement.

Things to know before comparing numbers
---------------------------------------
1. The often-cited numbers (x 0.690, y 0.728, z 0.462, mean 0.627) equal the values of subject S12
   in Table 5 of the journal version; the "Average" column of that table duplicates the S12 column. The
   12-subject mean in the same table (CNN-LSTM, -350 to 0): x 0.760, y 0.778, z 0.481 (mean 0.673), equal to
   Table III of arXiv v2. The mLR mean at the same window is about 0.226 / 0.224 / 0.225.
2. ICA (paper: EEGLAB ICA removing eye and muscle components; the components are not described).
   The contributor skipped it. The repository added it (SSL-31, 2026-12-03): the same automatic
   step as the authors' ESI-GAL reproduction (eegtraj.prior.esi_gal_sensor.ica_remove_artifacts,
   symmetric FastICA, 3-6 EOG / EMG-like components removed per recording), run after the average
   reference and before downsampling, in the paper's order. Algorithm and component choice are
   # not stated in paper. PROTOCOL["preprocess"]["ica"] = "skipped" restores the contributor version.
3. The paper writes the FB1 filter as a "zero-phased 4th order Hamming-windowed FIR". Order 4 (5 taps) cannot
   isolate 0.5-3 Hz at 100 Hz, but that is what is written, so it is the default.
   If r on the real data is far below the paper, change PROTOCOL["preprocess"]["fb1_fir_order"] first.
4. The per-channel z-score (paper Eq. 1) uses statistics of the subject's own recording (EEG only, no
   labels, no other subjects). If a causal/online version is needed, this has to be replaced.

Data format (per subject) as in the job document:
  eeg (n_channel, n_sample) uV 500 Hz | ch_names (32) | kin (n_sample, 3) 500 Hz |
  trials: list of dicts with sample indices at 500 Hz: "led_on", "onset", "hand_stop" (other keys ignored).
"""
from __future__ import annotations

import copy
from fractions import Fraction

import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import fftconvolve, filtfilt, firwin, resample_poly
from torch import nn

from eegtraj.prior.esi_gal_sensor import ica_remove_artifacts

# --------------------------------------------------------------------------------------
# Config. Every tunable number is here.
# --------------------------------------------------------------------------------------
PROTOCOL: dict = {
    "paper": "Jain & Kumar, BSPC 86 (2023) 105160 (arXiv 2209.01932)",
    "setting": "inter-subject LOSO, 12 subjects, band FB1 (delta), window 350 ms, lag 0",
    "channels": {
        # 21 motor + occipital channels, order as in the paper (Sec. 2.2)
        "names": ["F3", "Fz", "F4", "FC5", "FC1", "FC2", "FC6", "C3", "Cz", "C4", "CP5", "CP1", "CP2",
                  "CP6", "P7", "P3", "Pz", "P4", "O1", "Oz", "O2"],
        "reref": "average of all 32 scalp channels, before channel selection",  # not stated in paper (order vs selection)
    },
    "preprocess": {
        "bandpass_hz": (0.1, 40.0),            # FIR, Sec. 2.2
        "bandpass_fir_window": "hamming",      # not stated in paper
        "bandpass_transition_hz": 0.1,         # not stated in paper (EEGLAB default width for a 0.1 Hz edge)
        "ica": "fastica_auto",                 # paper: EEGLAB ICA; "fastica_auto" | "skipped", module docstring item 2 (SSL-31)
        "out_fs_hz": 100.0,                    # Sec. 2.2
        "fb1_hz": (0.5, 3.0),                  # FB1 delta, Sec. 3.1 (used for Table 5)
        "fb1_fir_order": 4,                    # as written in paper, see module docstring, item 3
        "fb1_zero_phase": "filtfilt",          # not stated in paper (how zero phase is obtained)
        "zscore_per_channel": True,            # Eq. 1; applied after FB1 filtering  # not stated in paper (order)
    },
    "kinematics": {
        "raw_fs_hz": 500.0,                    # kin and trial indices are at this rate
        "lowpass_hz": 2.0,                     # Sec. 2.2
        "lowpass_numtaps": 1651,               # not stated in paper
        "minmax_range": (0.0, 1.0),            # Eq. 2; per axis, over the subject's whole filtered recording  # not stated in paper (scope of min/max)
    },
    "window": {
        "length_ms": 350,                      # best window, Sec. 4.2
        "lag_ms": 0,                           # Table 5 uses "-350 to 0 ms"
    },
    "samples": {
        "start_key": "onset",                  # segment starts at movement onset, Sec. 3.2
        "end_key": "hand_stop",                # mapping of "back at resting position" to hand_stop  # not stated in paper
        "end_inclusive": True,                 # not stated in paper
    },
    "score": {
        "mode": "pooled",                      # Eq. 6 over all T test samples; per-trial mean available via score_per_trial  # not stated in paper (pooled vs per trial)
        "r_mean": "mean of x, y, z",           # grand mean, matches the 0.627 = mean(0.690, 0.728, 0.462) in the paper
    },
    "model": {                                 # Sec. 3.5 and Table 2
        "conv1_filters": 256, "conv1_kernel": 7, "pool1": 5,
        "dropout": 0.25,
        "conv2_filters": 128, "conv2_kernel": 5, "pool2": 3,
        "lstm_units": 128,                     # LSTM uses ReLU activation, as stated
        "dense_units": 128,
        "n_outputs": 3,
        "output_relu": True,                   # paper: ReLU used for D1 and D2 (D2 is the output layer)
        "bn_eps": 1e-3,                        # not stated in paper (Keras BatchNormalization default)
        "bn_momentum": 0.01,                   # not stated in paper (Keras 0.99 expressed as torch momentum)
    },
    "training": {                              # Sec. 3.6
        "loss": "mse",
        "optimizer": "adam",
        "lr": 1e-3,                            # not stated in paper
        "batch_size": 256,                     # not stated in paper
        "max_epochs": 100,                     # not stated in paper
        "patience": 5,                         # early stopping on validation data, Sec. 3.6
        "restore_best": True,                  # not stated in paper
        "predict_batch_size": 1024,
        "device": "auto",                      # "auto" | "cpu" | "cuda"
        "val_trials_per_subject": 30,          # 264 train + 30 val trials per training subject
    },
}


# --------------------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------------------
def _fir_zero_phase(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """One-pass linear-phase FIR with delay compensation. x: (n,), h: (odd n_tap,). Returns (n,)."""
    pad = (len(h) - 1) // 2
    return fftconvolve(np.pad(x, pad, mode="edge"), h, mode="valid")


def preprocess(eeg: np.ndarray, fs_hz: float, ch_names: list[str]) -> tuple[np.ndarray, float, list[str]]:
    """EEG preprocessing as in paper Sec. 2.2 and 3.1.

    Order: FIR band-pass 0.1-40 Hz -> average reference (32 channels) -> ICA -> resample to 100 Hz ->
    select 21 channels -> FB1 filter 0.5-3 Hz (zero-phase) -> per-channel z-score.
    Uses only this subject's EEG; no statistics from other subjects.

    Args:
        eeg: float32 (n_channel=32, n_sample), microvolts, continuous, fs_hz.
        fs_hz: input sampling rate (Hz), 500 for WAY-EEG-GAL.
        ch_names: 32 channel names, same order as the rows of eeg.
    Returns:
        (eeg_out float32 (21, n_sample_100hz), fs_out 100.0 Hz, 21 channel names in the paper's order).
    """
    p = PROTOCOL["preprocess"]
    x = np.asarray(eeg, dtype=np.float32)
    if x.shape[0] != len(ch_names):
        raise ValueError("eeg rows and ch_names differ in length")

    lo, hi = p["bandpass_hz"]
    n_tap = int(round(3.3 * fs_hz / p["bandpass_transition_hz"])) | 1  # Hamming: width = 3.3 * fs / n_tap
    h = firwin(n_tap, [lo, hi], pass_zero=False, window=p["bandpass_fir_window"], fs=fs_hz)
    x = np.stack([_fir_zero_phase(c, h) for c in x]).astype(np.float32)

    x = x - x.mean(axis=0, keepdims=True)  # average reference over all 32 scalp channels

    if p["ica"] == "fastica_auto":  # eye / muscle components, this recording only (docstring item 2)
        x = ica_remove_artifacts(x, fs_hz, ch_names)[0].astype(np.float32)
    elif p["ica"] != "skipped":
        raise ValueError(f"unknown ica option {p['ica']!r}")

    out_fs = float(p["out_fs_hz"])
    ratio = Fraction(out_fs / fs_hz).limit_denominator(1000)
    x = resample_poly(x, ratio.numerator, ratio.denominator, axis=-1).astype(np.float32)

    lookup = {n.lower(): i for i, n in enumerate(ch_names)}
    wanted = PROTOCOL["channels"]["names"]
    missing = [n for n in wanted if n.lower() not in lookup]
    if missing:
        raise ValueError(f"channels missing from ch_names: {missing}")
    x = x[[lookup[n.lower()] for n in wanted]]

    b = firwin(int(p["fb1_fir_order"]) + 1, list(p["fb1_hz"]), pass_zero=False, window="hamming", fs=out_fs)
    x = filtfilt(b, [1.0], x, axis=-1)  # non-causal: each output sample also depends on samples after it

    if p["zscore_per_channel"]:
        x = (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-8)
    return x.astype(np.float32), out_fs, list(wanted)


# --------------------------------------------------------------------------------------
# Windows and targets
# --------------------------------------------------------------------------------------
def make_samples(eeg_pp: np.ndarray, fs_hz: float, kin: np.ndarray,
                 trials: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build EEG windows and position targets as in Sec. 3.2.

    Kinematics: FIR low-pass 2 Hz -> min-max [0, 1] per axis -> down to fs_hz. For every time point t
    in the [onset, hand_stop] segment of a trial, input = EEG samples (t - lag - L + 1) .. (t - lag),
    L = length_ms * fs_hz / 1000, and target = position (x, y, z) at t. Points whose window falls outside
    the recording are dropped.

    Min-max uses the min/max of the subject's own kinematics. It only rescales the targets; Pearson r
    is unchanged, and test-subject labels never enter the model.

    Args:
        eeg_pp: float32 (21, n_sample) output of preprocess at fs_hz.
        fs_hz: sampling rate of eeg_pp (Hz).
        kin: float32 (n_sample_500hz, 3) wrist position (x, y, z), 500 Hz.
        trials: list of dicts with sample indices at 500 Hz.
    Returns:
        X float32 (n, L, 21) = (time, channel), y float32 (n, 3) in [0, 1], trial_id int64 (n,)
        (index of the trial in the list `trials`).
    """
    kc, w, sm = PROTOCOL["kinematics"], PROTOCOL["window"], PROTOCOL["samples"]
    step_f = kc["raw_fs_hz"] / fs_hz
    step = int(round(step_f))
    if abs(step_f - step) > 1e-6:
        raise ValueError("raw_fs_hz / fs_hz must be an integer")

    h = firwin(kc["lowpass_numtaps"], kc["lowpass_hz"], window="hamming", fs=kc["raw_fs_hz"])
    k = np.asarray(kin, dtype=np.float64)
    k = np.stack([_fir_zero_phase(k[:, a], h) for a in range(3)])  # (3, n_raw)
    k_min, k_max = k.min(axis=1, keepdims=True), k.max(axis=1, keepdims=True)
    k = (k - k_min) / np.where(k_max - k_min > 0, k_max - k_min, 1.0)
    k = k[:, ::step].T  # (n_100hz, 3)

    n_ch, n_eeg = eeg_pp.shape
    L = int(round(w["length_ms"] * fs_hz / 1000.0))
    lag = int(round(w["lag_ms"] * fs_hz / 1000.0))
    wins = sliding_window_view(eeg_pp, L, axis=1)  # (n_ch, n_eeg - L + 1, L), view, no copy

    xs, ys, ids = [], [], []
    for i, tr in enumerate(trials):
        t0 = int(round(tr[sm["start_key"]] / step))
        t1 = int(round(tr[sm["end_key"]] / step))
        t = np.arange(t0, t1 + (1 if sm["end_inclusive"] else 0))
        j = t - lag - L + 1
        ok = (j >= 0) & (t < k.shape[0]) & (t - lag < n_eeg)
        t, j = t[ok], j[ok]
        if t.size == 0:
            continue
        xs.append(np.ascontiguousarray(wins[:, j, :].transpose(1, 2, 0), dtype=np.float32))
        ys.append(k[t].astype(np.float32))
        ids.append(np.full(t.size, i, dtype=np.int64))
    if not xs:
        return (np.zeros((0, L, n_ch), np.float32), np.zeros((0, 3), np.float32), np.zeros(0, np.int64))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ids)


def split_trials(trial_id: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Split the samples of ONE training subject into train and validation by trial (Sec. 3.6).

    Paper: 30 trials per training subject for validation, the rest (264) for training. Which trials
    are chosen is not stated.  # not stated in paper -> drawn at random with the seed.

    Args:
        trial_id: int (n,) trial_id of one subject from make_samples.
        seed: random seed.
    Returns:
        (mask_train, mask_val) boolean (n,).
    """
    ids = np.unique(trial_id)
    n_val = min(PROTOCOL["training"]["val_trials_per_subject"], max(len(ids) - 1, 0))
    val_ids = np.random.default_rng(seed).choice(ids, size=n_val, replace=False)
    mask_val = np.isin(trial_id, val_ids)
    return ~mask_val, mask_val


class Normalizer:
    """Window-level normalization. Fitted on training subjects only.

    The paper has no training-set normalization other than the per-channel z-score (already in preprocess)
    and the BatchNormalization layer inside Model, whose statistics are learned from training batches. So
    this class is the identity; it only checks the shape so that the job interface stays the same.
    """

    def fit(self, X_train: np.ndarray) -> "Normalizer":
        self.shape_ = tuple(X_train.shape[1:])
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if tuple(X.shape[1:]) != self.shape_:
            raise ValueError(f"expected window shape {self.shape_}, got {tuple(X.shape[1:])}")
        return np.asarray(X, dtype=np.float32)


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------
class _ReLULSTM(nn.Module):
    """Single-layer LSTM with ReLU activation (paper: "LSTM ... with the ReLU activation function").

    As in Keras: gates i, f, o use sigmoid; the cell candidate and the output use ReLU.
    Input (B, T, F) -> last hidden state (B, H).
    """

    def __init__(self, in_dim: int, hidden: int) -> None:
        super().__init__()
        self.hidden = hidden
        self.ih = nn.Linear(in_dim, 4 * hidden)
        self.hh = nn.Linear(hidden, 4 * hidden, bias=False)
        nn.init.xavier_uniform_(self.ih.weight)   # not stated in paper (Keras defaults)
        nn.init.orthogonal_(self.hh.weight)
        nn.init.zeros_(self.ih.bias)
        with torch.no_grad():
            self.ih.bias[hidden:2 * hidden] = 1.0  # unit forget bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t_len, _ = x.shape
        h = x.new_zeros(b, self.hidden)
        c = x.new_zeros(b, self.hidden)
        for t in range(t_len):
            i, f, g, o = (self.ih(x[:, t]) + self.hh(h)).chunk(4, dim=1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.relu(g)
            h = torch.sigmoid(o) * torch.relu(c)
        return h


class Model(torch.nn.Module):
    """CNN-LSTM from Sec. 3.5 / Table 2.

    BN -> Conv1D(256, k7, same, ReLU) -> MaxPool(5) -> Dropout(0.25) -> Conv1D(128, k5, same, ReLU)
    -> MaxPool(3) -> LSTM(128, ReLU) -> Dense(128, ReLU) -> Dense(3, ReLU).
    Input float32 (batch, L, 21) = (time, channel); output float32 (batch, 3), position x, y, z on the [0, 1] scale.
    For L = 35 (350 ms) the time length is 35 -> 7 -> 2 before the LSTM.
    """

    def __init__(self, window_len: int, n_channels: int, config: dict | None = None) -> None:
        super().__init__()
        m = (config or PROTOCOL).get("model", PROTOCOL["model"])
        if window_len // m["pool1"] // m["pool2"] < 1:
            raise ValueError("window too short for the two pooling layers")
        self.output_relu = m["output_relu"]
        self.bn = nn.BatchNorm1d(n_channels, eps=m["bn_eps"], momentum=m["bn_momentum"])
        self.c1 = nn.Conv1d(n_channels, m["conv1_filters"], m["conv1_kernel"], padding=m["conv1_kernel"] // 2)
        self.p1 = nn.MaxPool1d(m["pool1"])
        self.drop = nn.Dropout(m["dropout"])
        self.c2 = nn.Conv1d(m["conv1_filters"], m["conv2_filters"], m["conv2_kernel"], padding=m["conv2_kernel"] // 2)
        self.p2 = nn.MaxPool1d(m["pool2"])
        self.lstm = _ReLULSTM(m["conv2_filters"], m["lstm_units"])
        self.d1 = nn.Linear(m["lstm_units"], m["dense_units"])
        self.d2 = nn.Linear(m["dense_units"], m["n_outputs"])
        for layer in (self.c1, self.c2, self.d1, self.d2):  # not stated in paper (Keras defaults)
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.bn(x.transpose(1, 2))                 # (B, N, L)
        x = self.drop(self.p1(torch.relu(self.c1(x))))
        x = self.p2(torch.relu(self.c2(x)))            # (B, 128, T)
        x = self.lstm(x.transpose(1, 2))               # (B, 128)
        x = self.d2(torch.relu(self.d1(x)))
        return torch.relu(x) if self.output_relu else x


class MLR:
    """mLR baseline (Sec. 3.3, Eq. 3-5): ordinary least-squares linear regression from all lags and
    channels (L * N = 735 features for a 350 ms window) to position x, y, z, with intercept. No regularization.

    On the same window as the CNN-LSTM; input X (n, L, N) is flattened to (n, L * N).
    """

    def fit(self, X: np.ndarray, y: np.ndarray, chunk: int = 20000) -> "MLR":
        n = X.shape[0]
        f = int(np.prod(X.shape[1:])) + 1
        xtx, xty = np.zeros((f, f)), np.zeros((f, y.shape[1]))
        for a in range(0, n, chunk):
            xc = X[a:a + chunk].reshape(-1, f - 1).astype(np.float64)
            xc = np.hstack([xc, np.ones((xc.shape[0], 1))])
            xtx += xc.T @ xc
            xty += xc.T @ y[a:a + chunk].astype(np.float64)
        self.coef_ = np.linalg.lstsq(xtx, xty, rcond=None)[0]  # minimum-norm if rank deficient
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        xc = X.reshape(X.shape[0], -1).astype(np.float64)
        return (xc @ self.coef_[:-1] + self.coef_[-1]).astype(np.float32)


def fit_mlr(X_train: np.ndarray, y_train: np.ndarray) -> MLR:
    """Fit the mLR baseline. X_train (n, L, N), y_train (n, 3). Uses no validation."""
    return MLR().fit(X_train, y_train)


# --------------------------------------------------------------------------------------
# Training, prediction, scoring
# --------------------------------------------------------------------------------------
def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


@torch.no_grad()
def _batched_forward(model: nn.Module, X: np.ndarray, batch: int, device: torch.device) -> np.ndarray:
    model.eval()
    out = [model(torch.from_numpy(X[a:a + batch]).to(device)).cpu().numpy() for a in range(0, len(X), batch)]
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 3), np.float32)


def fit(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
        config: dict, seed: int) -> Model:
    """Train the CNN-LSTM as in Sec. 3.6: Adam, MSE loss, early stopping with patience 5 epochs on validation.

    Args:
        X_train: float32 (n, L, 21); y_train: float32 (n, 3), [0, 1] scale. Training subjects only.
        X_val, y_val: validation from the same training subjects (see split_trials), not the test subject.
        config: full PROTOCOL or only the training sub-dict; the "model" sub-dict is used when present.
        seed: torch seed and shuffle order.
    Returns:
        Model in eval mode (best validation weights if restore_best).
    """
    cfg = config.get("training", config)
    mcfg = {"model": config.get("model", PROTOCOL["model"])}
    if len(X_val) == 0:
        raise ValueError("early stopping needs a non-empty validation set")
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    device = _device(cfg["device"])

    model = Model(X_train.shape[1], X_train.shape[2], mcfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    loss_fn = nn.MSELoss()
    xt, yt = torch.from_numpy(X_train), torch.from_numpy(y_train)
    n, bs = len(xt), cfg["batch_size"]

    best, best_state, bad = float("inf"), None, 0
    history: list[float] = []  # validation MSE per epoch
    for _ in range(cfg["max_epochs"]):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for a in range(0, n, bs):
            idx = perm[a:a + bs]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xt[idx].to(device)), yt[idx].to(device))
            loss.backward()
            opt.step()
        pred_val = _batched_forward(model, X_val, cfg["predict_batch_size"], device)
        val_loss = float(np.mean((pred_val - y_val) ** 2))
        history.append(val_loss)
        if val_loss < best:
            best, bad = val_loss, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    if cfg["restore_best"] and best_state is not None:
        model.load_state_dict(best_state)
    model.training_history = {"epochs": len(history), "best_epoch": int(np.argmin(history)) + 1,
                              "best_val_mse": float(min(history)), "val_mse": history,
                              "stopped_by": "patience" if bad >= cfg["patience"] else "max_epochs"}  # logged by the runner
    return model.eval()


def predict(model, X: np.ndarray) -> np.ndarray:  # (n, 3)
    """Predict position (x, y, z) on the [0, 1] scale. model: output of fit (CNN-LSTM) or fit_mlr. X (n, L, 21). Returns float32 (n, 3)."""
    if isinstance(model, MLR):
        return model.predict(X)
    device = next(model.parameters()).device
    return _batched_forward(model, X, PROTOCOL["training"]["predict_batch_size"], device)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")


def score(y_true: np.ndarray, y_pred: np.ndarray, trial_id: np.ndarray) -> dict:
    """Pearson r of paper Eq. 6, per axis, computed over ALL test samples of one subject at once (pooled).

    The mean over the 12 subjects is taken outside this function. r_mean = mean of r_x, r_y, r_z.
    An axis with a constant prediction (for example a dead ReLU output unit) gives r = NaN, not 0,
    and r_mean becomes NaN too; this is deliberate so that a training failure is not hidden.
    trial_id is not used in pooled mode; see score_per_trial for the per-trial variant.

    Args:
        y_true, y_pred: (n, 3) on the same scale (Pearson is scale invariant).
        trial_id: int (n,).
    Returns:
        {"r_x", "r_y", "r_z", "r_mean"} float.
    """
    r = [_pearson(y_true[:, a], y_pred[:, a]) for a in range(3)]
    return {"r_x": r[0], "r_y": r[1], "r_z": r[2], "r_mean": float(np.mean(r))}


def score_per_trial(y_true: np.ndarray, y_pred: np.ndarray, trial_id: np.ndarray) -> dict:
    """Extra variant: r per trial, then averaged (nanmean). Not what the paper writes."""
    ids = np.unique(trial_id)
    rs = np.array([[_pearson(y_true[trial_id == t, a], y_pred[trial_id == t, a]) for a in range(3)] for t in ids])
    r = np.nanmean(rs, axis=0)
    return {"r_x": float(r[0]), "r_y": float(r[1]), "r_z": float(r[2]), "r_mean": float(np.mean(r))}
