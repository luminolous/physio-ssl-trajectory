# Extra libraries: none (numpy, scipy, torch only).
"""Worked example of the prior-work code contract (contributor-jobs.md): ridge regression on a short EEG window.

Not a paper reproduction. It shows the shape of a contract module and is used by the integration tests and
``scripts/run_prior.py --paper example``.

Protocol: common average reference over all channels, causal 4th-order Butterworth low-pass at 40 Hz, decimation to
100 Hz; window of 0.5 s (50 samples) ending at the target sample, every 0.1 s inside the window (5 lags x channels);
target = wrist position at the window end, scored on [onset, hand_stop]; per-channel z-score fitted on training
samples; closed-form ridge with alpha chosen on the validation samples; Pearson r per trial, then mean over trials.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy import signal

PROTOCOL: dict = {
    "fs_out_hz": 100.0,
    "lowpass_hz": 40.0,
    "lowpass_order": 4,
    "window_samples": 50,
    "lag_step_samples": 10,
    "alphas": [1.0, 100.0, 10000.0],
    "score": "per_trial",
}


def preprocess(eeg: np.ndarray, fs_hz: float, ch_names: list[str]) -> tuple[np.ndarray, float, list[str]]:
    """CAR, causal low-pass, decimation. eeg float32 (C, n) at fs_hz -> (float32 (C, n_out), 100.0, names)."""
    x = np.asarray(eeg, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    sos = signal.butter(PROTOCOL["lowpass_order"], PROTOCOL["lowpass_hz"], fs=fs_hz, output="sos")
    x = signal.sosfilt(sos, x, axis=-1)
    step = int(round(fs_hz / PROTOCOL["fs_out_hz"]))
    return x[:, ::step].astype(np.float32), PROTOCOL["fs_out_hz"], list(ch_names)


def make_samples(eeg_pp: np.ndarray, fs_hz: float, kin: np.ndarray,
                 trials: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """X float32 (n, C, n_lags): EEG at t, t - 10, ..., t - 40 samples; y float32 (n, 3) wrist position at t;
    trial_id int64 (n,). Targets t from onset to hand_stop (500 Hz indices divided by the decimation step)."""
    step = int(round(500.0 / fs_hz))
    lags = np.arange(0, PROTOCOL["window_samples"], PROTOCOL["lag_step_samples"])
    k = np.asarray(kin, dtype=np.float32)[::step]
    xs, ys, ids = [], [], []
    for i, tr in enumerate(trials):
        t = np.arange(tr["onset"] // step, tr["hand_stop"] // step + 1)
        t = t[(t - lags.max() >= 0) & (t < min(k.shape[0], eeg_pp.shape[1]))]
        xs.append(eeg_pp[:, t[:, None] - lags[None, :]].transpose(1, 0, 2))
        ys.append(k[t])
        ids.append(np.full(t.size, i, dtype=np.int64))
    n_ch = eeg_pp.shape[0]
    if not xs:
        return np.zeros((0, n_ch, lags.size), np.float32), np.zeros((0, 3), np.float32), np.zeros(0, np.int64)
    return (np.concatenate(xs).astype(np.float32), np.concatenate(ys).astype(np.float32), np.concatenate(ids))


class Normalizer:
    """Per-channel z-score; statistics from the training samples given to fit()."""

    def fit(self, X_train: np.ndarray) -> "Normalizer":
        self.mean_ = X_train.mean(axis=(0, 2), keepdims=True)
        self.std_ = X_train.std(axis=(0, 2), keepdims=True) + 1e-8
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean_) / self.std_).astype(np.float32)


class Model(torch.nn.Module):
    """Linear map from the flattened window (C * n_lags) to (x, y, z)."""

    def __init__(self, n_features: int):
        super().__init__()
        self.linear = torch.nn.Linear(n_features, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x.flatten(1))


def _ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    xm, ym = X.mean(axis=0), y.mean(axis=0)
    Xc = X - xm
    w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ (y - ym))
    return w, ym - xm @ w


def fit(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, config: dict,
        seed: int) -> Model:
    """Closed-form ridge; alpha from config["alphas"] chosen by validation MSE."""
    Xt = X_train.reshape(len(X_train), -1).astype(np.float64)
    Xv = X_val.reshape(len(X_val), -1).astype(np.float64)
    best = None
    for alpha in config["alphas"]:
        w, b = _ridge(Xt, y_train.astype(np.float64), alpha)
        mse = float(np.mean((Xv @ w + b - y_val) ** 2))
        if best is None or mse < best[0]:
            best = (mse, w, b)
    model = Model(Xt.shape[1])
    with torch.no_grad():
        model.linear.weight.copy_(torch.from_numpy(best[1].T.astype(np.float32)))
        model.linear.bias.copy_(torch.from_numpy(best[2].astype(np.float32)))
    return model.eval()


@torch.no_grad()
def predict(model: Model, X: np.ndarray) -> np.ndarray:
    """(n, C, n_lags) -> float32 (n, 3)."""
    return model(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))).numpy()


def score(y_true: np.ndarray, y_pred: np.ndarray, trial_id: np.ndarray) -> dict:
    """Pearson r per trial and axis, mean over trials, then over axes."""
    def r(a, b):
        a, b = a - a.mean(), b - b.mean()
        d = np.sqrt((a * a).sum() * (b * b).sum())
        return float((a * b).sum() / d) if d > 0 else float("nan")
    ids = np.unique(trial_id)
    per = np.array([[r(y_true[trial_id == i, k], y_pred[trial_id == i, k]) for k in range(3)] for i in ids])
    m = np.nanmean(per, axis=0)
    return {"r_x": float(m[0]), "r_y": float(m[1]), "r_z": float(m[2]), "r_mean": float(np.mean(m))}
