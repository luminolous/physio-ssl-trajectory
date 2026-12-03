# extra libraries: none (numpy, scipy, torch only)
"""Demo Job 1: data acak 3 subjek palsu -> preprocess -> make_samples -> satu fold LOSO -> cek ukuran.

Jalankan: python demo.py   (CPU, beberapa menit paling lama)
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch

import jain_kumar_2023 as jk

WAY_EEG_GAL_CH = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6", "T7", "C3", "Cz",
                  "C4", "T8", "TP9", "CP5", "CP1", "CP2", "CP6", "TP10", "P7", "P3", "Pz", "P4", "P8",
                  "PO9", "O1", "Oz", "O2", "PO10"]
RAW_FS = 500
N_TRIALS = 40
TRIAL_LEN = 1750  # samples at 500 Hz (3.5 s)


def fake_subject(rng: np.random.Generator) -> dict:
    n = 2000 + N_TRIALS * TRIAL_LEN + 2000
    eeg = (rng.standard_normal((32, n)) * 10.0).astype(np.float32)  # uV
    kin = np.cumsum(rng.standard_normal((n, 3)) * 0.05, axis=0).astype(np.float32)
    trials = []
    for i in range(N_TRIALS):
        base = 2000 + i * TRIAL_LEN
        trials.append({"led_on": base, "onset": base + 300, "hand_stop": base + 1300,
                       "lift_start": base + 600, "lift_end": base + 900})
    return {"eeg": eeg, "ch_names": list(WAY_EEG_GAL_CH), "kin": kin, "trials": trials}


def main() -> None:
    t_start = time.time()
    rng = np.random.default_rng(0)
    subjects = [fake_subject(rng) for _ in range(3)]

    # preprocess -> make_samples
    data = []
    for s in subjects:
        eeg_pp, fs, chs = jk.preprocess(s["eeg"], float(RAW_FS), s["ch_names"])
        assert eeg_pp.shape == (21, s["eeg"].shape[1] // 5), eeg_pp.shape
        assert eeg_pp.dtype == np.float32 and fs == 100.0 and chs == jk.PROTOCOL["channels"]["names"]
        assert np.allclose(eeg_pp.mean(axis=1), 0, atol=1e-4) and np.allclose(eeg_pp.std(axis=1), 1, atol=1e-3)
        X, y, tid = jk.make_samples(eeg_pp, fs, s["kin"], s["trials"])
        L = 35
        assert X.ndim == 3 and X.shape[1:] == (L, 21) and X.dtype == np.float32, X.shape
        assert y.shape == (len(X), 3) and y.dtype == np.float32 and tid.shape == (len(X),)
        assert y.min() >= -1e-6 and y.max() <= 1 + 1e-6
        assert set(np.unique(tid)) == set(range(N_TRIALS))
        # window alignment: first sample of trial 0 ends exactly at the onset sample (lag 0)
        t0 = int(round(s["trials"][0]["onset"] / 5))
        assert np.array_equal(X[0], eeg_pp[:, t0 - L + 1:t0 + 1].T)
        data.append((X, y, tid))
    print("samples per fake subject:", [len(d[0]) for d in data], "X shape:", data[0][0].shape)

    # one LOSO fold: test = subject 2, train/val = subjects 0 and 1
    tr_x, tr_y, va_x, va_y = [], [], [], []
    for k in (0, 1):
        X, y, tid = data[k]
        m_tr, m_va = jk.split_trials(tid, seed=k)
        assert len(np.unique(tid[m_va])) == 30 - 0 or len(np.unique(tid[m_va])) == min(30, N_TRIALS - 1)
        assert not np.any(m_tr & m_va)
        tr_x.append(X[m_tr]); tr_y.append(y[m_tr]); va_x.append(X[m_va]); va_y.append(y[m_va])
    X_tr, y_tr = np.concatenate(tr_x), np.concatenate(tr_y)
    X_va, y_va = np.concatenate(va_x), np.concatenate(va_y)
    X_te, y_te, tid_te = data[2]

    norm = jk.Normalizer().fit(X_tr)
    X_tr, X_va, X_te_n = norm.transform(X_tr), norm.transform(X_va), norm.transform(X_te)

    cfg = copy.deepcopy(jk.PROTOCOL)
    cfg["training"]["max_epochs"] = 3  # demo only; PROTOCOL itself is untouched
    cfg["training"]["device"] = "cpu"
    model = jk.fit(X_tr, y_tr, X_va, y_va, cfg, seed=0)
    pred = jk.predict(model, X_te_n)
    assert pred.shape == (len(X_te), 3) and pred.dtype == np.float32 and np.isfinite(pred).all()
    assert (pred >= 0).all()  # ReLU output layer, as in the paper
    res = jk.score(y_te, pred, tid_te)
    assert set(res) == {"r_x", "r_y", "r_z", "r_mean"}
    # r is NaN only for an axis whose prediction is constant (e.g. a dead ReLU output unit, which the
    # paper's ReLU output layer can produce after a few epochs on random data)
    for a, key in enumerate(("r_x", "r_y", "r_z")):
        if pred[:, a].std() > 0:
            assert -1.0 <= res[key] <= 1.0, res
        else:
            assert np.isnan(res[key]), res
    print("CNN-LSTM fold (random data, 3 epochs):", {k: round(v, 3) for k, v in res.items()})

    # baseline mLR on the same fold
    lin = jk.fit_mlr(np.concatenate([X_tr, X_va]), np.concatenate([y_tr, y_va]))
    pred_lin = jk.predict(lin, X_te_n)
    assert pred_lin.shape == (len(X_te), 3) and np.isfinite(pred_lin).all()
    res_lin = jk.score(y_te, pred_lin, tid_te)
    assert set(res_lin) == {"r_x", "r_y", "r_z", "r_mean"}
    res_pt = jk.score_per_trial(y_te, pred_lin, tid_te)
    assert set(res_pt) == set(res_lin)
    print("mLR fold (random data):", {k: round(v, 3) for k, v in res_lin.items()})

    # same seed -> same weights
    m2 = jk.fit(X_tr[:2000], y_tr[:2000], X_va[:500], y_va[:500], {**cfg, "training": {**cfg["training"], "max_epochs": 1}}, seed=1)
    m3 = jk.fit(X_tr[:2000], y_tr[:2000], X_va[:500], y_va[:500], {**cfg, "training": {**cfg["training"], "max_epochs": 1}}, seed=1)
    assert np.allclose(jk.predict(m2, X_te_n[:64]), jk.predict(m3, X_te_n[:64]), atol=1e-5)

    print(f"OK, {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
