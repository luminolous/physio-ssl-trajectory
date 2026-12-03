"""Smoke test for esi_gal_sensor.py on random data (3 fake subjects, one leave-one-subject-out fold).

Run: python demo.py   (CPU, a few minutes at most)

Checks: output sizes, no leakage (window / normalizer / validation split), ICA really removes an
injected blink, the 4-fold subject split for 12 subjects, and the 4 lag experiments through run_fold.
The real protocol (12 subjects, 4-fold) is run by the research owner with esi_gal_sensor.run_cv.
"""
import numpy as np

import esi_gal_sensor as eg

CH_32 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6", "T7", "C3", "Cz",
         "C4", "T8", "TP9", "CP5", "CP1", "CP2", "CP6", "TP10", "P7", "P3", "Pz", "P4", "P8",
         "PO9", "O1", "Oz", "O2", "PO10"]
RAW_FS = 500
N_TRIALS = 20
TRIAL_LEN_S = 3.0


def blink_template(n: int, fs: float, seed: int) -> np.ndarray:
    """Sparse, smooth, positive 'blink' train (n,), peak ~1."""
    rng = np.random.default_rng(seed)
    b = np.zeros(n)
    t = int(rng.integers(int(fs), int(2 * fs)))
    while t < n:
        b[t] = 1.0
        t += int(rng.integers(int(2 * fs), int(4 * fs)))
    k = np.exp(-0.5 * (np.arange(-int(0.3 * fs), int(0.3 * fs) + 1) / (0.08 * fs)) ** 2)
    return np.convolve(b, k, mode="same")


def add_blinks(x: np.ndarray, fs: float, seed: int) -> np.ndarray:
    b = blink_template(x.shape[1], fs, seed)
    gain = {"Fp1": 8.0, "Fp2": 8.0, "F7": 3.0, "F8": 3.0, "F3": 2.0, "F4": 2.0, "Fz": 2.0}
    for name, g in gain.items():
        x[CH_32.index(name)] += g * b
    return b


def fake_subject(seed: int):
    rng = np.random.default_rng(seed)
    n = int(RAW_FS * (N_TRIALS * TRIAL_LEN_S + 4))
    eeg = rng.normal(0.0, 1.0, size=(32, n))
    add_blinks(eeg, RAW_FS, seed)
    eeg = (eeg * 20.0).astype(np.float32)
    kin = np.cumsum(rng.normal(0.0, 0.5, size=(n, 3)), axis=0).astype(np.float32)
    trials = []
    for k in range(N_TRIALS):
        led_on = int(RAW_FS * (2.0 + k * TRIAL_LEN_S))
        onset = led_on + int(0.3 * RAW_FS)
        hand_stop = onset + int(1.5 * RAW_FS)
        trials.append(dict(led_on=led_on, onset=onset, hand_stop=hand_stop,
                           lift_start=onset + 50, lift_end=hand_stop - 50))
    return eeg, kin, trials


def main() -> None:
    cfg = eg.default_config()
    cfg["training"]["max_epochs"] = 2   # demo only
    cfg["training"]["device"] = "cpu"
    cfg["windows_ms"] = [250, 400]      # demo only (real grid: 250-450 ms)
    W = int(round(cfg["window_ms"] * cfg["fs_hz"] / 1000))

    # --- ICA: an injected blink must be removed, and 3-6 components are removed
    fs = 100.0
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 1.0, size=(32, 8000))
    b = add_blinks(x, fs, seed=1)
    x = x - x.mean(axis=0, keepdims=True)  # CAR, as in preprocess
    x_clean, removed = eg.ica_remove_artifacts(x, fs, CH_32)
    assert x_clean.shape == x.shape and 3 <= len(removed) <= 6, removed
    c_before = abs(np.corrcoef(x[0], b)[0, 1])
    c_after = abs(np.corrcoef(x_clean[0], b)[0, 1])
    assert c_after < 0.3 * c_before, (c_before, c_after)
    print(f"ICA removed {removed}; blink correlation on Fp1 {c_before:.2f} -> {c_after:.2f}")

    # --- preprocess -> make_samples for 3 fake subjects
    subjects = {}
    for s in range(3):
        eeg, kin, trials = fake_subject(s)
        eeg_pp, fs_out, chs = eg.preprocess(eeg, RAW_FS, CH_32)
        assert eeg_pp.dtype == np.float32 and eeg_pp.shape[0] == 18 and fs_out == 100.0, eeg_pp.shape
        assert chs == cfg["channels"]
        assert abs(eeg_pp.shape[1] - eeg.shape[1] / 5) <= 1
        X, y, tid = eg.make_samples(eeg_pp, fs_out, kin, trials)
        assert X.shape[1:] == (18, W) and X.dtype == np.float32, X.shape
        assert y.shape == (X.shape[0], 3) and y.dtype == np.float32
        assert tid.shape == (X.shape[0],) and X.shape[0] > 0
        assert y.min() >= -1e-6 and y.max() <= 1 + 1e-6  # min-max scaled
        subjects[s] = (eeg_pp, kin, trials)
        print(f"subject {s}: X {X.shape}, y {y.shape}, trials {np.unique(tid).size}")

    # --- leakage check: the input window must not depend on EEG at or after (t - lag)
    eeg_pp, kin, trials = subjects[0]
    X, _, _ = eg.make_samples(eeg_pp, 100.0, kin, trials)
    L = int(round(cfg["lag_ms"] * cfg["fs_hz"] / 1000))
    t0 = int(trials[0]["onset"]) // 5
    corrupted = eeg_pp.copy()
    corrupted[:, t0 - L:] = 1e6
    X2, _, _ = eg.make_samples(corrupted, 100.0, kin, trials)
    assert np.array_equal(X[0], X2[0]), "first window depends on EEG at/after t - lag"

    # --- one leave-one-subject-out fold: subjects 0, 1 train(+val), subject 2 test
    parts = [eg.make_samples(subjects[s][0], 100.0, subjects[s][1], subjects[s][2]) for s in (0, 1)]
    gid = np.concatenate([p[2] + s * 10_000 for s, p in zip((0, 1), parts)])
    Xtr_all = np.concatenate([p[0] for p in parts])
    ytr_all = np.concatenate([p[1] for p in parts])
    tr_idx, va_idx = eg.split_by_trial(gid, cfg["training"]["val_fraction"], seed=0)
    assert set(gid[tr_idx]).isdisjoint(set(gid[va_idx])), "trial leaks between train and val"

    norm = eg.Normalizer().fit(Xtr_all[tr_idx])  # training subjects only
    Xtr, Xva = norm.transform(Xtr_all[tr_idx]), norm.transform(Xtr_all[va_idx])
    assert np.abs(Xtr.mean(axis=(0, 2))).max() < 1e-3
    assert np.abs(Xtr.std(axis=(0, 2)) - 1).max() < 1e-3

    model = eg.fit(Xtr, ytr_all[tr_idx], Xva, ytr_all[va_idx], cfg, seed=0)
    print("model parameters:", sum(p.numel() for p in model.parameters()))
    Xte, yte, tid_te = eg.make_samples(subjects[2][0], 100.0, subjects[2][1], subjects[2][2])
    pred = eg.predict(model, norm.transform(Xte), cfg)
    assert pred.shape == yte.shape == (Xte.shape[0], 3) and np.isfinite(pred).all()
    res = eg.score(yte, pred, tid_te)
    for k in ("r_x", "r_y", "r_z", "r_mean"):
        assert k in res and -1.0 <= res[k] <= 1.0, (k, res[k])
    norms = model.depthwise.weight.detach().flatten(1).norm(dim=1)
    assert float(norms.max()) <= cfg["model"]["max_norm_depthwise"] + 1e-4
    print("single fold:", {k: round(v, 3) for k, v in res.items() if k.startswith("r_")})

    # --- 4-fold subject split for 12 subjects: 9 train / 3 test, every subject tested once
    folds = eg.make_folds(list(range(12)), n_folds=4, seed=0)
    assert len(folds) == 4
    tested = sorted(s for _, te in folds for s in te)
    assert tested == list(range(12))
    for tr, te in folds:
        assert len(tr) == 9 and len(te) == 3 and set(tr).isdisjoint(te)

    # --- the 4 lag experiments through run_fold (train 0,1 / test 2)
    assert cfg["lags_ms"] == [50, 100, 150, 200]
    for lag in cfg["lags_ms"]:
        r = eg.run_fold(subjects, [0, 1], [2], lag, cfg, seed=0)
        assert all(w in cfg["windows_ms"] for w in r["best_window_ms"]), r["best_window_ms"]
        assert set(r["val_r"]) == set(cfg["windows_ms"]) and set(r["per_subject"]) == {2}
        for k in ("r_x", "r_y", "r_z", "r_mean"):
            assert -1.0 <= r["mean"][k] <= 1.0, (lag, k, r["mean"][k])
        print(f"lag {lag} ms: windows per axis {r['best_window_ms']}, "
              f"r {[round(r['mean'][k], 3) for k in ('r_x', 'r_y', 'r_z')]}")
    print("demo OK (random data, so r is near 0 by design)")


if __name__ == "__main__":
    main()