"""Prior-work integration (contributor jobs 1-2, Experiment 3b): contract, protocol behaviour, runner, leakage.

From the contributors' demos (tests/contrib/*_demo.py) plus the repository-side checks: target times found by the
index probe, the runner reproduces esi_gal_sensor.run_fold, and the test subject's data cannot reach the fitted
Normalizer or the inner validation.
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from eegtraj.prior import REGISTRY, load
from eegtraj.prior import esi_gal_sensor as eg
from eegtraj.prior import jain_kumar_2023 as jk
from eegtraj.prior.runner import SubjectData, make_subject_samples, run
from tests.fixtures.contract_data import CH_32, fake_loader, fake_series


def base_cfg(paper: str, overrides: dict | None = None) -> dict:
    return {"paper": paper, "split_config": "configs/splits/default.yaml", "folds": "loso_main", "seed": 1,
            "protocol_overrides": overrides or {}, "scoring": {"seed": 0, "n_permutations": 2}, "smoke": True,
            "smoke_settings": {"n_folds": 1, "train_subjects": 2}}


@pytest.mark.parametrize("key", sorted(REGISTRY))
def test_registered_modules_follow_contract(key):
    entry, mod = load(key)
    assert callable(mod.preprocess) and callable(mod.make_samples) and callable(mod.score)
    assert entry.variants(mod)


def test_jain_kumar_shapes_alignment_and_split():
    rec = fake_series(0, n_trials=6)
    eeg_pp, fs, chs = jk.preprocess(rec.eeg, 500.0, rec.ch_names)
    assert eeg_pp.shape == (21, rec.eeg.shape[1] // 5) and eeg_pp.dtype == np.float32 and fs == 100.0
    assert chs == jk.PROTOCOL["channels"]["names"]
    X, y, tid = jk.make_samples(eeg_pp, fs, rec.kin, rec.trials)
    assert X.shape[1:] == (35, 21) and y.shape == (len(X), 3) and set(np.unique(tid)) == set(range(6))
    t0 = int(round(rec.trials[0]["onset"] / 5))
    assert np.array_equal(X[0], eeg_pp[:, t0 - 35 + 1:t0 + 1].T)  # lag 0: window ends at the target sample
    assert jk.PROTOCOL["preprocess"]["ica"] == "fastica_auto"  # SSL-31
    jk_cfg = jk.PROTOCOL["preprocess"]
    jk_cfg["ica"] = "skipped"
    try:
        no_ica, _, _ = jk.preprocess(rec.eeg, 500.0, rec.ch_names)
    finally:
        jk_cfg["ica"] = "fastica_auto"
    assert no_ica.shape == eeg_pp.shape and not np.allclose(no_ica, eeg_pp)  # ICA changes the frontal channels
    m_tr, m_va = jk.split_trials(tid, seed=0)
    assert not np.any(m_tr & m_va) and len(np.unique(tid[m_va])) == 5  # min(30, n_trials - 1)


def test_jain_kumar_fit_is_seeded_and_mlr_runs():
    rec = fake_series(1, n_trials=4)
    eeg_pp, fs, _ = jk.preprocess(rec.eeg, 500.0, rec.ch_names)
    X, y, _ = jk.make_samples(eeg_pp, fs, rec.kin, rec.trials)
    cfg = copy.deepcopy(jk.PROTOCOL)
    cfg["training"].update(max_epochs=1, device="cpu")
    p1 = jk.predict(jk.fit(X[:400], y[:400], X[400:500], y[400:500], cfg, seed=3), X[:64])
    p2 = jk.predict(jk.fit(X[:400], y[:400], X[400:500], y[400:500], cfg, seed=3), X[:64])
    assert np.allclose(p1, p2, atol=1e-5) and (p1 >= 0).all()  # ReLU output layer (paper)
    lin = jk.fit_mlr(X[:500], y[:500])
    assert jk.predict(lin, X[:10]).shape == (10, 3)


def test_neural_fits_record_epoch_history():
    """Jain and ESI fits record epochs, best epoch and validation MSE per epoch (logged by the runner)."""
    rec = fake_series(1, n_trials=4)
    eeg_pp, fs, _ = jk.preprocess(rec.eeg, 500.0, rec.ch_names)
    X, y, _ = jk.make_samples(eeg_pp, fs, rec.kin, rec.trials)
    cfg = copy.deepcopy(jk.PROTOCOL)
    cfg["training"].update(max_epochs=3, patience=100, device="cpu")
    h = jk.fit(X[:400], y[:400], X[400:500], y[400:500], cfg, seed=3).training_history
    assert h["epochs"] == 3 and len(h["val_mse"]) == 3 and h["stopped_by"] == "max_epochs"
    assert h["best_val_mse"] == min(h["val_mse"]) and h["val_mse"][h["best_epoch"] - 1] == h["best_val_mse"]
    cfg["training"].update(max_epochs=50, patience=1)
    h = jk.fit(X[:400], y[:400], X[400:500], y[400:500], cfg, seed=3).training_history
    assert h["stopped_by"] == "max_epochs" or h["epochs"] == h["best_epoch"] + 1  # patience 1: one epoch after the best
    ecfg = copy.deepcopy(eg.PROTOCOL)
    ecfg["training"].update(max_epochs=2, patience=100, device="cpu")
    rng = np.random.default_rng(0)
    Xe = rng.standard_normal((300, 18, 40)).astype(np.float32)
    ye = rng.standard_normal((300, 3)).astype(np.float32)
    he = eg.fit(Xe[:200], ye[:200], Xe[200:], ye[200:], ecfg, seed=1).training_history
    assert he["epochs"] == 2 and he["stopped_by"] == "max_epochs"


def test_esi_window_ends_before_lag_and_ica_removes_blink():
    rec = fake_series(2, n_trials=6)
    eeg_pp, fs, chs = eg.preprocess(rec.eeg, 500.0, rec.ch_names)
    assert eeg_pp.shape[0] == 18 and fs == 100.0 and chs == eg.PROTOCOL["channels"]
    X, _, _ = eg.make_samples(eeg_pp, fs, rec.kin, rec.trials)
    L = int(round(eg.PROTOCOL["lag_ms"] * fs / 1000))
    t0 = rec.trials[0]["onset"] // 5
    corrupted = eeg_pp.copy()
    corrupted[:, t0 - L:] = 1e6
    X2, _, _ = eg.make_samples(corrupted, fs, rec.kin, rec.trials)
    assert np.array_equal(X[0], X2[0])  # nothing at or after t - lag
    assert np.allclose(eeg_pp.mean(axis=1), 0, atol=1e-4) and np.allclose(eeg_pp.std(axis=1), 1, atol=1e-3)  # Eq. 2
    assert eg.PROTOCOL["lags_ms"] == [50] and not vars(eg.Normalizer().fit(X))  # SSL-31
    rng = np.random.default_rng(0)
    x = rng.normal(size=(32, 8000))
    blink = np.zeros(8000)
    blink[::300] = 1.0
    blink = np.convolve(blink, np.exp(-0.5 * (np.arange(-30, 31) / 8.0) ** 2), mode="same")
    x[CH_32.index("Fp1")] += 8 * blink
    x[CH_32.index("Fp2")] += 8 * blink
    x = x - x.mean(axis=0, keepdims=True)
    clean, removed = eg.ica_remove_artifacts(x, 100.0, CH_32)
    assert 3 <= len(removed) <= 6
    assert abs(np.corrcoef(clean[0], blink)[0, 1]) < 0.3 * abs(np.corrcoef(x[0], blink)[0, 1])


@pytest.mark.parametrize("key, kw", [("jain_kumar_2023", {}), ("esi_gal_sensor", {"window_ms": 250, "lag_ms": 100}),
                                     ("example", {})])
def test_index_probe_finds_the_target_sample(key, kw):
    """Target times from the probe must index the module's own processed kinematics."""
    entry, mod = load(key)
    rec = fake_series(3, n_trials=4)
    sd = SubjectData("P1", [rec], mod)
    s = make_subject_samples(sd, mod, entry, kw)
    kin = rec.kin.astype(np.float64)
    if key == "esi_gal_sensor":
        k = eg._prep_kinematics(kin, 500.0, 100.0)
    elif key == "jain_kumar_2023":
        from scipy.signal import firwin
        kc = jk.PROTOCOL["kinematics"]
        h = firwin(kc["lowpass_numtaps"], kc["lowpass_hz"], window="hamming", fs=kc["raw_fs_hz"])
        k = np.stack([jk._fir_zero_phase(kin[:, a], h) for a in range(3)])
        k = ((k - k.min(axis=1, keepdims=True)) / (k.max(axis=1, keepdims=True) - k.min(axis=1, keepdims=True)))[:, ::5].T
    else:
        k = rec.kin[::5]
    assert np.allclose(s["y"], k[s["t"]], atol=1e-5)
    led = np.array([t["led_on"] / 5 for t in rec.trials])[s["key"] - 1000]
    assert np.array_equal(s["bins"], np.round(s["t"] - led).astype(np.int64))


def test_runner_reproduces_esi_run_fold(tmp_path, monkeypatch):
    """Per-axis window selection on validation and the scores equal esi_gal_sensor.run_fold on the same data."""
    monkeypatch.setitem(eg.PROTOCOL, "windows_ms", [250, 400])
    monkeypatch.setitem(eg.PROTOCOL, "lags_ms", [100])
    over = {"training": {"max_epochs": 1, "device": "cpu"}}
    cfg = base_cfg("esi_gal_sensor", over)
    cfg["subjects"] = ["P1"]
    loader = fake_loader(n_trials=6)
    out = run(cfg, tmp_path, loader=loader)
    fold = out["fold_subjects"]["loso_P1"]
    subjects = {i: None for i in range(3)}
    names = fold["train"] + fold["test"]
    for i, name in enumerate(names):
        rec = loader(name)[0]
        eeg_pp, fs, _ = eg.preprocess(rec.eeg, 500.0, rec.ch_names)
        subjects[i] = (eeg_pp, rec.kin, rec.trials)
    ref_cfg = copy.deepcopy(eg.PROTOCOL)
    ref_cfg["training"].update(max_epochs=1, device="cpu")
    ref = eg.run_fold(subjects, [0, 1], [2], 100, ref_cfg, seed=1)
    mine = out["per_subject"]["lag100"]["reegnet"]["P1"]["paper"]
    chosen = [kw["window_ms"] for kw in out["selection"]["lag100"]["reegnet"]["loso_P1"]]
    assert chosen == ref["best_window_ms"]
    for k in ("r_x", "r_y", "r_z", "r_mean"):
        assert mine[k] == pytest.approx(ref["per_subject"][2][k], abs=1e-5)


def test_runner_outputs_and_template_floor(tmp_path):
    out = run(base_cfg("example"), tmp_path, loader=fake_loader(n_trials=6, n_series=2))
    saved = json.loads((tmp_path / "metrics.json").read_text())
    assert saved["aggregate"]["main"]["template_cue"]["repo"]["residual_r_matched"]["mean"] == 0.0
    subj = next(iter(out["per_subject"]["main"]["model"]))
    res = out["per_subject"]["main"]["model"][subj]
    assert res["paper"]["r_mean"] == pytest.approx(res["repo"]["r"], abs=1e-6)  # example scores per trial, as D7
    npz = np.load(tmp_path / "predictions" / f"main__model__{subj}.npz")
    assert npz["y_pred"].shape == npz["y_true"].shape and set(np.unique(npz["key"] // 1000)) == {1, 2}


@pytest.mark.parametrize("key, over", [("example", {}), ("esi_gal_sensor", {"training": {"max_epochs": 1, "device": "cpu"}})])
def test_test_subject_data_does_not_reach_training(tmp_path, monkeypatch, key, over):
    """Replacing the test subject's EEG and kinematics leaves the fitted Normalizer and the validation split unchanged."""
    entry, mod = load(key)
    if key == "esi_gal_sensor":
        monkeypatch.setitem(eg.PROTOCOL, "windows_ms", [250])
        monkeypatch.setitem(eg.PROTOCOL, "lags_ms", [100])
    seen = []
    fit = mod.Normalizer.fit

    def spy(self, X):
        out = fit(self, X)
        seen.append({k: np.array(v, copy=True) for k, v in vars(self).items()})
        return out
    monkeypatch.setattr(mod.Normalizer, "fit", spy)
    base = fake_loader(n_trials=5)

    def altered(subject):
        recs = base(subject)
        if subject == "P1":
            rng = np.random.default_rng(99)
            for r in recs:
                r.eeg = (rng.normal(size=r.eeg.shape) * 50).astype(np.float32)
                r.kin = r.kin[::-1].copy()
        return recs
    cfg = base_cfg(key, over)
    cfg["subjects"] = ["P1"]
    for name, loader in (("a", base), ("b", altered)):
        (tmp_path / name).mkdir()
        run(cfg, tmp_path / name, loader=loader)
    assert len(seen) == 2 and seen[0].keys() == seen[1].keys()
    for k in seen[0]:
        assert np.array_equal(seen[0][k], seen[1][k]), k


def test_fixed_axis_windows_and_training_stride(tmp_path, monkeypatch):
    """SSL-32: fixed per-axis windows (no search), stride on training / validation samples only, all test samples."""
    entry, mod = load("esi_gal_sensor")
    seen = []
    fit = mod.fit

    def spy(X_tr, y_tr, X_va, y_va, config, seed):
        seen.append((X_tr.shape, len(X_va)))
        return fit(X_tr, y_tr, X_va, y_va, config, seed)
    monkeypatch.setattr(mod, "fit", spy)
    cfg = base_cfg("esi_gal_sensor", {"training": {"max_epochs": 1, "device": "cpu"}})
    cfg["subjects"] = ["P1"]
    w = {"lag_ms": 50, "ref_window_ms": 450}
    cfg["axis_variants"] = {"lag50": {"x": {"window_ms": 400, **w}, "y": {"window_ms": 400, **w},
                                      "z": {"window_ms": 450, **w}}}
    loader = fake_loader(n_trials=6)
    full = {}
    for stride in (1, 5):
        cfg["train_stride"] = stride
        (tmp_path / str(stride)).mkdir()
        out = run(cfg, tmp_path / str(stride), loader=loader)
        chosen = out["selection"]["lag50"]["reegnet"]["loso_P1"]
        assert [c["window_ms"] for c in chosen] == [400, 400, 450]
        full[stride] = np.load(tmp_path / str(stride) / "predictions" / "lag50__reegnet__P1.npz")["y_true"]
    assert [s[0][2] for s in seen] == [40, 45, 40, 45]  # two windows per run, one fit each
    n1, n5 = seen[0][0][0] + seen[0][1], seen[2][0][0] + seen[2][1]
    assert abs(n5 - n1 / 5) <= n1 * 0.02 + 20  # training + validation strided
    assert np.array_equal(full[1], full[5])  # every test sample scored
