"""Synthetic data in the prior-work contract format (contributor-jobs.md), for the integration tests.

Random EEG (microvolt scale) with blink-like bursts on the frontal channels, a random-walk wrist position, and lifts
every 3 s: LED-on, onset 0.3 s later, hand stop 1.5 s after onset. All indices at 500 Hz.
"""

from __future__ import annotations

import numpy as np

from eegtraj.prior.adapter import SeriesRecord

CH_32 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6", "T7", "C3", "Cz", "C4", "T8", "TP9",
         "CP5", "CP1", "CP2", "CP6", "TP10", "P7", "P3", "Pz", "P4", "P8", "PO9", "O1", "Oz", "O2", "PO10"]
RAW_FS = 500
TRIAL_LEN_S = 3.0


def fake_series(seed: int, n_trials: int = 8, series: int = 1, subject: str = "P1") -> SeriesRecord:
    rng = np.random.default_rng(seed)
    n = int(RAW_FS * (n_trials * TRIAL_LEN_S + 4))
    eeg = rng.normal(0.0, 1.0, size=(32, n))
    blinks = np.zeros(n)
    blinks[rng.integers(RAW_FS, n - RAW_FS, size=max(1, n // (3 * RAW_FS)))] = 1.0
    kernel = np.exp(-0.5 * (np.arange(-150, 151) / 40.0) ** 2)
    blinks = np.convolve(blinks, kernel, mode="same")
    for name, gain in {"Fp1": 8.0, "Fp2": 8.0, "F7": 3.0, "F8": 3.0}.items():
        eeg[CH_32.index(name)] += gain * blinks
    eeg = (eeg * 20.0).astype(np.float32)
    kin = np.cumsum(rng.normal(0.0, 0.5, size=(n, 3)), axis=0).astype(np.float32)
    trials = []
    for k in range(n_trials):
        led_on = int(RAW_FS * (2.0 + k * TRIAL_LEN_S))
        onset = led_on + int(0.3 * RAW_FS)
        hand_stop = onset + int(1.5 * RAW_FS)
        trials.append({"led_on": led_on, "onset": onset, "hand_stop": hand_stop, "lift_start": led_on - 2 * RAW_FS,
                       "lift_end": hand_stop + RAW_FS, "row": k, "series": series, "lift": k + 1})
    return SeriesRecord(subject=subject, series=series, eeg=eeg, ch_names=list(CH_32), kin=kin, trials=trials)


def fake_loader(n_trials: int = 8, n_series: int = 1):
    """``loader(subject)`` for ``eegtraj.prior.runner.run``: deterministic synthetic series per subject."""
    def load(subject: str) -> list[SeriesRecord]:
        sid = int(subject[1:])
        return [fake_series(100 * sid + k, n_trials, series=k, subject=subject) for k in range(1, n_series + 1)]
    return load
