"""Data adapter: hands WAY-EEG-GAL to a contributor module in the contract format (contributor-jobs.md).

One record per HS series (design.md SSL-29): the module's ``preprocess`` and ``make_samples`` run once per series,
and the runner concatenates the samples of a subject's series. Each record holds

    eeg       float32 (32, n_samples), raw continuous EEG of the series, original reference, 500 Hz, units as stored
              (likely microvolts, docs/dataset.md)
    ch_names  the 32 WAY-EEG-GAL channel names in the order of ``eeg``
    kin       float32 (n_samples, 3), wrist position (sensor 4, x y z) at 500 Hz, in the dataset's units (cm)
    trials    list of dicts, one per lift, sample indices into the series at 500 Hz:
              ``led_on``, ``onset`` (kinematic onset, protocol D2; SSL-29), ``hand_stop`` (``tHandStop``),
              ``lift_start`` / ``lift_end`` (the lift window of the WS file; ``lift_end`` from the cached window length,
              within 4 samples), plus ``row`` (row of the cache trials.csv), ``series`` and ``lift``.

Event times come from the cache trials.csv (window time, seconds; window sample j is at (j + 1) / 500 s), so the
series index of an event at window time e is ``hs_start_sample + round(e * 500) - 1``. Lifts without a kinematic
onset are left out and counted.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from eegtraj.data import raw_io
from eegtraj.data.wayeeggal import load_series

logger = logging.getLogger(__name__)

RAW_FS_HZ = 500.0
WRIST = 4
DECIMATION = 5  # cache rate 100 Hz from 500 Hz


@dataclass
class SeriesRecord:
    """One continuous HS series in the contract format."""

    subject: str
    series: int
    eeg: np.ndarray
    ch_names: list[str]
    kin: np.ndarray
    trials: list[dict]
    fs_hz: float = RAW_FS_HZ


def _series_index(hs_start: int, t_window_s: float) -> int:
    return int(hs_start + round(t_window_s * RAW_FS_HZ) - 1)


def trial_table(rows: pd.DataFrame) -> tuple[list[dict], int]:
    """Contract trial dicts from the cache trials.csv rows of one series. Returns (trials, n_dropped)."""
    trials, dropped = [], 0
    for row, r in rows.iterrows():
        if not np.isfinite(r.onset_s):
            dropped += 1
            continue
        hs = int(r.hs_start_sample)
        trials.append({
            "led_on": _series_index(hs, r.ev_LEDOn),
            "onset": _series_index(hs, r.onset_s),
            "hand_stop": _series_index(hs, r.ev_tHandStop),
            "lift_start": hs,
            "lift_end": hs + DECIMATION * int(r.n_samples),
            "row": int(row), "series": int(r.series), "lift": int(r.lift),
        })
    return trials, dropped


def load_subject(subject: str, cache_dir: str | Path, raw_dir: str | Path = raw_io.DEFAULT_RAW_DIR,
                 series: list[int] | None = None, trials_per_series: int | None = None) -> list[SeriesRecord]:
    """All requested HS series of a subject in the contract format.

    ``trials_per_series`` keeps the first lifts of each series (smoke runs only).
    """
    table = pd.read_csv(Path(cache_dir) / subject / "trials.csv")
    out = []
    for k in series or list(range(1, 10)):
        rows = table[table.series == k]
        if rows.empty:
            continue
        hs = load_series(subject, f"S{k}", Path(raw_dir))
        if hs.kin_pos is None or abs(hs.eeg_fs_hz - RAW_FS_HZ) > 1e-6 or hs.kin_pos.shape[-1] != hs.eeg.shape[1]:
            raise ValueError(f"{subject} S{k}: expected EEG and kinematics at 500 Hz with equal length")
        trials, dropped = trial_table(rows)
        if trials_per_series is not None:
            trials = trials[:trials_per_series]
        if dropped:
            logger.warning("%s S%d: %d lifts without kinematic onset left out", subject, k, dropped)
        n = hs.eeg.shape[1]
        # onset may precede LED-on (10 lifts over all subjects start before the cue); only the range and order of
        # onset and hand_stop are required
        bad = [t for t in trials if not (0 <= t["led_on"] < n and 0 <= t["onset"] < t["hand_stop"] < n)]
        if bad:
            raise ValueError(f"{subject} S{k}: event order or range invalid for {len(bad)} lifts")
        out.append(SeriesRecord(subject=subject, series=k, eeg=hs.eeg, ch_names=list(hs.eeg_names),
                                kin=np.ascontiguousarray(hs.kin_pos[WRIST - 1].T, dtype=np.float32), trials=trials))
    return out
