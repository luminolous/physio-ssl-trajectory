"""Registry of prior-work modules that follow the contributor code contract (contributor-jobs.md).

A module is added by copying it into ``eegtraj/prior/`` and registering one key in :data:`REGISTRY`. An entry only
says how the runner drives the module; it never changes the module's protocol:

- ``variants``: groups of ``make_samples`` keyword overrides. Each group is one reported result; inside a group the
  runner fits one model per variant and, with ``select="per_axis_val_r"``, takes for each axis the variant with the
  best Pearson r on the inner-validation samples (training subjects only).
- ``target_offset(kw, fs)``: samples from the last EEG sample of a window to its target sample. The runner finds the
  window end with an index probe, so it knows each target's time without changing ``make_samples``.
- ``val_split(trial_ids, seed)``: inner-validation masks, one ``(train, val)`` pair per training subject.
- ``fitters``: name -> ``fit(X_train, y_train, X_val, y_val, config, seed)``; default the module's ``fit``.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from types import ModuleType

import numpy as np

CONTRACT = ("PROTOCOL", "preprocess", "make_samples", "Normalizer", "Model", "fit", "predict", "score")


def check_contract(mod: ModuleType) -> None:
    """Raise if a module lacks a contract name or has the wrong kind of object."""
    missing = [n for n in CONTRACT if not hasattr(mod, n)]
    if missing:
        raise ValueError(f"{mod.__name__}: missing contract names {missing}")
    if not isinstance(mod.PROTOCOL, dict):
        raise TypeError(f"{mod.__name__}.PROTOCOL must be a dict")
    for name in ("Normalizer", "Model"):
        if not inspect.isclass(getattr(mod, name)):
            raise TypeError(f"{mod.__name__}.{name} must be a class")
    for name in ("fit", "transform"):
        if not hasattr(mod.Normalizer, name):
            raise TypeError(f"{mod.__name__}.Normalizer lacks {name}")


def per_subject_split(split: Callable) -> Callable:
    """Wrap ``split(trial_id, seed) -> (mask_train, mask_val)`` of one subject into the runner form."""
    def run(trial_ids: list[np.ndarray], seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
        return [split(t, seed=seed * 1000 + i) for i, t in enumerate(trial_ids)]
    return run


def fraction_split(fraction: float) -> Callable:
    """Default inner validation: a seeded fraction of each training subject's trials (whole trials)."""
    def split(trial_id: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
        ids = np.unique(trial_id)
        n_val = max(1, int(round(len(ids) * fraction)))
        val = np.random.default_rng(seed).choice(ids, size=n_val, replace=False)
        m = np.isin(trial_id, val)
        return ~m, m
    return per_subject_split(split)


@dataclass
class PriorEntry:
    module: str
    variants: Callable[[ModuleType], dict[str, list[dict]]] = lambda mod: {"main": [{}]}
    select: str | None = None
    target_offset: Callable[[dict, float, ModuleType], int] = lambda kw, fs, mod: 0
    val_split: Callable[[ModuleType], Callable] = lambda mod: fraction_split(0.1)
    fitters: Callable[[ModuleType], dict[str, Callable]] = lambda mod: {"model": mod.fit}
    notes: list[str] = field(default_factory=list)


def _jk_variants(mod: ModuleType) -> dict[str, list[dict]]:
    return {"main": [{}]}


def _jk_offset(kw: dict, fs: float, mod: ModuleType) -> int:
    return int(round(mod.PROTOCOL["window"]["lag_ms"] * fs / 1000.0))  # window ends at t - lag


def _jk_fitters(mod: ModuleType) -> dict[str, Callable]:
    def mlr(X_tr, y_tr, X_va, y_va, config, seed):  # paper: mLR fitted on all training samples, no validation
        return mod.fit_mlr(np.concatenate([X_tr, X_va]), np.concatenate([y_tr, y_va]))
    return {"cnn_lstm": mod.fit, "mlr": mlr}


def _esi_variants(mod: ModuleType) -> dict[str, list[dict]]:
    windows = list(mod.PROTOCOL["windows_ms"])
    return {f"lag{lag}": [{"window_ms": w, "lag_ms": lag, "ref_window_ms": max(windows)} for w in windows]
            for lag in mod.PROTOCOL["lags_ms"]}


def _esi_offset(kw: dict, fs: float, mod: ModuleType) -> int:
    return int(round(kw["lag_ms"] * fs / 1000.0)) + 1  # window is [t - lag - W, t - lag)


def _esi_split(mod: ModuleType) -> Callable:
    def run(trial_ids: list[np.ndarray], seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
        # as esi_gal_sensor.run_fold: one split over the trials of all training subjects
        gid = np.concatenate([t + i * 10_000_000 for i, t in enumerate(trial_ids)])
        tr, va = mod.split_by_trial(gid, mod.PROTOCOL["training"]["val_fraction"], seed)
        is_val = np.zeros(gid.size, bool)
        is_val[va] = True
        bounds = np.cumsum([0] + [t.size for t in trial_ids])
        return [(~is_val[a:b], is_val[a:b]) for a, b in zip(bounds[:-1], bounds[1:])]
    return run


REGISTRY: dict[str, PriorEntry] = {
    "example": PriorEntry(module="eegtraj.prior.example_ridge",
                          target_offset=lambda kw, fs, mod: 0,
                          notes=["worked example of the contract, not a paper"]),
    "jain_kumar_2023": PriorEntry(module="eegtraj.prior.jain_kumar_2023", variants=_jk_variants,
                                  target_offset=_jk_offset,
                                  val_split=lambda mod: per_subject_split(mod.split_trials),
                                  fitters=_jk_fitters),
    "esi_gal_sensor": PriorEntry(module="eegtraj.prior.esi_gal_sensor", variants=_esi_variants,
                                 select="per_axis_val_r", target_offset=_esi_offset, val_split=_esi_split,
                                 fitters=lambda mod: {"reegnet": mod.fit}),
}


def load(key: str) -> tuple[PriorEntry, ModuleType]:
    if key not in REGISTRY:
        raise KeyError(f"unknown prior-work key {key!r}; registered: {sorted(REGISTRY)}")
    entry = REGISTRY[key]
    mod = importlib.import_module(entry.module)
    check_contract(mod)
    return entry, mod
