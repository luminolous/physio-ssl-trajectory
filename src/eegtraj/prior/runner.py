"""LOSO runner for prior-work modules that follow the contributor code contract (Experiment 3b, SSL-24 / SSL-25).

Per subject, the module's ``preprocess`` runs once per HS series (adapter, SSL-29); ``make_samples`` builds the
samples of each series, and the runner concatenates them with trial keys ``series * 1000 + index``. Per fold:

1. inner validation from the training subjects (registry ``val_split``), never the test subject;
2. ``Normalizer`` fitted on the training portion of the training subjects only;
3. ``fit`` with that portion and the inner validation (early stopping), then ``predict`` the test subject;
4. scores of the test subject:
   - ``paper``: the module's own ``score`` (its r definition, e.g. pooled over all samples of the subject);
   - ``repo``: protocol D7 per-trial r, R2, NRMSE, pooled r (labelled), and the residual metrics against the cue-locked
     template under this protocol (``residual_r_matched`` main, ``residual_r_specific`` next to it, SSL-27);
   - the same scores for ``template_cue`` under this protocol: mean training-subject target per bin of time since
     LED-on, on the module's samples and target space, no EEG.

Times of the targets: ``make_samples`` returns no times, so the runner calls it once more on an index probe (every
channel holds its sample index) and reads each window's last sample; the registry gives the window-end-to-target
offset. The probe uses the module's own ``make_samples`` unchanged.
"""

from __future__ import annotations

import copy
import inspect
import json
import logging
import random
import time
from pathlib import Path
from collections.abc import Callable
from types import ModuleType
from typing import Any

import numpy as np
import torch

from eegtraj.data.splits import Fold, load_split_config, loso_folds
from eegtraj.metrics.trajectory import (MIN_SHARED_BINS, aggregate_subject, per_trial_metrics, pooled_r, residual_r,
                                        residual_r_matched, residual_r_other_trial)
from eegtraj.prior import adapter
from eegtraj.prior.registry import PriorEntry, load

logger = logging.getLogger(__name__)

SCORE_KEYS = ("r", "r2", "nrmse", "pooled_r", "residual_r", "residual_r_other_trial", "residual_r_specific",
              "residual_r_matched")


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def deep_update(base: dict, upd: dict | None) -> dict:
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        out[k] = deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def folds_for(cfg: dict[str, Any]) -> list[Fold]:
    """``loso_main``: the 10 main test subjects, trained on the 9 other main subjects (screening subjects unused).
    ``loso_all``: every subject of the split config is tested once, trained on the 11 others."""
    split_cfg = load_split_config(cfg["split_config"])
    if cfg["folds"] == "loso_main":
        folds = [Fold(name=f.name, train_subjects=tuple(sorted(f.train_subjects + f.val_subjects, key=lambda s: int(s[1:]))),
                      val_subjects=(), test_subjects=f.test_subjects) for f in loso_folds(split_cfg)]
    elif cfg["folds"] == "loso_all":
        subjects = list(split_cfg["subjects"])
        folds = [Fold(name=f"loso_{s}", train_subjects=tuple(x for x in subjects if x != s), val_subjects=(),
                      test_subjects=(s,)) for s in subjects]
    else:
        raise ValueError(f"unknown folds {cfg['folds']!r}")
    if cfg.get("subjects"):
        folds = [f for f in folds if f.test_subjects[0] in cfg["subjects"]]
    return folds


class SubjectData:
    """Preprocessed series of one subject (``eeg_pp`` per series) plus kinematics and trials."""

    def __init__(self, subject: str, records: list[adapter.SeriesRecord], mod: ModuleType):
        self.subject = subject
        self.series = []
        for rec in records:
            eeg_pp, fs_out, ch_out = mod.preprocess(rec.eeg, rec.fs_hz, rec.ch_names)
            self.series.append({"series": rec.series, "eeg_pp": eeg_pp, "fs": float(fs_out), "kin": rec.kin,
                                "trials": rec.trials})
            rec.eeg = None  # free the raw EEG
        self.fs = self.series[0]["fs"]
        self.ch_out = list(ch_out)


def make_subject_samples(sd: SubjectData, mod: ModuleType, entry: PriorEntry, kw: dict) -> dict[str, np.ndarray]:
    """Samples of one subject for one variant: X, y, key (series * 1000 + trial index), bins (target time since LED-on
    in samples at the module's output rate), t (target sample index in the series), row (cache trials.csv row)."""
    parts = {k: [] for k in ("X", "y", "key", "bins", "t", "row")}
    for s in sd.series:
        X, y, tid = mod.make_samples(s["eeg_pp"], s["fs"], s["kin"], s["trials"], **kw)
        probe = np.broadcast_to(np.arange(s["eeg_pp"].shape[1], dtype=np.float32), s["eeg_pp"].shape)
        Xp, yp, tidp = mod.make_samples(np.ascontiguousarray(probe), s["fs"], s["kin"], s["trials"], **kw)
        if not (np.array_equal(tid, tidp) and np.array_equal(y, yp)):
            raise ValueError("make_samples is not deterministic in its EEG input")
        end = Xp.reshape(len(Xp), -1).max(axis=1).astype(np.int64)
        t = end + entry.target_offset(kw, s["fs"], mod)
        ratio = adapter.RAW_FS_HZ / s["fs"]
        led = np.array([tr["led_on"] / ratio for tr in s["trials"]])
        onset = np.array([tr["onset"] / ratio for tr in s["trials"]])
        stop = np.array([tr["hand_stop"] / ratio for tr in s["trials"]])
        tid = tid.astype(np.int64)
        if np.any(t < np.floor(onset[tid]) - 1) or np.any(t > np.ceil(stop[tid]) + 1):
            raise ValueError("probe target times fall outside [onset, hand_stop]; check target_offset")
        parts["X"].append(X)
        parts["y"].append(y.astype(np.float32))
        parts["key"].append(s["series"] * 1000 + tid)
        parts["bins"].append(np.round(t - led[tid]).astype(np.int64))
        parts["t"].append(t)
        parts["row"].append(np.array([s["trials"][i]["row"] for i in tid], dtype=np.int64))
    return {k: np.concatenate(v) for k, v in parts.items()}


def subject_X(sd: SubjectData, mod: ModuleType, kw: dict) -> np.ndarray:
    """X of one subject for one variant, same order as ``make_subject_samples`` (rebuilt per fold to save memory)."""
    return np.concatenate([mod.make_samples(s["eeg_pp"], s["fs"], s["kin"], s["trials"], **kw)[0] for s in sd.series])


def gather_training(data: dict[str, SubjectData], mod: ModuleType, kw: dict, subjects: list[str],
                    keep: dict[str, np.ndarray], masks: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Training and validation X of the training subjects, written into preallocated arrays one subject at a time
    (peak memory: the two outputs plus one subject's samples)."""
    sizes = [(int(m.sum()), int(v.sum())) for m, v in masks]
    X_tr = X_va = None
    i = j = 0
    for s, (m, v), (a, b) in zip(subjects, masks, sizes):
        X = subject_X(data[s], mod, kw)
        if len(X) != len(keep[s]):
            raise ValueError("make_samples returned a different number of samples than at the first build")
        X = X[keep[s]]
        if X_tr is None:
            X_tr = np.empty((sum(x for x, _ in sizes), *X.shape[1:]), dtype=X.dtype)
            X_va = np.empty((sum(y for _, y in sizes), *X.shape[1:]), dtype=X.dtype)
        X_tr[i:i + a], X_va[j:j + b] = X[m], X[v]
        i, j = i + a, j + b
        del X
    return X_tr, X_va


def axis_variant_plan(axis_variants: dict) -> tuple[dict[str, list[dict]], dict[str, list[int]]]:
    """``axis_variants`` (group -> {x, y, z: variant kwargs}) -> the distinct variants per group and, per axis, the
    index of the variant whose test prediction is used (fixed choice, no search; SSL-32)."""
    variants, pick = {}, {}
    for group, per_axis in axis_variants.items():
        kws: list[dict] = []
        for a in ("x", "y", "z"):
            if dict(per_axis[a]) not in kws:
                kws.append(dict(per_axis[a]))
        variants[group] = kws
        pick[group] = [kws.index(dict(per_axis[a])) for a in ("x", "y", "z")]
    return variants, pick


def fit_template(ys: list[np.ndarray], bins: list[np.ndarray]) -> tuple[np.ndarray, int]:
    """template_cue under the module's protocol: mean target per bin of time since LED-on (training subjects)."""
    y, b = np.concatenate(ys), np.concatenate(bins)
    b0 = int(b.min())
    idx = b - b0
    n = int(idx.max()) + 1
    counts = np.bincount(idx, minlength=n)
    sums = np.stack([np.bincount(idx, weights=y[:, a], minlength=n) for a in range(y.shape[1])], axis=1)
    filled = counts > 0
    last = np.maximum.accumulate(np.where(filled, np.arange(n), 0))  # gaps take the nearest earlier filled bin
    return (sums[last] / counts[last][:, None]).astype(np.float32), b0


def predict_template(template: tuple[np.ndarray, int], bins: np.ndarray) -> np.ndarray:
    values, b0 = template
    return values[np.clip(bins - b0, 0, len(values) - 1)]


def repo_scores(y: np.ndarray, pred: np.ndarray, cue: np.ndarray, key: np.ndarray, bins: np.ndarray, subject: str,
                seed: int, n_permutations: int, fs: float) -> dict[str, float]:
    agg = aggregate_subject(per_trial_metrics(y, pred, key))
    min_bins = int(round(MIN_SHARED_BINS * fs / 100.0))
    res = residual_r(y, pred, cue, key)["mean"]
    rng = np.random.default_rng([seed, int(subject[1:])])
    other = residual_r_other_trial(y, pred, cue, key, bins, rng, n_permutations, min_bins)["mean"]
    rng = np.random.default_rng([seed, int(subject[1:])])  # same pairs, as in eegtraj.baselines.scoring
    matched = residual_r_matched(y, pred, cue, key, bins, rng, n_permutations, min_bins)
    out = {"r": agg["r"]["mean"], "r2": agg["r2"]["mean"], "nrmse": agg["nrmse"]["mean"],
           "pooled_r": pooled_r(y, pred)["mean"], "residual_r": res, "residual_r_other_trial": other,
           "residual_r_specific": res - other, "residual_r_matched": matched["matched"]}
    out.update({f"r_{a}": v for a, v in agg["r"]["per_axis"].items()})
    return out


def _predict(mod: ModuleType, model, X: np.ndarray, config: dict) -> np.ndarray:
    if len(inspect.signature(mod.predict).parameters) >= 3:
        return np.asarray(mod.predict(model, X, config), dtype=np.float32)
    return np.asarray(mod.predict(model, X), dtype=np.float32)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt(float((a * a).sum()) * float((b * b).sum()))
    return float((a * b).sum() / den) if den > 0 else float("nan")


def _json(obj):
    if isinstance(obj, dict):
        return {str(k): _json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def summarize(per_subject: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    out = {}
    keys = sorted({k for v in per_subject.values() for k in v})
    for k in keys:
        vals = np.array([v.get(k, np.nan) for v in per_subject.values()], dtype=float)
        ok = np.isfinite(vals)
        out[k] = {"mean": float(vals[ok].mean()) if ok.any() else float("nan"),
                  "sd": float(vals[ok].std(ddof=1)) if ok.sum() > 1 else float("nan"), "n": int(ok.sum())}
    return out


def run(cfg: dict[str, Any], run_dir: Path,
        loader: Callable[[str], list[adapter.SeriesRecord]] | None = None) -> dict[str, Any]:
    """Run the module of ``cfg["paper"]`` over the folds; writes metrics.json and predictions/ into ``run_dir``.
    ``loader(subject)`` replaces the WAY-EEG-GAL adapter (tests use synthetic records in the contract format)."""
    entry, mod = load(cfg["paper"])
    smoke = bool(cfg.get("smoke"))
    sm = cfg.get("smoke_settings", {}) if smoke else {}
    config = deep_update(mod.PROTOCOL, cfg.get("protocol_overrides"))
    config = deep_update(config, sm.get("protocol_overrides"))
    seed = int(cfg["seed"])
    folds = folds_for(cfg)
    if smoke:
        folds = [Fold(name=f.name, train_subjects=f.train_subjects[:int(sm["train_subjects"])], val_subjects=(),
                      test_subjects=f.test_subjects) for f in folds[:int(sm["n_folds"])]]
    logger.info("paper %s (%s), %d folds, seed %d, smoke %s", cfg["paper"], entry.module, len(folds), seed, smoke)
    logger.info("fit/predict config overrides: %s", {**(cfg.get("protocol_overrides") or {}), **(sm.get("protocol_overrides") or {})})

    subjects = sorted({s for f in folds for s in f.train_subjects + f.test_subjects}, key=lambda s: int(s[1:]))
    data: dict[str, SubjectData] = {}
    for s in subjects:
        t0 = time.time()
        recs = loader(s) if loader is not None else adapter.load_subject(
            s, cfg["cache_dir"], cfg.get("raw_dir", "dataset/raw"), series=sm.get("series"),
            trials_per_series=sm.get("trials_per_series"))
        data[s] = SubjectData(s, recs, mod)
        logger.info("%s: %d series, %d lifts preprocessed in %.0f s", s, len(recs),
                    sum(len(r.trials) for r in recs), time.time() - t0)

    if cfg.get("axis_variants"):  # fixed per-axis variants (paper's reported best), no variant search (SSL-32)
        variants, axis_pick = axis_variant_plan(cfg["axis_variants"])
    else:
        variants, axis_pick = entry.variants(mod), {}
    stride = int(cfg.get("train_stride", 1))  # every stride-th target of training / validation samples (SSL-32)
    logger.info("variants %s, axis choice %s, train_stride %d", variants, axis_pick or "validation / single", stride)
    fitters = entry.fitters(mod)
    val_split = entry.val_split(mod)
    n_perm = int(cfg["scoring"]["n_permutations"])
    score_seed = int(cfg["scoring"]["seed"])
    pred_dir = run_dir / "predictions"
    pred_dir.mkdir(exist_ok=True)

    results: dict = {}  # group -> model -> subject -> {"paper": ..., "repo": ...}
    floors: dict = {}   # group -> subject -> template_cue scores
    selection: dict = {}
    training: dict = {}  # group -> model -> fold -> per variant: epochs, best epoch, validation MSE per epoch
    for group, kws in variants.items():
        # fold -> model -> per variant: val (y, pred) and test pred; test truth from the first variant
        store: dict = {f.name: {m: [] for m in fitters} for f in folds}
        truth: dict = {}
        for vi, kw in enumerate(kws):
            t0 = time.time()
            samples = {}  # per subject: everything but X (X is rebuilt per fold, see gather_training)
            for s in subjects:
                smp = make_subject_samples(data[s], mod, entry, kw)
                shape = smp.pop("X").shape
                samples[s] = smp
            logger.info("%s variant %s: samples built in %.0f s (last subject X %s)", group, kw or "default",
                        time.time() - t0, shape)
            for fold in folds:
                test = fold.test_subjects[0]
                train = list(fold.train_subjects)
                keep = {s: (samples[s]["t"] % stride == 0) if stride > 1 else np.ones(len(samples[s]["t"]), bool)
                        for s in train}
                masks = val_split([samples[s]["key"][keep[s]] for s in train], seed)
                X_tr, X_va = gather_training(data, mod, kw, train, keep, masks)
                y_tr = np.concatenate([samples[s]["y"][keep[s]][m] for s, (m, _) in zip(train, masks)])
                y_va = np.concatenate([samples[s]["y"][keep[s]][v] for s, (_, v) in zip(train, masks)])
                norm = mod.Normalizer().fit(X_tr)  # training portion of the training subjects only
                X_tr, X_va = norm.transform(X_tr), norm.transform(X_va)
                X_te = norm.transform(subject_X(data[test], mod, kw))  # every test sample, no stride
                te = samples[test]
                if vi == 0:
                    tmpl = fit_template([samples[s]["y"] for s in train], [samples[s]["bins"] for s in train])
                    truth[fold.name] = {k: te[k] for k in ("y", "key", "bins", "t", "row")}
                    truth[fold.name]["cue"] = predict_template(tmpl, te["bins"])
                elif not np.array_equal(truth[fold.name]["y"], te["y"]):
                    raise ValueError("targets differ between variants of a group; cannot combine them")
                for name, fitter in fitters.items():
                    t1 = time.time()
                    set_seeds(seed)
                    model = fitter(X_tr, y_tr, X_va, y_va, config, seed)
                    store[fold.name][name].append({"val": (y_va, _predict(mod, model, X_va, config)),
                                                   "test": _predict(mod, model, X_te, config), "kw": kw})
                    logger.info("%s %s %s %s: fitted in %.0f s (train %d, val %d, test %d samples)", group, kw or "",
                                fold.name, name, time.time() - t1, len(X_tr), len(X_va), len(X_te))
                    hist = getattr(model, "training_history", None)  # neural fits only
                    if hist is not None:
                        training.setdefault(group, {}).setdefault(name, {}).setdefault(fold.name, []).append(
                            {"kw": kw, **hist})
                        logger.info("%s %s %s %s: %d epochs, best epoch %d (val MSE %.5f), stopped by %s", group,
                                    kw or "", fold.name, name, hist["epochs"], hist["best_epoch"],
                                    hist["best_val_mse"], hist["stopped_by"])
                del X_tr, X_va, X_te, model
            del samples

        for fold in folds:
            test = fold.test_subjects[0]
            tr = truth[fold.name]
            floor = {"paper": mod.score(tr["y"], tr["cue"], tr["key"]),
                     "repo": repo_scores(tr["y"], tr["cue"], tr["cue"], tr["key"], tr["bins"], test, score_seed,
                                         n_perm, data[test].fs)}
            floor["repo"]["residual_r_matched"] = 0.0  # rigid predictor: 0 by definition (SSL-27); computed value is NaN
            floors.setdefault(group, {})[test] = floor
            for name, fits in store[fold.name].items():
                if group in axis_pick:
                    best = axis_pick[group]
                    pred = np.stack([fits[best[a]]["test"][:, a] for a in range(3)], axis=1)
                    selection.setdefault(group, {}).setdefault(name, {})[fold.name] = [fits[b]["kw"] for b in best]
                elif entry.select == "per_axis_val_r" and len(fits) > 1:
                    best = []
                    for a in range(3):
                        vals = [_pearson(f["val"][0][:, a], f["val"][1][:, a]) for f in fits]
                        vals = [-np.inf if np.isnan(v) else v for v in vals]
                        best.append(int(np.argmax(vals)))
                    pred = np.stack([fits[best[a]]["test"][:, a] for a in range(3)], axis=1)
                    selection.setdefault(group, {}).setdefault(name, {})[fold.name] = [fits[b]["kw"] for b in best]
                elif len(fits) == 1:
                    pred = fits[0]["test"]
                else:
                    raise ValueError("several variants in a group need a selection rule")
                res = {"paper": mod.score(tr["y"], pred, tr["key"]),
                       "repo": repo_scores(tr["y"], pred, tr["cue"], tr["key"], tr["bins"], test, score_seed, n_perm,
                                           data[test].fs)}
                results.setdefault(group, {}).setdefault(name, {})[test] = res
                np.savez_compressed(pred_dir / f"{group}__{name}__{test}.npz", y_true=tr["y"], y_pred=pred,
                                    cue=tr["cue"], key=tr["key"], bins=tr["bins"], t=tr["t"], row=tr["row"])
                logger.info("%s %s %s: paper r_mean %.3f | per-trial r %.3f, matched %.3f, rrs %.3f | "
                            "template_cue paper r_mean %.3f, per-trial r %.3f", group, name, test,
                            res["paper"]["r_mean"], res["repo"]["r"], res["repo"]["residual_r_matched"],
                            res["repo"]["residual_r_specific"], floor["paper"]["r_mean"], floor["repo"]["r"])

    aggregate = {}
    for group, by_model in results.items():
        aggregate[group] = {name: {"paper": summarize({s: v["paper"] for s, v in subj.items()}),
                                   "repo": summarize({s: v["repo"] for s, v in subj.items()})}
                            for name, subj in by_model.items()}
        aggregate[group]["template_cue"] = {"paper": summarize({s: v["paper"] for s, v in floors[group].items()}),
                                            "repo": summarize({s: v["repo"] for s, v in floors[group].items()})}
    metrics = {"paper": cfg["paper"], "module": entry.module, "folds": cfg["folds"], "smoke": smoke, "seed": seed,
               "fold_subjects": {f.name: {"train": list(f.train_subjects), "test": list(f.test_subjects)} for f in folds},
               "fit_config": config, "train_stride": stride, "axis_variants": cfg.get("axis_variants"),
               "per_subject": results, "template_cue": floors, "selection": selection, "training": training,
               "aggregate": aggregate,
               "notes": ["paper scores use the module's own r definition; repo scores follow protocol D7 per trial",
                         "template_cue: training-subject mean target per bin of time since LED-on on the module's samples",
                         "preprocess and make_samples run per HS series (SSL-29); onset = kinematic onset (D2)",
                         *entry.notes]}
    (run_dir / "metrics.json").write_text(json.dumps(_json(metrics), indent=2), encoding="utf-8")
    for group, agg in aggregate.items():
        for name, a in agg.items():
            logger.info("AGGREGATE %s %s: paper r_mean %.3f +- %.3f | per-trial r %.3f, matched %.3f, rrs %.3f (n %d)",
                        group, name, a["paper"]["r_mean"]["mean"], a["paper"]["r_mean"]["sd"], a["repo"]["r"]["mean"],
                        a["repo"]["residual_r_matched"]["mean"], a["repo"]["residual_r_specific"]["mean"],
                        a["repo"]["r"]["n"])
    return metrics
