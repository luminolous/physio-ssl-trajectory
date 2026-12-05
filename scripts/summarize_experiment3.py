"""Experiment 3 summary (RQ3, output head; design.md "Experiment 3", SSL-24, SSL-27, SSL-33). ANALYSIS ONLY, no training.

Runs (``scripts/run_experiment3.py``): fine-tune, hybrid, lejepa_guided encoder; heads direct, residual, global_warp,
proposed with decoder seeds 1-3 (``exp3``); ablation rows of the proposed head, seed 1 only (SSL-33):
``exp3-abl-nophase`` (no phase uncertainty), ``exp3-abl-noaux`` (no auxiliary head), ``exp3-abl-single`` (one template).

Tables:
- Main table: per head, mean +- SD over the 10 test subjects (seeds averaged per subject first) of r, R2, NRMSE,
  residual_r_matched (main trial-specific metric, SSL-27) and residual_r_specific; template_cue and the head floor
  (cue_phi) rows; differences to template_cue and to the head floor with Wilcoxon p and n+ (residual_r_specific is not
  compared with the rigid floors; their residual_r_matched is 0 by definition).
- Head comparisons: each head minus the proposed head (paired over subjects).
- Ablation: ablation minus the full proposed head with the same seed (1), paired over subjects; 1 seed, so seed
  variation is not covered (SSL-33).
- Flexibility (design.md "Experiment 3", SSL-23): prediction-spread ratio, trial-feature correlations (prediction
  features on the whole stream), DTW shape error and timing share, residual share, condition sensitivity.
- Efficiency: parameters and median epoch time from the runs; with ``--measure-efficiency`` (needs a free GPU) also
  amortized latency per 0.2 s step (whole-stream forward of one lift / its patches, batch 1, GPU and CPU) and peak GPU
  memory of one training step (16 lifts, bf16), measured on fold loso_P1 of the seed 1 models.
- Reference rows: data-baselines models (0.5 s history) and the history-ablation CNN-LSTM / EEGNet (2 s history), read
  from their summaries; different decoders and floors, no residual_r_matched.
- Prior work: Experiment 3b runs (``output/proposed-model/prior``) and reported numbers
  (``output/proposed-model/summary/prior-work``) when they exist; otherwise listed as pending. Re-run this script later
  to add them.
- Limitations: the SSL-33 cuts and the other stated limitations.

Writes to a new output/proposed-model/summary/experiment3/<run-id>/: per_subject.csv, main_table.csv, comparisons.csv,
ablation.csv, flexibility_per_subject.csv, flexibility.csv, efficiency.csv, references.csv, prior_work.csv, summary.md,
metrics.json.

Usage (from repo root):
    .venv\\Scripts\\python scripts\\summarize_experiment3.py
    .venv\\Scripts\\python scripts\\summarize_experiment3.py --measure-efficiency
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import wilcoxon

from eegtraj.data.lift_streams import PRE_LIFT_SAMPLES
from eegtraj.data.windows import load_subject_samples
from eegtraj.metrics.flexibility import FEATURES, subject_flexibility
from eegtraj.utils.run import setup_run

DECODER = Path("output/proposed-model/decoder")
PRIOR = Path("output/proposed-model/prior")
PRIOR_REPORTED = Path("output/proposed-model/summary/prior-work")
OUT = Path("output/proposed-model/summary/experiment3")
SUFFIX = "_hybrid_finetune_lejepa_guided"
HEADS = ("direct", "residual", "global_warp", "proposed")
ABLATIONS = {"exp3-abl-nophase": "no phase uncertainty", "exp3-abl-noaux": "no auxiliary head",
             "exp3-abl-single": "single template"}
METRICS = ("r", "r2", "nrmse", "residual_r_matched", "residual_r_specific")
FLOOR_METRICS = ("r", "r2", "nrmse", "residual_r_matched")  # rrs is not compared with rigid floors (SSL-27)
LIMITATIONS = [
    "Ablation rows use 1 decoder seed (SSL-33): their paired differences cover subject variation only, not seed "
    "variation.",
    "Experiment 3b uses 1 seed; Jain & Kumar 2023 only with `loso_all` (12 subjects); ESI-GAL only with `loso_all`, the "
    "paper's reported best window per axis (window search not repeated) and training samples every 50 ms (SSL-32, "
    "SSL-33).",
    "External encoder (LaBraM): frozen pretrained and frozen random-init with 3 seeds, fine-tune pretrained with 1 seed, "
    "fine-tune random-init not run, so LaBraM fine-tune has no paired random-weight control (SSL-33).",
    "Experiment 4: two encoders (scratch, lejepa_guided), hybrid input and fine-tune only (SSL-33).",
    "One pretraining run per encoder variant; decoder seeds only cover decoder variation.",
    "EEG statistics per subject from its own unlabelled recording (transductive, D9).",
    "Reference rows (data-baselines, history ablation) use other decoders, inputs (EEG only) and training rules; they "
    "are not paired comparisons.",
]


def runs(name: str, head: str) -> list[Path]:
    return [p.parent for p in sorted((DECODER / f"{name}__{head}{SUFFIX}").glob("*/metrics.json"))
            if not p.parent.name.endswith("_smoke")]


def epoch_seconds(run: Path) -> float:
    log = (run / "run.log").read_text(encoding="utf-8")
    return float(np.median([float(x) for x in re.findall(r"epoch \d+:.*\(([\d.]+) s\)", log)]))


def collect() -> tuple[pd.DataFrame, list[dict]]:
    rows, run_rows = [], []
    configs = [("exp3", h, h, "head") for h in HEADS] + [(n, "proposed", lab, "ablation") for n, lab in ABLATIONS.items()]
    for name, head, label, kind in configs:
        for run in runs(name, head):
            m = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
            seed = int(m["decoder_seed"])
            run_rows.append({"model": label, "kind": kind, "seed": seed, "run": run.as_posix(),
                             "parameters": m["per_fold"][0]["parameters"]["total"],
                             "trainable": m["per_fold"][0]["parameters"]["trainable"],
                             "epoch_s_median": epoch_seconds(run), "wall_min": m["wall_seconds"] / 60})
            for s, sc in m["per_subject"].items():
                rows.append({"model": label, "kind": kind, "seed": seed, "subject": s, "run": run.as_posix(),
                             **{k: sc[k] for k in METRICS},
                             **{f"cue_{k}": m["floor_template_cue"][s][k] for k in METRICS[:3]},
                             **{f"headfloor_{k}": m["floor_cue_phi"][s][k] for k in METRICS[:3]},
                             "cue_residual_r_matched": 0.0, "headfloor_residual_r_matched": 0.0})
    if not rows:
        raise SystemExit(f"no finished Experiment 3 runs under {DECODER}")
    return pd.DataFrame(rows), run_rows


def paired(a: pd.Series, b: pd.Series) -> dict:
    """a - b over subjects (aligned by index)."""
    d = (a - b).dropna()
    p = float(wilcoxon(d).pvalue) if len(d) >= 5 and (d != 0).any() else np.nan
    return {"mean_diff": float(d.mean()), "sd_diff": float(d.std(ddof=1)) if len(d) > 1 else np.nan,
            "n_subjects": int(len(d)), "n_pos": int((d > 0).sum()), "p_wilcoxon": p}


def subject_means(ps: pd.DataFrame, model: str, seed: int | None = None) -> pd.DataFrame:
    d = ps[ps.model == model]
    if seed is not None:
        d = d[d.seed == seed]
    return d.groupby("subject").mean(numeric_only=True)


def main_table(ps: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, comps = [], []
    heads = [h for h in HEADS if (ps.model == h).any()]
    any_head = subject_means(ps, heads[0])
    for label, prefix in (("template_cue", "cue_"), ("head floor (cue_phi)", "headfloor_")):
        rows.append({"model": label, "seeds": "-", "n_subjects": len(any_head),
                     **{f"{k}_mean": any_head[f"{prefix}{k}"].mean() for k in FLOOR_METRICS},
                     **{f"{k}_sd": any_head[f"{prefix}{k}"].std(ddof=1) for k in FLOOR_METRICS}})
    for h in heads:
        sm = subject_means(ps, h)
        seeds = sorted(ps[ps.model == h].seed.unique())
        rows.append({"model": h, "seeds": " ".join(map(str, seeds)), "n_subjects": len(sm),
                     **{f"{k}_mean": sm[k].mean() for k in METRICS}, **{f"{k}_sd": sm[k].std(ddof=1) for k in METRICS}})
        for floor, prefix in (("template_cue", "cue_"), ("head floor", "headfloor_")):
            for k in FLOOR_METRICS:
                comps.append({"comparison": f"{h} - {floor}", "metric": k, **paired(sm[k], sm[f"{prefix}{k}"])})
        if h != "proposed" and "proposed" in heads:
            ref = subject_means(ps, "proposed")
            for k in METRICS:
                comps.append({"comparison": f"{h} - proposed", "metric": k, **paired(sm[k], ref[k])})
    return pd.DataFrame(rows), pd.DataFrame(comps)


def ablation_table(ps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    full = subject_means(ps, "proposed", seed=1)
    for label in ABLATIONS.values():
        if not (ps.model == label).any():
            continue
        ab = subject_means(ps, label, seed=1)
        for k in METRICS:
            rows.append({"ablation": label, "metric": k, "ablation_mean": ab[k].mean(), "full_mean_seed1": full[k].mean(),
                         **paired(ab[k], full[k])})
    return pd.DataFrame(rows)


TRIALS: dict[str, tuple[pd.DataFrame, float]] = {}


def subject_trials(cache_dir: str, s: str) -> tuple[pd.DataFrame, float]:
    """Trials table and rate of the cache view the decoder runner scores on (pre-lift history included)."""
    if s not in TRIALS:
        smp = load_subject_samples(cache_dir, s, "broadband", "car", "all", "position", history=PRE_LIFT_SAMPLES + 1,
                                   pre_lift=True)
        TRIALS[s] = (smp.trials, float(smp.fs_hz))
    return TRIALS[s]


def flexibility(run: Path, model: str, seed: int, dtw_downsample: int) -> list[dict]:
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    z = np.load(run / "predictions.npz")
    subjects = sorted({k.split("__")[0] for k in z.files}, key=lambda s: int(s[1:]))
    out = []
    for s in subjects:
        tr, fs = subject_trials(cfg["cache_dir"], s)
        rows = z[f"{s}__trial_row"].astype(np.int64)
        t = (z[f"{s}__sample_idx"] - tr.offset_start.to_numpy()[rows] + 1) / fs - tr.ev_LEDOn.to_numpy()[rows]
        full = f"{s}__full_y" in z.files
        delta = z[f"{s}__delta"] if f"{s}__delta" in z.files else None
        f = subject_flexibility(z[f"{s}__y_true"], z[f"{s}__y"], rows, t, condition=tr.weight_g, delta=delta,
                                y_pred_full=z[f"{s}__full_y"] if full else None,
                                t_full=z[f"{s}__full_t_led"] if full else None,
                                ids_full=z[f"{s}__full_trial_row"].astype(np.int64) if full else None, fs=fs,
                                dtw_downsample=dtw_downsample)
        cond = {c["feature"]: c for c in f.get("condition", [])}
        out.append({"model": model, "seed": seed, "subject": s, "feature_source": f["feature_source"],
                    "spread_ratio": f["spread_ratio"]["mean"], **{f"feature_r_{k}": f["feature_r"][k] for k in FEATURES},
                    **{f"feature_used_{k}": f["feature_edges"][k]["used"] for k in FEATURES},
                    "dtw_rmse": f["shape"]["dtw_rmse"], "rmse": f["shape"]["rmse"],
                    "timing_share": f["shape"]["timing_share"], "residual_share": f.get("residual_share", np.nan),
                    **{f"cond_same_sign_{k}": cond[k]["same_sign"] for k in cond},
                    **{f"cond_ratio_{k}": cond[k]["ratio"] for k in cond}, "n_trials": f["n_trials"]})
    return out


def md_table(path: Path) -> pd.DataFrame:
    """First markdown table of a file as a DataFrame (strings)."""
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.startswith("|")]
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    body = [[c.strip() for c in l.strip("|").split("|")] for l in lines[2:] if not set(l) <= set("|:- ")]
    body = [b for b in body if len(b) == len(head)]
    return pd.DataFrame(body, columns=head)


def references() -> pd.DataFrame:
    rows = []
    base = Path("output/data-baselines/summary/models.md")
    if base.exists():
        t = md_table(base)
        for cfg, label in (("ridge_lag", "ridge (25 lags)"), ("eegnet", "EEGNet"), ("shallowconvnet", "ShallowConvNet"),
                           ("cnn_lstm", "CNN-LSTM")):
            r = t[(t.group == "baselines") & (t.config == cfg)]
            if len(r):
                r = r.iloc[0]
                rows.append({"model": label, "history_s": 0.5, "input": "EEG (32 ch)", "seeds": r.n_runs,
                             "training": "data-baselines protocol (lr grid / closed form)", "r_mean": float(r.r_mean),
                             "r_sd": float(r.r_sd), "r2_mean": float(r.r2_mean), "nrmse_mean": float(r.nrmse_mean),
                             "source": base.as_posix()})
    hist = Path("output/diagnostics/history/summary/summary.md")
    if hist.exists():
        t = md_table(hist)
        for model, label in (("eegnet", "EEGNet"), ("cnn_lstm", "CNN-LSTM")):
            r = t[(t.model == model) & (t.history_s.astype(float) == 2.0)]
            if len(r):
                r = r.iloc[0]
                rows.append({"model": label, "history_s": 2.0, "input": "EEG (32 ch)", "seeds": r.seeds,
                             "training": "history ablation, fixed lr 1e-3, wd 0.01", "r_mean": float(r.r),
                             "r_sd": float(r.r_sd), "r2_mean": float(r.r2), "nrmse_mean": float(r.nrmse),
                             "source": hist.as_posix()})
    return pd.DataFrame(rows)


def prior_work() -> pd.DataFrame:
    rows = []
    for mfile in sorted(PRIOR.glob("*/*/metrics.json")):
        m = json.loads(mfile.read_text(encoding="utf-8"))
        if m.get("smoke") or len(m["fold_subjects"]) < 10:  # smoke and partial (--subjects) check runs
            continue
        for group, by_model in m["aggregate"].items():
            for name, a in by_model.items():
                rows.append({"source": "reproduced (Experiment 3b)", "paper": m["paper"], "folds": m["folds"],
                             "seed": m["seed"], "group": group, "model": name,
                             "paper_r_mean": a["paper"]["r_mean"]["mean"], "paper_r_sd": a["paper"]["r_mean"]["sd"],
                             "per_trial_r": a["repo"]["r"]["mean"], "residual_r_matched": a["repo"]["residual_r_matched"]["mean"],
                             "n_subjects": a["repo"]["r"]["n"], "run": mfile.parent.as_posix()})
    reported = sorted(PRIOR_REPORTED.glob("*/prior_work.csv"))
    if reported:
        rep = pd.read_csv(reported[-1])
        rep.insert(0, "source", f"reported ({reported[-1].as_posix()})")
        return pd.concat([pd.DataFrame(rows), rep], ignore_index=True)
    return pd.DataFrame(rows)


def measure_efficiency(run_rows: list[dict]) -> pd.DataFrame:
    """Latency per 0.2 s step and peak training memory of the seed 1 model of each head, fold loso_P1."""
    spec = importlib.util.spec_from_file_location("rescore_occlusion", Path("scripts/rescore_occlusion.py"))
    ro = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ro)
    from eegtraj.data.decoder_labels import training_aux_classes
    from eegtraj.data.lift_streams import aux_patch_targets
    from eegtraj.data.splits import load_split_config, make_folds
    from eegtraj.models.decoder import decoder_loss
    from eegtraj.models.decoder_runner import collate, model_inputs

    out = []
    gpu = torch.device("cuda") if torch.cuda.is_available() else None
    for rr in run_rows:
        if rr["kind"] != "head" or rr["seed"] != 1:
            continue
        run = Path(rr["run"])
        cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        fold = next(f for f in make_folds(load_split_config(cfg["split_config"]), "loso") if f.name == "loso_P1")
        names = sorted(set(fold.train_subjects) | set(fold.val_subjects) | set(fold.test_subjects), key=lambda s: int(s[1:]))
        subj, ctx, template, tmpl, tau0, s0, prior, cue = ro.fold_setup(cfg, fold, names)
        m = cfg["model"]
        prior_dict = {"t0": prior.t0, "dt": prior.dt, "mu": prior.mu, "sd": prior.sd} if m.get("phase_prior", True) else None
        ckpt = torch.load(run / "models" / "loso_P1.pt", map_location="cpu", weights_only=False)
        enc, _ = ro.build_encoder(m["encoder"], cfg["cache_dir"], names[0], m["setting"])
        model = ro.StreamDecoder(m["head"], enc, bool(m["ocular"]), ro.TemplateBank.from_templates(tmpl),
                                 freeze_encoder=False, d_fused=int(m["d_fused"]), d_ocular=int(m["d_ocular"]),
                                 ocular_channels=int(m["ocular_channels"]), a_max=float(m["a_max"]), tau0=tau0, s0=s0,
                                 clock_log_range=float(m["clock_log_range"]),
                                 stream_start_s=-ro.STREAM_START_BEFORE_LED_S, phase_prior=prior_dict,
                                 sigma_log_range=float(m["sigma_log_range"]), dropout=float(m["dropout"]))
        model.load_state_dict(ckpt["state_dict"])
        lift = subj["P1"].lifts[0]
        row = {"model": rr["model"], "patches_in_lift": int(lift.n_patches)}
        for name, dev in (("gpu", gpu), ("cpu", torch.device("cpu"))):
            if dev is None:
                continue
            model.to(dev).eval()
            batch = collate([lift], cue, None, None, model.history, model.patch).to(dev)
            times = []
            with torch.no_grad():
                for i in range(25):
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    model(**model_inputs(model, batch))
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    if i >= 5:
                        times.append(time.perf_counter() - t0)
            row[f"latency_ms_per_step_{name}"] = 1000 * float(np.median(times)) / lift.n_patches
        if gpu is not None:
            model.to(gpu).train()
            aux = {}
            s = fold.train_subjects[0]
            classes = training_aux_classes(cfg["cache_dir"], s, fold)
            lifts = subj[s].lifts[:int(cfg["train"]["batch_lifts"])]
            for l in lifts:
                aux[(s, l.trial_row)] = aux_patch_targets(l, classes)
            cue_s = {k: v for k, v in cue.items()}
            if (s, lifts[0].trial_row) not in cue_s:
                pred = template.predict(subj[s].samples, np.ones(subj[s].samples.sample_idx.size, bool), ctx)
                cue_s |= {(s, l.trial_row): pred[l.sample_pos].astype(np.float32) for l in lifts}
            batch = collate(lifts, cue_s, aux, None, model.history, model.patch).to(gpu)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            with torch.autocast("cuda", torch.bfloat16):
                o = model(**model_inputs(model, batch))
            terms = decoder_loss(o, batch["y"], batch["valid"], batch["aux"], model.gate_penalty(), cfg["loss"])
            terms["loss"].backward()
            torch.cuda.synchronize()
            row["train_step_peak_gpu_mb"] = torch.cuda.max_memory_allocated() / 1e6
            row["gpu"] = torch.cuda.get_device_name(0)
        out.append(row)
        del model
        if gpu is not None:
            torch.cuda.empty_cache()
    return pd.DataFrame(out)


def fmt(v, nd=3):
    return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--measure-efficiency", action="store_true", help="latency and peak memory (needs a free GPU)")
    parser.add_argument("--dtw-downsample", type=int, default=5, help="DTW on every k-th sample (speed)")
    parser.add_argument("--no-flexibility", action="store_true")
    args = parser.parse_args()
    ps, run_rows = collect()
    run_dir = setup_run(OUT, {"script": "summarize_experiment3", "measure_efficiency": args.measure_efficiency,
                              "dtw_downsample": args.dtw_downsample, "runs": [r["run"] for r in run_rows]})
    ps.to_csv(run_dir / "per_subject.csv", index=False)
    table, comps = main_table(ps)
    table.to_csv(run_dir / "main_table.csv", index=False)
    comps.to_csv(run_dir / "comparisons.csv", index=False)
    abl = ablation_table(ps)
    abl.to_csv(run_dir / "ablation.csv", index=False)

    flex = pd.DataFrame()
    if not args.no_flexibility:
        frows = []
        for rr in run_rows:
            t0 = time.time()
            frows += flexibility(Path(rr["run"]), rr["model"], rr["seed"], args.dtw_downsample)
            print(f"flexibility {rr['model']} seed {rr['seed']}: {time.time() - t0:.0f} s", flush=True)
        fps = pd.DataFrame(frows)
        fps.to_csv(run_dir / "flexibility_per_subject.csv", index=False)
        num = [c for c in fps.columns if c not in ("model", "seed", "subject", "feature_source")]
        flex = (fps.groupby(["model", "subject"])[num].mean().groupby("model").mean()
                .reindex([m for m in [*HEADS, *ABLATIONS.values()] if m in set(fps.model)]))
        flex.to_csv(run_dir / "flexibility.csv")

    eff = pd.DataFrame(run_rows).groupby("model").agg(parameters=("parameters", "first"),
                                                       trainable=("trainable", "first"),
                                                       epoch_s_median=("epoch_s_median", "median"),
                                                       wall_min_mean=("wall_min", "mean"))
    eff = eff.reindex([m for m in [*HEADS, *ABLATIONS.values()] if m in eff.index])
    if args.measure_efficiency:
        eff = eff.join(measure_efficiency(run_rows).set_index("model"), how="left")
    eff.to_csv(run_dir / "efficiency.csv")
    refs = references()
    refs.to_csv(run_dir / "references.csv", index=False)
    prior = prior_work()
    prior.to_csv(run_dir / "prior_work.csv", index=False)

    md = ["# Experiment 3: output head (RQ3)", "",
          "Fine-tune, hybrid input, lejepa_guided encoder, LOSO over the 10 main subjects. Per-subject values are "
          "averaged over decoder seeds first; mean ± SD over subjects. `residual_r_matched` is the main trial-specific "
          "metric (SSL-27); `residual_r_specific` is shown next to it and is not compared with the rigid floors.", "",
          "## Main table", "",
          "| model | seeds | r | R² | NRMSE | residual_r_matched | residual_r_specific |", "|---|---|---|---|---|---|---|"]
    for _, r in table.iterrows():
        cell = lambda k: (f"{fmt(r.get(f'{k}_mean'))} ± {fmt(r.get(f'{k}_sd'))}" if np.isfinite(r.get(f"{k}_mean", np.nan))
                          else "–")
        md.append(f"| {r.model} | {r.seeds} | {cell('r')} | {cell('r2')} | {cell('nrmse')} | "
                  f"{cell('residual_r_matched')} | {cell('residual_r_specific')} |")
    md += ["", "## Paired comparisons (Wilcoxon over subjects)", "",
           "| comparison | metric | mean diff | n+ / n | p |", "|---|---|---|---|---|"]
    for _, c in comps.iterrows():
        md.append(f"| {c.comparison} | {c.metric} | {c.mean_diff:+.4f} | {c.n_pos} / {c.n_subjects} | {fmt(c.p_wilcoxon, 4)} |")
    md += ["", "## Ablation (seed 1, paired with the full proposed head seed 1; SSL-33)", "",
           "| ablation | metric | ablation | full | diff | n+ / n | p |", "|---|---|---|---|---|---|---|"]
    for _, a in abl.iterrows():
        md.append(f"| {a.ablation} | {a.metric} | {fmt(a.ablation_mean)} | {fmt(a.full_mean_seed1)} | "
                  f"{a.mean_diff:+.4f} | {a.n_pos} / {a.n_subjects} | {fmt(a.p_wilcoxon, 4)} |")
    if len(flex):
        cols = ["spread_ratio", *[f"feature_r_{k}" for k in FEATURES], "dtw_rmse", "rmse", "timing_share",
                "residual_share"]
        md += ["", "## Flexibility (subject means; prediction features on the whole stream)", "",
               "Spread ratio: 0 rigid, 1 as variable as the targets. template_cue and the head floor are rigid "
               f"(spread 0). DTW on every {args.dtw_downsample}th sample.", "",
               flex[cols].round(3).to_markdown()]
        cond_cols = [c for c in flex.columns if c.startswith("cond_same_sign_")]
        if cond_cols:
            md += ["", "Condition sensitivity: share of subjects whose heaviest − lightest difference has the target's "
                   "sign.", "", flex[cond_cols].round(2).to_markdown()]
    md += ["", "## Efficiency", "", eff.round(3).to_markdown(),
           "" if args.measure_efficiency else "\nLatency and peak GPU memory not measured (run with "
           "`--measure-efficiency` on a free GPU)."]
    md += ["", "## Reference rows (not paired; other decoders, EEG-only input)", "",
           refs.to_markdown(index=False) if len(refs) else "No reference summaries found."]
    md += ["", "## Prior work", "",
           prior.to_markdown(index=False) if len(prior) else
           "Pending: no Experiment 3b runs and no reported prior-work table yet. Re-run this script when they exist."]
    md += ["", "## Limitations", "", *[f"- {l}" for l in LIMITATIONS], ""]
    (run_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(
        {"main_table": table.to_dict(orient="records"), "comparisons": comps.to_dict(orient="records"),
         "ablation": abl.to_dict(orient="records"), "flexibility": flex.reset_index().to_dict(orient="records"),
         "efficiency": eff.reset_index().to_dict(orient="records"), "limitations": LIMITATIONS},
        indent=2, default=float) + "\n", encoding="utf-8")
    print(f"Summary: {run_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
