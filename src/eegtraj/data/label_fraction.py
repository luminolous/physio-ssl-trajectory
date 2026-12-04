"""Label-fraction subsets for Experiment 4 (RQ4, design.md "Experiment 4", SSL-24, SSL-33).

A fraction f keeps, for each training subject and each weight condition, the first ceil(f * n) lifts of one fixed random
permutation of that subject's lifts of that condition (at least one lift). The permutation depends only on the subset
seed, the subject and the condition, so:

- subsets are nested (5 % in 10 % in 25 % in 50 % in 100 %);
- they are stratified by weight condition;
- they are identical for every encoder, setting and decoder seed of the same fraction;
- a subject's subset does not depend on the fold, so it is the same in every fold where the subject trains.

Only training subjects are subset; inner-validation and test subjects keep all their lifts (stated as a limitation).
Every label-derived part of a fold (landmark templates, the template_cue baseline, the phase prior, tau0 / s0 and the
decoder's training lifts) uses the subset (user decision 2026-12-04). EEG normalization statistics are label-free and
keep using the whole recording (D9).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from eegtraj.data.windows import SubjectSamples

FRACTIONS = (0.05, 0.10, 0.25, 0.50, 1.0)
SUBSET_SEED = 0


def label_subset(trials: pd.DataFrame, subject: str, fraction: float, seed: int = SUBSET_SEED,
                 condition_column: str = "weight_g") -> np.ndarray:
    """Boolean mask over the rows of ``trials`` (one subject) of the lifts kept at ``fraction``."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    keep = np.zeros(len(trials), dtype=bool)
    cond = trials[condition_column].to_numpy()
    for c in np.unique(cond):
        rows = np.flatnonzero(cond == c)
        rng = np.random.default_rng([seed, int(subject[1:]), int(c)])
        order = rows[rng.permutation(rows.size)]
        n = max(1, int(np.ceil(fraction * rows.size - 1e-9)))
        keep[order[:n]] = True
    return keep


def label_view(s: SubjectSamples, keep: np.ndarray) -> SubjectSamples:
    """``s`` restricted to the lifts in ``keep`` (trials table, scored samples and trial rows renumbered). EEG and
    target arrays are shared, so trial offsets stay valid."""
    if keep.shape != (len(s.trials),):
        raise ValueError("keep must have one entry per trial")
    new_row = np.cumsum(keep) - 1
    m = keep[s.trial_row]
    return replace(s, trials=s.trials[keep].reset_index(drop=True), sample_idx=s.sample_idx[m],
                   trial_row=new_row[s.trial_row[m]].astype(s.trial_row.dtype))
