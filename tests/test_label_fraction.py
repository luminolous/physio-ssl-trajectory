"""Experiment 4 label-fraction subsets (eegtraj.data.label_fraction): nested, stratified, fixed, training-only views."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from eegtraj.data.label_fraction import FRACTIONS, label_subset, label_view
from eegtraj.models.decoder_runner import cue_phase_params
from eegtraj.models.landmark_template import fit_landmark_templates
from tests.test_landmark_template import fake_subject


def trials(n: int = 294, subject: str = "P4") -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({"subject": subject, "weight_g": rng.choice([165, 330, 660], size=n)})


def test_subsets_are_nested_stratified_and_fixed():
    tr = trials()
    masks = [label_subset(tr, "P4", f) for f in FRACTIONS]
    for small, big in zip(masks[:-1], masks[1:]):
        assert not np.any(small & ~big)  # nested
    assert masks[-1].all()
    for f, m in zip(FRACTIONS, masks):
        for c in (165, 330, 660):
            n_c = int((tr.weight_g == c).sum())
            assert int(m[tr.weight_g.to_numpy() == c].sum()) == max(1, int(np.ceil(f * n_c - 1e-9)))  # stratified
    assert np.array_equal(label_subset(tr, "P4", 0.1), masks[1])  # same subset on every call (encoder, seed, fold)
    assert not np.array_equal(label_subset(tr, "P5", 0.1), masks[1])  # differs between subjects
    assert not np.array_equal(label_subset(tr, "P4", 0.1, seed=1), masks[1])
    with pytest.raises(ValueError):
        label_subset(tr, "P4", 0.0)


def realistic(name: str, n: int, seed: int):
    s = fake_subject(name, n, 10.0, np.random.default_rng(seed))
    rows = np.repeat(np.arange(n), 800).astype(np.int32)  # every sample belongs to its own lift
    return replace(s, trial_row=rows)


def test_label_view_keeps_only_the_subset_and_renumbers_rows():
    s = realistic("P2", 12, 1)
    keep = label_subset(s.trials, "P2", 0.25)
    v = label_view(s, keep)
    assert len(v.trials) == keep.sum() and v.trials.lift.tolist() == s.trials.lift[keep].tolist()
    assert set(np.unique(v.trial_row)) == set(range(int(keep.sum())))
    kept_rows = np.flatnonzero(keep)
    np.testing.assert_array_equal(v.sample_idx, s.sample_idx[np.isin(s.trial_row, kept_rows)])
    np.testing.assert_array_equal(kept_rows[v.trial_row], s.trial_row[np.isin(s.trial_row, kept_rows)])


def test_label_derived_fits_see_only_the_subset():
    """Templates and tau0 / s0 fitted on the views equal fits on subjects that only have the kept lifts;
    a test subject passed alongside is ignored."""
    a, b, test = realistic("P1", 12, 1), realistic("P2", 12, 2), realistic("P3", 12, 3)
    views = [label_view(s, label_subset(s.trials, s.subject, 0.5)) for s in (a, b)]
    tmpl = fit_landmark_templates([*views, test], ("P1", "P2"), n_grid=101)
    assert sum(tmpl.counts.values()) == sum(len(v.trials) for v in views) < 24
    altered = replace(test, target=test.target * 0 + 99.0)
    again = fit_landmark_templates([*views, altered], ("P1", "P2"), n_grid=101)
    np.testing.assert_array_equal(tmpl.values, again.values)
    kept = pd.concat([s.trials[label_subset(s.trials, s.subject, 0.5)] for s in (a, b)])
    assert cue_phase_params(views) == cue_phase_params([replace(a, trials=kept)])  # tau0 / s0 from kept lifts only
