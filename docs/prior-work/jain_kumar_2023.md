# Protocol check: Jain & Kumar 2023 (contributor job 1)

Code: `src/eegtraj/prior/jain_kumar_2023.py` (received 2026-12-03; docstrings translated to English, SSL-29; ICA added by the repository, SSL-31).
Paper: A. Jain, L. Kumar, "Subject-independent trajectory prediction using pre-movement EEG during grasp and lift task", Biomedical Signal Processing and Control 86 (2023) 105160, journal version (`docs/prior-work/jain_kumar_2023.pdf`, 9 pages). Checked against the paper text, 2026-12-03.

Setting reproduced: inter-subject LOSO, CNN-LSTM and mLR, band FB1, EEG window −350 to 0 ms (Table 5).

## PROTOCOL values

| Item | Code value | Paper location | Status |
|---|---|---|---|
| Channels | 21: F3, Fz, F4, FC5, FC1, FC2, FC6, C3, Cz, C4, CP5, CP1, CP2, CP6, P7, P3, Pz, P4, O1, Oz, O2 | Sec. 2.2 | as paper |
| Re-reference | average of all 32, before channel selection | Sec. 2.2 (average re-referencing; order vs. selection not stated) | order not stated |
| Band-pass | FIR 0.1–40 Hz, zero phase | Sec. 2.2 ("FIR filter") | as paper |
| Band-pass window / transition | Hamming, 0.1 Hz (16,501 taps at 500 Hz) | — | not stated |
| ICA | automatic symmetric FastICA per recording, 3–6 EOG / EMG-like components removed (`esi_gal_sensor.ica_remove_artifacts`), after the average reference, before downsampling | Sec. 2.2 (ICA removes eye and muscle artifacts) | algorithm and component choice not stated (added by the repository, SSL-31; the contributor skipped ICA) |
| Sampling rate | 100 Hz | Sec. 2.2 | as paper |
| Band | FB1, 0.5–3 Hz | Sec. 3.1; FB1 kept for later analyses, Sec. 4.1.1 | as paper |
| FB1 filter | 4th-order Hamming FIR, zero phase by `filtfilt` | Sec. 3.1 ("zero-phased 4th order Hamming-windowed FIR") | order as paper; `filtfilt` not stated |
| EEG z-score | per channel, statistics of the subject's own recording, after FB1 | Eq. 1, Sec. 2.2 | order after FB1 not stated |
| Kinematics low-pass | 2 Hz, zero-phase FIR, 1,651 taps | Sec. 2.2 (2 Hz) | filter type and length not stated |
| Kinematics scaling | min–max to [0, 1] per axis, then down-sampled to 100 Hz | Eq. 2, Sec. 2.2 | scope of min / max not stated |
| Window | 350 ms ending at the target sample (lag 0) | Table 5 ("−350 to 0"), Sec. 4.2 | as paper |
| Scored samples | every 10 ms from movement onset to `hand_stop`, inclusive | Sec. 3.2 ("from the hand movement-onset until the participant put the hand back to its resting position") | mapping to `hand_stop` and inclusive end not stated |
| Onset | the `onset` key the runner passes | Sec. 3.2: onset "provided in the database" | **difference** (repository kinematic onset, SSL-29) |
| r | Pearson r over all test samples of a subject (pooled), per axis; mean over axes and over test subjects | Eq. 6 (over T samples), Sec. 4.2 | pooled vs. per trial not stated; per-trial variant in `score_per_trial` |
| Model | BN → Conv1D 256 k7 same ReLU → MaxPool 5 → Dropout 0.25 → Conv1D 128 k5 same ReLU → MaxPool 3 → LSTM 128 ReLU → Dense 128 ReLU → Dense 3 ReLU | Sec. 3.5, Table 2 | as paper |
| BN eps / momentum, initialisation | Keras defaults | — | not stated |
| Training | Adam, MSE, early stopping patience 5 on validation | Sec. 3.6 | as paper |
| lr, batch, max epochs | 1e-3, 256, 100 | — | not stated |
| Validation | 30 random trials per training subject, rest for training | Sec. 3.6 (264 + 30 trials per subject) | trial choice not stated |
| LOSO training subjects | set by the runner (`folds`) | Sec. 3.6: 11 subjects | see difference 5 |
| mLR | OLS from all lags and channels (735 features) with intercept, fitted on training + validation | Eq. 3–5, Sec. 3.3 | data used for the fit not stated |

## Differences from the paper

1. **ICA**: the contributor skipped it. Added by the repository (SSL-31) with the automatic step of the ESI-GAL module (same authors, same description), in the paper's order. Manual EEGLAB selection is replaced by an automatic score. `PROTOCOL["preprocess"]["ica"] = "skipped"` gives the contributor version.
2. **Onset**: the paper uses the onset given in the dataset (`tHandStart`); the runner passes the kinematic onset (protocol D2, SSL-29). They differ by more than 0.3 s in 3.2 % of lifts.
3. **Per-series processing** (SSL-29): z-score and kinematic min–max are computed per HS series instead of per subject recording.
4. **FB1 by `filtfilt`**: a forward-backward pass squares the 5-tap magnitude response; EEGLAB's zero-phase FIR is one pass with delay compensation. Which one the paper used is not stated.
5. **Training subjects**: the paper trains each LOSO fold on the other 11 subjects (`folds: loso_all`); the main protocol uses 9 (`loso_main`, screening subjects unused). Experiment 3b runs both (SSL-30).

## Causality

The pipeline uses future samples: the 0.1–40 Hz zero-phase FIR (16,501 taps) spans ±16.5 s around each sample, FB1 `filtfilt` adds more, and the z-score uses the whole recording. The window ends at the target sample (lag 0), so for every target after the first, "pre-movement" does not hold (Sec. 3.2). Every reproduced number is reported with this note.

## Reported numbers (journal version)

- Sec. 4.2 text and the Table 5 "Average" column give CNN-LSTM, −350 to 0 ms: x 0.690, y 0.728, z 0.462. In Table 5 the "Average" column equals the S12 column in every row (checked on all 15 rows).
- Mean of the 12 subject columns of Table 5, CNN-LSTM, −350 to 0 ms: x 0.760, y 0.778, z 0.481 (mean 0.673); mLR: x 0.226, y 0.224, z 0.225. Over the 10 main subjects (without S03, S06): CNN-LSTM x 0.757, y 0.775, z 0.464.
- These go to the prior-work table (Job 4) with this note.
