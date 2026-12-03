# Protocol check: ESI-GAL, sensor-domain rEEGNet (contributor job 2)

Code: `src/eegtraj/prior/esi_gal_sensor.py` (received 2026-12-03, unchanged).
Paper: A. Jain, L. Kumar, "ESI-GAL: EEG source imaging-based trajectory estimation for grasp and lift task", Computers in Biology and Medicine 186 (2025) 109608, journal version as supplied (`docs/prior-work/esi_gal_2025.pdf`, 10 pages). Checked against the paper text, 2026-12-03.

Setting reproduced: inter-subject, sensor domain, rEEGNet. No source imaging, no mLR.

## PROTOCOL values

| Item | Code value | Paper location | Status |
|---|---|---|---|
| Channels | 18: F3, Fz, F4, FC5, FC1, FC2, FC6, C3, Cz, C4, CP5, CP1, CP2, CP6, P7, P3, Pz, P4 | Sec. II-B: "Eighteen EEG sensors around the motor-cortex region"; names not given | **names not stated** (code comment says "paper"; the list equals Jain & Kumar 2023 without O1, Oz, O2) |
| Sampling | 500 Hz in, 100 Hz out | Sec. II-A, II-B | as paper |
| Band-pass | zero-phase Hamming-windowed sinc FIR, 0.1–40 Hz | Sec. II-B | as paper |
| Transition width | 0.1 Hz (16,501 taps) | — | not stated |
| Reference | CAR over 32 channels, before ICA | Sec. II-B | as paper |
| ICA | symmetric FastICA (tanh) per subject, 3–6 components removed by an automatic EOG / EMG score | Sec. II-B: 3–6 components, chosen as projecting mostly over frontal areas | algorithm and selection not stated (contributor deviation 1) |
| ICA vs. downsampling | ICA after downsampling | Sec. II-B: ICA, then downsampling | **difference** (stated by contributor) |
| Kinematics | low-pass 2 Hz (4th-order zero-phase Butterworth), min–max per axis, downsample to 100 Hz | Sec. II-B, Eq. 1 | order and type not stated |
| Windows | 250, 300, 350, 400, 450 ms | Sec. II-E, Table V | as paper |
| Lags | 50, 100, 150, 200 ms | Sec. II-E (all settings); Table IV (intra-subject) | **inter-subject uses 50 ms only** (Sec. III-B, Table V) |
| Window position | input = [t − lag − W, t − lag) for target t | Sec. II-E ("EEG data up to 650 ms prior to movement onset") | interpretation, stated by contributor |
| Scored samples | onset to `hand_stop`, stride 1 (10 ms) | Sec. II-E ("from the movement initiation until the participant reinstated the hand to the initial resting position") | stride not stated |
| Folds | 4-fold over 12 subjects, 9 train + validation, 3 test; random assignment, seed 0 | Sec. II-E | assignment not stated |
| EEG normalisation | per-channel z-score with mean / SD from the training samples of the training subjects, applied to the test subjects | Eq. 2: per-channel z-score of each signal | **difference** (paper normalises each signal with its own statistics) |
| r | Pearson r over all test samples of a subject (pooled), per axis; mean over subjects | Eq. 3, Sec. III-B (mean over twelve subjects) | pooled vs. per trial not stated |
| Model | Table I: Conv2D (1, 32) 32 linear → BN → DepthwiseConv2D (18, 1) D = 3, max-norm 1 → BN → ELU → AvgPool (1, 2) → Dropout 0.5 → SeparableConv2D (1, 16) 96, zero padding → BN → ELU → AvgPool (1, 4) → Dropout 0.5 → Flatten → Dense 3 linear | Sec. II-D-1, Table I | as paper |
| Conv padding, BN eps / momentum | "same", Keras defaults | — | not stated |
| Training | batch 64, Adam, MSE, max 400 epochs, early stopping patience 5 on validation MSE | Sec. II-E | as paper |
| lr, validation fraction | 1e-3, 10 % of the training subjects' trials | — | not stated |
| Window per axis | one rEEGNet per window (3 outputs); per axis the window with the best validation r on the training subjects | Table V bold entries: best window per axis read from the test results | **difference by design** (no-leak rule) |

## Differences from the paper

1. **Inter-subject lags**: the journal's inter-subject analysis uses only the 50 ms lag (Sec. III-B: "performed for 50 ms time lag and window size up to 450 ms"; Table V). The code runs all four lags. The 50 ms group is the one to compare; the others are extra and cost 3 × more compute.
2. **EEG normalisation**: the paper z-scores each channel with the statistics of that signal (each subject's own recording, Eq. 2, transductive like protocol D9); the code uses training-subject statistics for every subject. Not marked in the code.
3. **Channel names** are not in the paper. The code's list is a plausible choice (Jain & Kumar 2023 without the occipital channels) and should carry `# not stated in paper`.
4. **ICA**: automatic component choice instead of manual; ICA after downsampling (stated by the contributor).
5. **Window per axis** chosen on validation, not on the test results (stated by the contributor; required by the no-leakage rule).
6. **Folds**: 4-fold with random assignment (paper) vs. the repository LOSO (runner `folds`); the choice for Experiment 3b is a [DECISION].
7. **Onset and per-series processing** as for job 1 (SSL-29).

## Causality

The pipeline uses future samples: the 0.1–40 Hz zero-phase FIR (16,501 taps at 500 Hz) spans ±16.5 s around each sample, and ICA is fitted on the subject's whole recording. The window itself ends 50–200 ms before the target.

## Reported numbers (journal version, Table V, sensor domain, rEEGNet, lag 50 ms)

| Window (ms) | 250 | 300 | 350 | 400 | 450 |
|---|---|---|---|---|---|
| x | 0.745 | 0.744 | 0.749 | **0.753** | 0.748 |
| y | 0.745 | 0.743 | 0.750 | **0.756** | 0.744 |
| z | 0.465 | 0.454 | 0.461 | 0.478 | **0.490** |

Best per axis (chosen on the test results): x 0.753 (400 ms), y 0.756 (400 ms), z 0.490 (450 ms); mean over twelve subjects.
