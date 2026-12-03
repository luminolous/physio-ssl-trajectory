# Protocol check: ESI-GAL, sensor-domain rEEGNet (contributor job 2)

Code: `src/eegtraj/prior/esi_gal_sensor.py` (received 2026-12-03; lags, ICA order, EEG z-score and channel note changed by the repository to follow the paper, SSL-31).
Paper: A. Jain, L. Kumar, "ESI-GAL: EEG source imaging-based trajectory estimation for grasp and lift task", Computers in Biology and Medicine 186 (2025) 109608, journal version as supplied (`docs/prior-work/esi_gal_2025.pdf`, 10 pages). Checked against the paper text, 2026-12-03.

Setting reproduced: inter-subject, sensor domain, rEEGNet. No source imaging, no mLR.

## PROTOCOL values

| Item | Code value | Paper location | Status |
|---|---|---|---|
| Channels | 18: F3, Fz, F4, FC5, FC1, FC2, FC6, C3, Cz, C4, CP5, CP1, CP2, CP6, P7, P3, Pz, P4 | Sec. II-B: "Eighteen EEG sensors around the motor-cortex region"; names not given | **names not stated** (the list equals Jain & Kumar 2023 without O1, Oz, O2; marked `# not stated in paper`, SSL-31) |
| Sampling | 500 Hz in, 100 Hz out | Sec. II-A, II-B | as paper |
| Band-pass | zero-phase Hamming-windowed sinc FIR, 0.1–40 Hz | Sec. II-B | as paper |
| Transition width | 0.1 Hz (16,501 taps) | — | not stated |
| Reference | CAR over 32 channels, before ICA | Sec. II-B | as paper |
| ICA | symmetric FastICA (tanh) per subject, 3–6 components removed by an automatic EOG / EMG score | Sec. II-B: 3–6 components, chosen as projecting mostly over frontal areas | algorithm and selection not stated (contributor deviation 1) |
| ICA vs. downsampling | ICA at 500 Hz, then downsampling | Sec. II-B: ICA, then downsampling | as paper (SSL-31; the contributor ran ICA after downsampling) |
| Kinematics | low-pass 2 Hz (4th-order zero-phase Butterworth), min–max per axis, downsample to 100 Hz | Sec. II-B, Eq. 1 | order and type not stated |
| Windows | 250, 300, 350, 400, 450 ms | Sec. II-E, Table V | as paper |
| Lags | 50 ms | Sec. III-B, Table V (inter-subject) | as paper (SSL-31; the contributor ran the intra-subject grid 50–200 ms) |
| Window position | input = [t − lag − W, t − lag) for target t | Sec. II-E ("EEG data up to 650 ms prior to movement onset") | interpretation, stated by contributor |
| Scored samples | onset to `hand_stop`, stride 1 (10 ms) | Sec. II-E ("from the movement initiation until the participant reinstated the hand to the initial resting position") | stride not stated |
| Folds | 4-fold over 12 subjects, 9 train + validation, 3 test; random assignment, seed 0 | Sec. II-E | assignment not stated |
| EEG normalisation | per-channel z-score with the mean / SD of each recording's own preprocessed signal, in `preprocess`; `Normalizer` is the identity | Eq. 2 | as paper (SSL-31; transductive for the test subject, unlabelled EEG only, like D9; the contributor used training-subject statistics) |
| r | Pearson r over all test samples of a subject (pooled), per axis; mean over subjects | Eq. 3, Sec. III-B (mean over twelve subjects) | pooled vs. per trial not stated |
| Model | Table I: Conv2D (1, 32) 32 linear → BN → DepthwiseConv2D (18, 1) D = 3, max-norm 1 → BN → ELU → AvgPool (1, 2) → Dropout 0.5 → SeparableConv2D (1, 16) 96, zero padding → BN → ELU → AvgPool (1, 4) → Dropout 0.5 → Flatten → Dense 3 linear | Sec. II-D-1, Table I | as paper |
| Conv padding, BN eps / momentum | "same", Keras defaults | — | not stated |
| Training | batch 64, Adam, MSE, max 400 epochs, early stopping patience 5 on validation MSE | Sec. II-E | as paper |
| lr, validation fraction | 1e-3, 10 % of the training subjects' trials | — | not stated |
| Window per axis | Experiment 3b: fixed, 400 ms for x and y, 450 ms for z, one rEEGNet per window (`axis_variants` in `configs/prior/esi_gal_sensor.yaml`); the module's own `run_fold` keeps the validation search | Table V bold entries: best window per axis read from the test results | reported best configuration reproduced; window search not repeated (SSL-32) |
| Training stride | Experiment 3b: training and validation samples every 50 ms (`train_stride: 5`); test samples every 10 ms | — | not stated in paper (SSL-32) |

## Differences from the paper

Fixed by the repository to follow the paper (SSL-31, user decision 2026-12-03): lag 50 ms only (Sec. III-B: "performed for 50 ms time lag and window size up to 450 ms"); z-score per recording with its own statistics (Eq. 2); ICA before downsampling; channel names marked `# not stated in paper`. The contributor demo (`tests/contrib/esi_gal_sensor_demo.py`, kept verbatim) still asserts the 4-lag grid.

Remaining differences:

1. **Channel names** are not in the paper (Jain & Kumar 2023 without the occipital channels).
2. **ICA**: automatic component choice instead of manual (stated by the contributor).
3. **Window per axis**: Experiment 3b uses the paper's reported best windows (x, y 400 ms; z 450 ms) without a search (SSL-32). The authors chose them on their test results for the same 12 subjects; this is not a leak of our test data, but the configuration is not chosen independently of test performance and is labelled "reported best configuration reproduced; window search not repeated".
4. **Folds**: 4-fold with random assignment (paper) vs. LOSO; Experiment 3b runs `loso_all` only for ESI-GAL (SSL-32).
5. **Onset and per-series processing** as for job 1 (SSL-29).

## Causality

The pipeline uses future samples: the 0.1–40 Hz zero-phase FIR (16,501 taps at 500 Hz) spans ±16.5 s around each sample, and ICA and the z-score use the whole recording. The window itself ends 50–200 ms before the target.

## Reported numbers (journal version, Table V, sensor domain, rEEGNet, lag 50 ms)

| Window (ms) | 250 | 300 | 350 | 400 | 450 |
|---|---|---|---|---|---|
| x | 0.745 | 0.744 | 0.749 | **0.753** | 0.748 |
| y | 0.745 | 0.743 | 0.750 | **0.756** | 0.744 |
| z | 0.465 | 0.454 | 0.461 | 0.478 | **0.490** |

Best per axis (chosen on the test results): x 0.753 (400 ms), y 0.756 (400 ms), z 0.490 (450 ms); mean over twelve subjects.
