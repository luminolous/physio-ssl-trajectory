# Experiment 3: output head (RQ3)

Fine-tune, hybrid input, lejepa_guided encoder, LOSO over the 10 main subjects. Per-subject values are averaged over decoder seeds first; mean ± SD over subjects. `residual_r_matched` is the main trial-specific metric (SSL-27); `residual_r_specific` is shown next to it and is not compared with the rigid floors.

## Main table

| model | seeds | r | R² | NRMSE | residual_r_matched | residual_r_specific |
|---|---|---|---|---|---|---|
| template_cue | - | 0.803 ± 0.100 | 0.524 ± 0.162 | 0.216 ± 0.033 | 0.000 ± 0.000 | – |
| head floor (cue_phi) | - | 0.804 ± 0.096 | 0.528 ± 0.157 | 0.216 ± 0.032 | 0.000 ± 0.000 | – |
| direct | 1 2 3 | 0.538 ± 0.153 | 0.123 ± 0.192 | 0.300 ± 0.033 | 0.086 ± 0.073 | 0.117 ± 0.063 |
| residual | 1 2 3 | 0.810 ± 0.086 | 0.519 ± 0.145 | 0.216 ± 0.031 | 0.119 ± 0.049 | 0.144 ± 0.038 |
| global_warp | 1 2 3 | 0.813 ± 0.063 | 0.506 ± 0.124 | 0.219 ± 0.026 | 0.144 ± 0.068 | 0.162 ± 0.061 |
| proposed | 1 2 3 | 0.815 ± 0.059 | 0.520 ± 0.118 | 0.216 ± 0.026 | 0.129 ± 0.065 | 0.149 ± 0.060 |

## Paired comparisons (Wilcoxon over subjects)

| comparison | metric | mean diff | n+ / n | p |
|---|---|---|---|---|
| direct - template_cue | r | -0.2651 | 1 / 10 | 0.0039 |
| direct - template_cue | r2 | -0.4016 | 1 / 10 | 0.0039 |
| direct - template_cue | nrmse | +0.0833 | 10 / 10 | 0.0020 |
| direct - template_cue | residual_r_matched | +0.0862 | 10 / 10 | 0.0020 |
| direct - head floor | r | -0.2663 | 1 / 10 | 0.0039 |
| direct - head floor | r2 | -0.4056 | 1 / 10 | 0.0039 |
| direct - head floor | nrmse | +0.0835 | 10 / 10 | 0.0020 |
| direct - head floor | residual_r_matched | +0.0862 | 10 / 10 | 0.0020 |
| direct - proposed | r | -0.2778 | 1 / 10 | 0.0039 |
| direct - proposed | r2 | -0.3972 | 0 / 10 | 0.0020 |
| direct - proposed | nrmse | +0.0835 | 10 / 10 | 0.0020 |
| direct - proposed | residual_r_matched | -0.0427 | 2 / 10 | 0.0137 |
| direct - proposed | residual_r_specific | -0.0318 | 2 / 10 | 0.0645 |
| residual - template_cue | r | +0.0077 | 6 / 10 | 0.3750 |
| residual - template_cue | r2 | -0.0054 | 5 / 10 | 0.7695 |
| residual - template_cue | nrmse | -0.0001 | 4 / 10 | 1.0000 |
| residual - template_cue | residual_r_matched | +0.1194 | 10 / 10 | 0.0020 |
| residual - head floor | r | +0.0064 | 7 / 10 | 0.1602 |
| residual - head floor | r2 | -0.0094 | 4 / 10 | 0.6250 |
| residual - head floor | nrmse | +0.0002 | 6 / 10 | 0.8457 |
| residual - head floor | residual_r_matched | +0.1194 | 10 / 10 | 0.0020 |
| residual - proposed | r | -0.0050 | 5 / 10 | 0.8457 |
| residual - proposed | r2 | -0.0010 | 6 / 10 | 0.7695 |
| residual - proposed | nrmse | +0.0001 | 5 / 10 | 0.6250 |
| residual - proposed | residual_r_matched | -0.0095 | 6 / 10 | 0.8457 |
| residual - proposed | residual_r_specific | -0.0052 | 5 / 10 | 0.8457 |
| global_warp - template_cue | r | +0.0105 | 5 / 10 | 0.8457 |
| global_warp - template_cue | r2 | -0.0184 | 4 / 10 | 0.4922 |
| global_warp - template_cue | nrmse | +0.0026 | 6 / 10 | 0.4316 |
| global_warp - template_cue | residual_r_matched | +0.1438 | 10 / 10 | 0.0020 |
| global_warp - head floor | r | +0.0093 | 5 / 10 | 0.9219 |
| global_warp - head floor | r2 | -0.0224 | 4 / 10 | 0.3223 |
| global_warp - head floor | nrmse | +0.0029 | 6 / 10 | 0.5566 |
| global_warp - head floor | residual_r_matched | +0.1438 | 10 / 10 | 0.0020 |
| global_warp - proposed | r | -0.0022 | 5 / 10 | 0.7695 |
| global_warp - proposed | r2 | -0.0140 | 3 / 10 | 0.1309 |
| global_warp - proposed | nrmse | +0.0028 | 7 / 10 | 0.1934 |
| global_warp - proposed | residual_r_matched | +0.0149 | 7 / 10 | 0.1602 |
| global_warp - proposed | residual_r_specific | +0.0136 | 5 / 10 | 0.3750 |
| proposed - template_cue | r | +0.0127 | 3 / 10 | 0.9219 |
| proposed - template_cue | r2 | -0.0044 | 3 / 10 | 0.4316 |
| proposed - template_cue | nrmse | -0.0002 | 7 / 10 | 0.6953 |
| proposed - template_cue | residual_r_matched | +0.1289 | 10 / 10 | 0.0020 |
| proposed - head floor | r | +0.0114 | 3 / 10 | 0.9219 |
| proposed - head floor | r2 | -0.0084 | 3 / 10 | 0.4316 |
| proposed - head floor | nrmse | +0.0001 | 7 / 10 | 0.6250 |
| proposed - head floor | residual_r_matched | +0.1289 | 10 / 10 | 0.0020 |

## Ablation (seed 1, paired with the full proposed head seed 1; SSL-33)

| ablation | metric | ablation | full | diff | n+ / n | p |
|---|---|---|---|---|---|---|
| no phase uncertainty | r | 0.754 | 0.812 | -0.0575 | 0 / 10 | 0.0020 |
| no phase uncertainty | r2 | 0.326 | 0.515 | -0.1887 | 0 / 10 | 0.0020 |
| no phase uncertainty | nrmse | 0.252 | 0.217 | +0.0352 | 10 / 10 | 0.0020 |
| no phase uncertainty | residual_r_matched | 0.048 | 0.130 | -0.0816 | 0 / 10 | 0.0020 |
| no phase uncertainty | residual_r_specific | 0.053 | 0.146 | -0.0937 | 0 / 10 | 0.0020 |
| no auxiliary head | r | 0.813 | 0.812 | +0.0018 | 6 / 10 | 0.6250 |
| no auxiliary head | r2 | 0.515 | 0.515 | +0.0001 | 4 / 10 | 0.6250 |
| no auxiliary head | nrmse | 0.217 | 0.217 | -0.0000 | 5 / 10 | 0.9219 |
| no auxiliary head | residual_r_matched | 0.122 | 0.130 | -0.0073 | 4 / 10 | 0.4316 |
| no auxiliary head | residual_r_specific | 0.139 | 0.146 | -0.0074 | 5 / 10 | 0.8457 |
| single template | r | 0.815 | 0.812 | +0.0035 | 7 / 10 | 0.1309 |
| single template | r2 | 0.520 | 0.515 | +0.0054 | 6 / 10 | 0.4922 |
| single template | nrmse | 0.216 | 0.217 | -0.0014 | 4 / 10 | 0.4922 |
| single template | residual_r_matched | 0.129 | 0.130 | -0.0010 | 6 / 10 | 0.9219 |
| single template | residual_r_specific | 0.146 | 0.146 | +0.0001 | 5 / 10 | 0.9219 |

## Flexibility (subject means; prediction features on the whole stream)

Spread ratio: 0 rigid, 1 as variable as the targets. template_cue and the head floor are rigid (spread 0). DTW on every 5th sample.

| model                |   spread_ratio |   feature_r_peak_height |   feature_r_reach_distance |   feature_r_duration |   feature_r_peak_speed |   feature_r_onset_time |   dtw_rmse |   rmse |   timing_share |   residual_share |
|:---------------------|---------------:|------------------------:|---------------------------:|---------------------:|-----------------------:|-----------------------:|-----------:|-------:|---------------:|-----------------:|
| direct               |          2.892 |                  -0.023 |                     -0.035 |               -0.055 |                 -0.01  |                 -0.056 |      5.815 |  8.354 |          0.301 |          nan     |
| residual             |          0.706 |                   0.003 |                     -0.08  |                0.044 |                 -0.108 |                 -0.026 |      4.128 |  5.689 |          0.267 |            0.037 |
| global_warp          |          0.67  |                  -0.01  |                     -0.056 |                0.026 |                  0.041 |                  0.018 |      3.895 |  5.718 |          0.315 |            0.002 |
| proposed             |          0.655 |                   0.015 |                     -0.043 |               -0.004 |                  0.06  |                  0.018 |      3.925 |  5.68  |          0.306 |            0.004 |
| no phase uncertainty |          0.733 |                  -0.001 |                     -0.009 |                0.08  |                 -0.037 |                  0.092 |      3.918 |  6.728 |          0.407 |            0.02  |
| no auxiliary head    |          0.643 |                   0.014 |                     -0.06  |                0.02  |                  0.035 |                  0.01  |      3.948 |  5.691 |          0.304 |            0.003 |
| single template      |          0.622 |                  -0.003 |                     -0.04  |                0.018 |                  0.063 |                  0.012 |      3.9   |  5.636 |          0.304 |            0.004 |

Condition sensitivity: share of subjects whose heaviest − lightest difference has the target's sign.

| model                |   cond_same_sign_duration |   cond_same_sign_peak_height |
|:---------------------|--------------------------:|-----------------------------:|
| direct               |                      0.2  |                         0.7  |
| residual             |                      0.63 |                         0.57 |
| global_warp          |                      0.63 |                         0.77 |
| proposed             |                      0.53 |                         0.7  |
| no phase uncertainty |                      0.8  |                         0.5  |
| no auxiliary head    |                      0.7  |                         0.5  |
| single template      |                      0.6  |                         0.6  |

## Efficiency

| model                |   parameters |   trainable |   epoch_s_median |   wall_min_mean |   patches_in_lift |   latency_ms_per_step_gpu |   latency_ms_per_step_cpu |   train_step_peak_gpu_mb | gpu                                |
|:---------------------|-------------:|------------:|-----------------:|----------------:|------------------:|--------------------------:|--------------------------:|-------------------------:|:-----------------------------------|
| direct               |       583963 |      583963 |            12.8  |          58.437 |                38 |                     0.074 |                     0.214 |                  662.167 | NVIDIA GeForce RTX 4050 Laptop GPU |
| residual             |       583963 |      583963 |            12.9  |          51.513 |                38 |                     0.139 |                     0.273 |                  662.346 | NVIDIA GeForce RTX 4050 Laptop GPU |
| global_warp          |       585124 |      585124 |            14.7  |          58.037 |                38 |                     0.281 |                     0.43  |                  662.941 | NVIDIA GeForce RTX 4050 Laptop GPU |
| proposed             |       584995 |      584995 |            14.4  |          57.69  |                38 |                     0.255 |                     0.304 |                  662.952 | NVIDIA GeForce RTX 4050 Laptop GPU |
| no phase uncertainty |       584866 |      584866 |            14.45 |          65.045 |               nan |                   nan     |                   nan     |                  nan     | nan                                |
| no auxiliary head    |       584995 |      584995 |            14.55 |          55.348 |               nan |                   nan     |                   nan     |                  nan     | nan                                |
| single template      |       584737 |      584737 |            14.2  |          53.033 |               nan |                   nan     |                   nan     |                  nan     | nan                                |


## Reference rows (not paired; other decoders, EEG-only input)

| model           |   history_s | input       | seeds   | training                                        |   r_mean |   r_sd |   r2_mean |   nrmse_mean | source                                        |
|:----------------|------------:|:------------|:--------|:------------------------------------------------|---------:|-------:|----------:|-------------:|:----------------------------------------------|
| ridge (25 lags) |         0.5 | EEG (32 ch) | 1       | data-baselines protocol (lr grid / closed form) |    0.331 |  0.068 |    -0.002 |        0.33  | output/data-baselines/summary/models.md       |
| EEGNet          |         0.5 | EEG (32 ch) | 3       | data-baselines protocol (lr grid / closed form) |    0.449 |  0.075 |     0.021 |        0.323 | output/data-baselines/summary/models.md       |
| ShallowConvNet  |         0.5 | EEG (32 ch) | 3       | data-baselines protocol (lr grid / closed form) |    0.454 |  0.062 |     0.002 |        0.327 | output/data-baselines/summary/models.md       |
| CNN-LSTM        |         0.5 | EEG (32 ch) | 3       | data-baselines protocol (lr grid / closed form) |    0.499 |  0.091 |     0.039 |        0.317 | output/data-baselines/summary/models.md       |
| EEGNet          |         2   | EEG (32 ch) | 1 2 3   | history ablation, fixed lr 1e-3, wd 0.01        |    0.576 |  0.102 |     0.004 |        0.319 | output/diagnostics/history/summary/summary.md |
| CNN-LSTM        |         2   | EEG (32 ch) | 1 2 3   | history ablation, fixed lr 1e-3, wd 0.01        |    0.588 |  0.153 |     0.075 |        0.3   | output/diagnostics/history/summary/summary.md |

## Prior work

Pending: no Experiment 3b runs and no reported prior-work table yet. Re-run this script when they exist.

## Limitations

- Ablation rows use 1 decoder seed (SSL-33): their paired differences cover subject variation only, not seed variation.
- Experiment 3b uses 1 seed; Jain & Kumar 2023 only with `loso_all` (12 subjects); ESI-GAL only with `loso_all`, the paper's reported best window per axis (window search not repeated) and training samples every 50 ms (SSL-32, SSL-33).
- External encoder (LaBraM): frozen pretrained and frozen random-init with 3 seeds, fine-tune pretrained with 1 seed, fine-tune random-init not run, so LaBraM fine-tune has no paired random-weight control (SSL-33).
- Experiment 4: two encoders (scratch, lejepa_guided), hybrid input and fine-tune only (SSL-33).
- One pretraining run per encoder variant; decoder seeds only cover decoder variation.
- EEG statistics per subject from its own unlabelled recording (transductive, D9).
- Reference rows (data-baselines, history ablation) use other decoders, inputs (EEG only) and training rules; they are not paired comparisons.
