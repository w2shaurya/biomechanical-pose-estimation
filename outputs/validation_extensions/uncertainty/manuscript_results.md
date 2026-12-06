# Session C: uncertainty, holdout and descriptive sensitivities

All primary validation remains raw. Offset and linear models are an explicitly authorized standalone secondary LOSO transfer experiment. Geometric hip proxies are not anatomical joint-coordinate-system hip angles. Depth has normalized-length units; other outcomes are degrees.

The frozen cohort has nine adults, 42 pairs, 22,860 frames and 131 repetition-view windows. Session A remains blocked: all_three_subject2_views_verified=true, all_45_pairs_cycle_identity_verified=false, corrected_45_manifest=null. The root failure is Subject 7 Cam2 Cycle 3 (0.3600000000000021 s); its five-view gate propagates to all Subject 7 views.

Camera-balanced estimators average participants within each camera and then the five camera means; RMSE is a mean of trial RMSEs. Bootstrap resamples whole participants (seed 20261203; B=10,000). Bounds are BCa unless marked † for an explicitly recorded percentile fallback. Exact sign-flip tests use the paired mean, not the plotted median. Absolute errors receive CIs without a null-zero hypothesis test. Small convenience-sample bounds and p-values are descriptive; they do not establish population or causal significance.

## Baseline parity

```json
{
  "passed": true,
  "atol": 1e-12,
  "rtol": 0,
  "laboratory_trial_max_delta": 1.4210854715202004e-14,
  "laboratory_camera_balanced_max_delta": 7.105427357601002e-15,
  "laboratory_view_max_delta": 7.105427357601002e-15,
  "field_summary_max_delta": 0.0,
  "field_publication_scalar_max_delta": 0.0,
  "field_scalar_comparisons": 5292,
  "field_summaries": 192,
  "pairs": 42,
  "participants": 9,
  "frames": 22860,
  "repetition_view_windows": 131
}
```

## Laboratory camera-balanced estimates and participant-clustered 95% CIs

| Outcome | Method | MAE [95% CI] | RMSE [95% CI] | Bias [95% CI] |
|---|---|---|---|---|
| left_hip | image_2d_plane | 21.4676 [20.3093, 22.2787] | 24.5504 [23.4094, 25.5529] | -21.1435 [-22.1069, -19.855] |
| left_hip | image_3d_scaled | 25.5449 [21.4514, 27.4765] | 28.7595 [24.2151, 30.7907] | 21.8545 [17.3538, 23.9394] |
| left_hip | world_3d_metric | 8.30454 [6.81235, 9.81142] | 9.7933 [8.25254, 11.4954] | -6.41307 [-8.42924, -4.50128] |
| left_knee | image_2d_plane | 18.3284 [17.1523, 19.6231] | 21.2526 [20.3222, 22.4794] | 17.8032 [16.2036, 19.2788] |
| left_knee | image_3d_scaled | 30.3791 [26.8932, 33.3485] | 32.9389 [29.2889, 35.7993] | -26.9609 [-30.381, -23.1365] |
| left_knee | world_3d_metric | 8.99958 [8.33789, 9.73503] | 10.6432 [9.87234, 11.5336] | 1.00226 [-1.05915, 3.28161] |
| right_hip | image_2d_plane | 21.7145 [20.7457, 22.7406] | 25.293 [24.3997, 26.2097] | -21.4099 [-22.4838, -20.0113] |
| right_hip | image_3d_scaled | 24.7351 [20.4093, 26.5553] | 27.928 [23.1898, 29.7876] | 23.1392 [17.9842, 25.0629] |
| right_hip | world_3d_metric | 11.5929 [10.6676, 12.9446] | 12.9596 [12.1316, 14.3277] | -9.64504 [-11.2553, -8.2817] |
| right_knee | image_2d_plane | 17.8242 [16.5744, 19.1868] | 20.8622 [19.7941, 21.9856] | 17.3497 [15.941, 18.7727] |
| right_knee | image_3d_scaled | 33.9579 [30.8244, 37.8279] | 36.3889 [33.0843, 39.8553] | -32.5786 [-37.0238, -29.4033] |
| right_knee | world_3d_metric | 7.43633 [6.87969, 8.19674] | 8.85901 [8.24297, 9.66539] | -2.00788 [-3.89514, -0.41152] |
| squat_depth | image_3d_scaled | 0.0478407 [0.0419955, 0.0550353] | 0.0485883 [0.0428319, 0.0556073] | -0.0466337 [-0.0539736, -0.0386093] |
| trunk_inclination | original_2d_vs_3d | 8.26695 [7.47884, 9.72188] | 10.0217 [9.21513, 11.4745] | -7.46758 [-8.88703, -6.56352] |
| trunk_inclination | orthographic_camera_plane | 2.33568 [1.90451, 3.20875] | 2.87094 [2.34268, 3.92804] | 0.182194 [-0.821122, 1.13057] |

## Principal 0° minus oblique MAE contrasts

| Outcome | Method | View | Mean [95% CI] | Median [95% CI] | n | Exact sign-flip p | Exact Wilcoxon p |
|---|---|---|---|---|---|---|---|
| left_hip | image_2d_plane | -70 | 27.6874 [26.0265, 29.6739] | 28.6395 [25.0228, 30.6649] | 9 | 0.00390625 | 0.00390625 |
| left_hip | image_2d_plane | 70 | 22.9327 [19.624, 27.3667] | 22.532 [18.0636, 26.0456] | 8 | 0.0078125 | 0.0078125 |
| left_hip | image_3d_scaled | -70 | 13.5633 [1.95274, 17.7045] | 16.7768 [10.3774, 20.3027] | 9 | 0.0117188 | 0.0117188 |
| left_hip | image_3d_scaled | 70 | 1.41943 [-2.98088, 4.11539] | 2.50035 [-3.2742, 5.5539] | 8 | 0.453125 | 0.460938 |
| left_hip | world_3d_metric | -70 | -2.86184 [-6.06434, -0.744761] | -2.79278 [-4.29409, 0.144728] | 9 | 0.0546875 | 0.0546875 |
| left_hip | world_3d_metric | 70 | -1.30452 [-4.22782, 1.95546] | -1.34194 [-5.99835, 3.35489] | 8 | 0.429688 | 0.546875 |
| left_knee | image_2d_plane | -70 | 29.8782 [23.6664, 33.6815] | 32.9106 [18.2374, 35.7845] | 9 | 0.00390625 | 0.00390625 |
| left_knee | image_2d_plane | 70 | 26.9083 [18.7991, 31.5972] | 28.3982 [20.3516, 34.1831] | 8 | 0.0078125 | 0.0078125 |
| left_knee | image_3d_scaled | -70 | 43.1724 [35.1208, 48.2655] | 45.7683 [31.9871, 51.2026] | 9 | 0.00390625 | 0.00390625 |
| left_knee | image_3d_scaled | 70 | 38.8514 [32.3415, 44.8034] | 38.6414 [32.6227, 46.1868] | 8 | 0.0078125 | 0.0078125 |
| left_knee | world_3d_metric | -70 | 1.44574 [-0.853214, 3.53215] | 1.94427 [-1.67295, 5.97804] | 9 | 0.246094 | 0.25 |
| left_knee | world_3d_metric | 70 | 1.03166 [-2.43002, 3.27297] | 2.44327 [-2.39845, 4.75329] | 8 | 0.507812 | 0.460938 |
| right_hip | image_2d_plane | -70 | 27.7867 [23.047, 31.3289] | 29.9273 [17.8353, 33.716] | 9 | 0.00390625 | 0.00390625 |
| right_hip | image_2d_plane | 70 | 29.462 [25.5651, 32.2361] | 30.725 [24.7565, 33.7118] | 8 | 0.0078125 | 0.0078125 |
| right_hip | image_3d_scaled | -70 | 9.02347 [5.35218, 12.4794] | 9.17325 [3.57467, 16.2932] | 9 | 0.0078125 | 0.0078125 |
| right_hip | image_3d_scaled | 70 | 14.1633 [8.21298, 18.0385] | 16.3236 [9.17055, 20.3102] | 8 | 0.0078125 | 0.0078125 |
| right_hip | world_3d_metric | -70 | 8.38932 [6.60052, 10.5162] | 8.07525 [6.18109, 11.057] | 9 | 0.00390625 | 0.00390625 |
| right_hip | world_3d_metric | 70 | 11.1284 [9.12225, 15.0877] | 9.65962 [8.00682, 13.9922] | 8 | 0.0078125 | 0.0078125 |
| right_knee | image_2d_plane | -70 | 30.809 [27.5841, 33.4988] | 30.0519 [25.7422, 36.1386] | 9 | 0.00390625 | 0.00390625 |
| right_knee | image_2d_plane | 70 | 34.0161 [30.7941, 35.6695] | 34.3705 [32.8854, 36.6997] | 8 | 0.0078125 | 0.0078125 |
| right_knee | image_3d_scaled | -70 | 45.8415 [42.056, 48.457] | 47.894 [42.4316, 49.6533] | 9 | 0.00390625 | 0.00390625 |
| right_knee | image_3d_scaled | 70 | 40.3948 [37.6331, 43.4546] | 39.2576 [36.9356, 44.7133] | 8 | 0.0078125 | 0.0078125 |
| right_knee | world_3d_metric | -70 | 5.27345 [2.89823, 7.25797] | 7.24496 [2.08093, 8.28071] | 9 | 0.0078125 | 0.0078125 |
| right_knee | world_3d_metric | 70 | 3.39173 [0.35421, 5.50591] | 5.32064 [-0.610439, 6.58828] | 8 | 0.046875 | 0.0546875 |
| squat_depth | image_3d_scaled | -70 | 0.0142693 [-0.0103584, 0.0303562] | 0.0226053 [-0.0117123, 0.0438099] | 9 | 0.210938 | 0.25 |
| squat_depth | image_3d_scaled | 70 | 0.0311278 [0.0124243, 0.0463886] | 0.0325811 [0.00804834, 0.050911] | 8 | 0.0234375 | 0.0234375 |
| trunk_inclination | original_2d_vs_3d | -70 | 19.806 [16.8453, 23.8028] | 18.8552 [13.7521, 25.7363] | 9 | 0.00390625 | 0.00390625 |
| trunk_inclination | original_2d_vs_3d | 70 | 17.5821 [14.8528, 20.2958] | 18.3851 [14.5913, 19.8727] | 8 | 0.0078125 | 0.0078125 |
| trunk_inclination | orthographic_camera_plane | -70 | -0.858595 [-1.77669, 1.23623] | -1.21449 [-2.09881, -0.239499] | 9 | 0.273438 | 0.128906 |
| trunk_inclination | orthographic_camera_plane | 70 | -1.09636 [-1.96009, -0.542688] | -0.904479 [-1.68705, -0.494164] | 8 | 0.015625 | 0.015625 |

## Primary peak-anchored field contrasts

| Condition | Outcome | Metric | Mean [95% CI] | Median [95% CI] | n | Exact sign-flip p | Preserved Wilcoxon Holm p | Holm <0.05 |
|---|---|---|---|---|---|---|---|---|
| Baggy | left_hip | MAE | 5.76367 [3.94681, 7.48993] | 5.85314 [2.37878, 9.21379] | 20 | 1.71661e-05 | 0.00130463 | True |
| Baggy | left_hip | RMSE | 5.8869 [3.68322, 8.12074] | 5.8761 [2.20394, 9.14955] | 20 | 0.000120163 | 0.00444221 | True |
| Baggy | left_knee | MAE | 6.64549 [4.21229, 9.36908] | 5.95395 [2.02045, 9.62123] | 20 | 7.05719e-05 | 0.00278854 | True |
| Baggy | left_knee | RMSE | 7.05673 [4.09069, 10.4845] | 5.82954 [2.17113, 9.50659] | 20 | 0.000297546 | 0.0103149 | True |
| Baggy | right_hip | MAE | 5.90442 [3.77601, 8.35197] | 5.06573 [2.15309, 10.4562] | 20 | 6.10352e-05 | 0.00278854 | True |
| Baggy | right_hip | RMSE | 6.28252 [3.71856, 9.01906] | 5.4244 [1.42127, 11.1792] | 20 | 0.000299454 | 0.0103149 | True |
| Baggy | right_knee | MAE | 5.56611 [3.35582, 7.98613] | 5.05698 [2.85616, 8.44123] | 20 | 0.000217438 | 0.0050354 | True |
| Baggy | right_knee | RMSE | 5.88147 [3.31556, 8.61912] | 5.12661 [3.44176, 8.69596] | 20 | 0.000471115 | 0.0118446 | True |
| Baggy | squat_depth | MAE | 0.0147661 [0.00376593, 0.0243994] | 0.0133956 [0.00175865, 0.0330718] | 20 | 0.0135269 | 0.241585 | False |
| Baggy | squat_depth | RMSE | 0.0170116 [0.0038211, 0.0286484] | 0.0132097 [0.00198466, 0.0392269] | 20 | 0.0178719 | 0.321556 | False |
| Baggy | trunk_inclination | MAE | 0.234329 [0.0921069, 0.428963] | 0.120948 [0.0281403, 0.385891] | 20 | 0.00950813 | 0.34375 | False |
| Baggy | trunk_inclination | RMSE | 0.242464 [0.0825771, 0.463975] | 0.112663 [-0.00697502, 0.403347] | 20 | 0.0170746 | 0.55706 | False |
| Distance1 | left_hip | MAE | 3.2865 [1.07781, 5.52652] | 3.04999 [1.26045, 4.68173] | 21 | 0.0100384 | 0.150742 | False |
| Distance1 | left_hip | RMSE | 3.57179 [0.608315, 6.18156] | 4.14588 [0.66637, 6.34518] | 21 | 0.0234938 | 0.350933 | False |
| Distance1 | left_knee | MAE | 3.19484 [1.61036, 4.88628] | 3.22225 [0.821973, 5.62964] | 21 | 0.00123692 | 0.0645428 | False |
| Distance1 | left_knee | RMSE | 3.30765 [1.02691, 5.47148] | 3.34548 [1.1688, 6.83464] | 21 | 0.0108271 | 0.311649 | False |
| Distance1 | right_hip | MAE | 1.91656 [0.595817, 3.36038] | 1.98219 [0.145138, 3.51766] | 21 | 0.0140104 | 0.331042 | False |
| Distance1 | right_hip | RMSE | 1.85951 [0.0494108, 3.62264] | 2.47792 [-0.465538, 4.2315] | 21 | 0.0602837 | 0.820398 | False |
| Distance1 | right_knee | MAE | 2.40218 [0.677747, 4.73155] | 2.54997 [-0.724937, 4.46154] | 21 | 0.0257826 | 0.394964 | False |
| Distance1 | right_knee | RMSE | 2.7339 [0.284778, 5.93565] | 2.66182 [-1.31138, 5.76296] | 21 | 0.0696383 | 0.911781 | False |
| Distance1 | squat_depth | MAE | 0.00802071 [0.00266635, 0.0147746] | 0.00766822 [0.00143417, 0.0157893] | 21 | 0.0154495 | 0.31584 | False |
| Distance1 | squat_depth | RMSE | 0.00848561 [0.00232702, 0.0161209] | 0.00857487 [0.00186007, 0.0131491] | 21 | 0.0226765 | 0.473957 | False |
| Distance1 | trunk_inclination | MAE | 0.257177 [-0.083624, 0.636367] | 0.37948 [-0.394897, 0.655985] | 21 | 0.183937 | 1 | False |
| Distance1 | trunk_inclination | RMSE | 0.326093 [-0.0902175, 0.778398] | 0.393056 [-0.519045, 0.823103] | 21 | 0.163853 | 1 | False |
| Distance2 | left_hip | MAE | 9.97778 [6.76828, 13.2297] | 8.28497 [7.1913, 14.6239] | 21 | 2.28882e-05 | 0.00183582 | True |
| Distance2 | left_hip | RMSE | 10.3734 [6.75509, 13.8064] | 9.04669 [6.96629, 15.7263] | 21 | 3.71933e-05 | 0.00183582 | True |
| Distance2 | left_knee | MAE | 10.9359 [8.07395, 13.1182] | 11.6074 [8.04535, 14.9426] | 21 | 2.86102e-06 | 0.00011158 | True |
| Distance2 | left_knee | RMSE | 11.5334 [8.08208, 13.9424] | 11.8834 [10.3431, 14.6613] | 21 | 6.67572e-06 | 0.000362396 | True |
| Distance2 | right_hip | MAE | 4.426 [2.7482, 5.95366] | 4.60925 [3.16862, 5.65381] | 21 | 5.43594e-05 | 0.00325203 | True |
| Distance2 | right_hip | RMSE | 4.81429 [2.92566, 6.44391] | 5.79168 [2.91976, 6.97795] | 21 | 6.77109e-05 | 0.00147629 | True |
| Distance2 | right_knee | MAE | 6.62736 [4.22451, 8.79053] | 6.57963 [3.32405, 9.04917] | 21 | 4.48227e-05 | 0.000882149 | True |
| Distance2 | right_knee | RMSE | 7.26162 [4.83355, 9.58907] | 7.20136 [2.84241, 10.8015] | 21 | 2.00272e-05 | 0.000882149 | True |
| Distance2 | squat_depth | MAE | 0.00459094 [-0.00120887, 0.0112126] | 0.00405704 [-0.00107122, 0.00908638] | 21 | 0.175364 | 1 | False |
| Distance2 | squat_depth | RMSE | 0.00539886 [-0.00197357, 0.0131184] | 0.00451494 [-0.00212443, 0.0116756] | 21 | 0.191973 | 1 | False |
| Distance2 | trunk_inclination | MAE | 0.416272 [0.0647612, 0.811445] | 0.381255 [-0.142403, 0.977292] | 21 | 0.041563 | 0.775795 | False |
| Distance2 | trunk_inclination | RMSE | 0.433336 [0.0679911, 0.828904] | 0.515963 [-0.215661, 1.01797] | 21 | 0.0423317 | 0.80307 | False |
| Distance2_vs_Distance1 | left_hip | MAE | 6.69128 [3.37038, 10.4898] | 5.10102 [2.60344, 11.235] | 21 | 0.00146484 | 0.00687122 | True |
| Distance2_vs_Distance1 | left_hip | RMSE | 6.8016 [3.04966, 10.8951] | 5.82919 [2.2565, 12.4204] | 21 | 0.00332165 | 0.0163937 | True |
| Distance2_vs_Distance1 | left_knee | MAE | 7.74102 [5.34757, 9.94488] | 8.48595 [7.34108, 9.67871] | 21 | 1.90735e-05 | 0.000188828 | True |
| Distance2_vs_Distance1 | left_knee | RMSE | 8.22576 [5.28946, 10.6889] | 10.3058 [7.46645, 11.7438] | 21 | 4.95911e-05 | 0.000629425 | True |
| Distance2_vs_Distance1 | right_hip | MAE | 2.50944 [0.531148, 4.28212] | 3.20309 [-0.0588231, 4.97249] | 21 | 0.0197973 | 0.0715628 | False |
| Distance2_vs_Distance1 | right_hip | RMSE | 2.95478 [0.580235, 5.10643] | 3.31376 [-0.558132, 6.24683] | 21 | 0.0229559 | 0.0789928 | False |
| Distance2_vs_Distance1 | right_knee | MAE | 4.22518 [0.670071, 6.82223] | 6.22186 [1.7382, 7.83697] | 21 | 0.0155926 | 0.0453873 | True |
| Distance2_vs_Distance1 | right_knee | RMSE | 4.52771 [0.144387, 7.63796] | 7.06797 [3.59081, 8.02034] | 21 | 0.0276604 | 0.0453873 | True |
| Distance2_vs_Distance1 | squat_depth | MAE | -0.00342977 [-0.0117169, 0.00533984] | -0.00284879 [-0.00856069, 0.00099408] | 21 | 0.450412 | 0.710833 | False |
| Distance2_vs_Distance1 | squat_depth | RMSE | -0.00308675 [-0.0129069, 0.00712729] | 0.000614165 [-0.00536717, 0.00343825] | 21 | 0.566111 | 1 | False |
| Distance2_vs_Distance1 | trunk_inclination | MAE | 0.159094 [-0.423126, 0.62072] | 0.452353 [-0.528998, 0.995851] | 21 | 0.557811 | 0.710833 | False |
| Distance2_vs_Distance1 | trunk_inclination | RMSE | 0.107244 [-0.551032, 0.627745] | 0.441065 [-0.826693, 1.08384] | 21 | 0.72534 | 1 | False |
| Height1 | left_hip | MAE | 13.8293 [10.6557, 17.7404] | 12.558 [9.07638, 15.5116] | 21 | 9.53674e-07 | 4.00543e-05 | True |
| Height1 | left_hip | RMSE | 15.2319 [11.7906, 19.2687] | 13.7289 [10.7123, 18.1934] | 21 | 1.90735e-06 | 7.62939e-05 | True |
| Height1 | left_knee | MAE | 5.63589 [3.33946, 9.54468] | 4.13889 [3.19203, 6.12885] | 21 | 0.000192642 | 0.00699711 | True |
| Height1 | left_knee | RMSE | 5.81849 [3.23578, 9.8044] | 4.13919 [2.11843, 7.04055] | 21 | 0.000414848 | 0.0280647 | True |
| Height1 | right_hip | MAE | 13.6945 [10.9899, 16.596] | 12.9051 [10.5759, 16.7656] | 21 | 9.53674e-07 | 4.00543e-05 | True |
| Height1 | right_hip | RMSE | 14.7415 [11.7683, 18.2077] | 13.0395 [9.97139, 19.2859] | 21 | 9.53674e-07 | 4.00543e-05 | True |
| Height1 | right_knee | MAE | 3.97397 [1.99514, 7.09499] | 2.40415 [1.49008, 4.89403] | 21 | 0.00131035 | 0.0580902 | False |
| Height1 | right_knee | RMSE | 3.82642 [1.59677, 7.0411] | 3.07752 [0.230525, 4.89341] | 21 | 0.00637436 | 0.208258 | False |
| Height1 | squat_depth | MAE | 0.011855 [0.000838027, 0.0262061] | 0.0085626 [-0.000328551, 0.01799] | 21 | 0.0850182 | 0.775795 | False |
| Height1 | squat_depth | RMSE | 0.0127673 [0.000299777, 0.0283283] | 0.0102927 [0.000877286, 0.0182078] | 21 | 0.0929327 | 0.911781 | False |
| Height1 | trunk_inclination | MAE | 0.263278 [0.097907, 0.523103] | 0.149993 [0.00750605, 0.229923] | 21 | 0.0139456 | 0.299829 | False |
| Height1 | trunk_inclination | RMSE | 0.294367 [0.117997, 0.554573] | 0.155353 [0.0026983, 0.324886] | 21 | 0.00878525 | 0.28367 | False |
| Height2 | left_hip | MAE | 9.46217 [7.15879, 12.846] | 7.57134 [5.57009, 10.8932] | 21 | 9.53674e-07 | 4.00543e-05 | True |
| Height2 | left_hip | RMSE | 10.1472 [7.68272, 13.8049] | 7.67203 [5.59177, 11.929] | 21 | 9.53674e-07 | 4.00543e-05 | True |
| Height2 | left_knee | MAE | 6.05758 [3.63291, 8.74414] | 3.66077 [2.72456, 8.9623] | 21 | 0.000107765 | 0.00278854 | True |
| Height2 | left_knee | RMSE | 6.94213 [4.13441, 9.99413] | 5.03133 [2.72081, 9.95614] | 21 | 0.000142097 | 0.00444221 | True |
| Height2 | right_hip | MAE | 8.90158 [6.40787, 12.0172] | 8.2443 [5.80456, 11.1225] | 21 | 3.8147e-06 | 0.000181198 | True |
| Height2 | right_hip | RMSE | 9.59878 [6.88897, 13.041] | 8.44925 [6.30489, 11.7286] | 21 | 3.8147e-06 | 0.000185966 | True |
| Height2 | right_knee | MAE | 4.96405 [2.7149, 7.51564] | 4.07371 [1.27341, 6.12015] | 21 | 0.000465393 | 0.00990677 | True |
| Height2 | right_knee | RMSE | 5.49584 [2.84107, 8.42602] | 3.78676 [0.543854, 8.70999] | 21 | 0.00111294 | 0.0147963 | True |
| Height2 | squat_depth | MAE | 0.0234598 [0.0101617, 0.0405365] | 0.0256151 [0.0014163, 0.0358556] | 21 | 0.00484562 | 0.150742 | False |
| Height2 | squat_depth | RMSE | 0.0301472 [0.014161, 0.0507331] | 0.0322972 [0.00285196, 0.0480307] | 21 | 0.00290394 | 0.0771446 | False |
| Height2 | trunk_inclination | MAE | 0.133835 [0.0425329, 0.259872] | 0.107693 [-0.0143323, 0.206288] | 21 | 0.0210438 | 0.490786 | False |
| Height2 | trunk_inclination | RMSE | 0.135447 [0.0342732, 0.275615] | 0.102243 [-0.0196775, 0.195261] | 21 | 0.0351706 | 0.911781 | False |
| Lighting1 | left_hip | MAE | 1.11164 [-0.823383, 2.82462] | 1.60881 [0.00199942, 3.14954] | 21 | 0.260905 | 1 | False |
| Lighting1 | left_hip | RMSE | 0.973629 [-1.36916, 3.23798] | 0.867807 [-1.56541, 3.95446] | 21 | 0.433156 | 1 | False |
| Lighting1 | left_knee | MAE | 1.45255 [-0.248224, 3.72713] | 0.383634 [-1.80259, 3.19657] | 21 | 0.181001 | 1 | False |
| Lighting1 | left_knee | RMSE | 1.5988 [-0.6349, 4.54273] | -0.0133368 [-1.56824, 4.9307] | 21 | 0.256618 | 1 | False |
| Lighting1 | right_hip | MAE | 0.895145 [-0.98415, 2.39236] | 1.60472 [-0.621057, 3.45699] | 21 | 0.321245 | 1 | False |
| Lighting1 | right_hip | RMSE | 0.906791 [-1.24595, 2.90335] | 1.32194 [-2.03306, 4.68745] | 21 | 0.412421 | 1 | False |
| Lighting1 | right_knee | MAE | 1.37292 [-0.311989, 3.60442] | 0.145247 [-1.10967, 4.13011] | 21 | 0.199693 | 1 | False |
| Lighting1 | right_knee | RMSE | 1.71573 [-0.58369, 4.73613] | 0.05939 [-2.52983, 5.60821] | 21 | 0.236207 | 1 | False |
| Lighting1 | squat_depth | MAE | 0.00440014 [-0.00537342, 0.012199] | 0.00472942 [-0.000355932, 0.013664] | 21 | 0.344734 | 1 | False |
| Lighting1 | squat_depth | RMSE | 0.00707313 [-0.00534779, 0.0172329] | 0.00933566 [-0.00156048, 0.0125673] | 21 | 0.244686 | 1 | False |
| Lighting1 | trunk_inclination | MAE | 0.107256 [0.0196986, 0.240342] | 0.00822048 [-0.0399745, 0.122571] | 21 | 0.0663452 | 1 | False |
| Lighting1 | trunk_inclination | RMSE | 0.105986 [0.0152109, 0.239673] | 0.0237991 [-0.0309251, 0.150192] | 21 | 0.0743351 | 1 | False |
| Lighting2 | left_hip | MAE | 3.19145 [1.09992, 5.36069] | 2.32108 [0.61936, 4.6117] | 21 | 0.00886154 | 0.0714302 | False |
| Lighting2 | left_hip | RMSE | 3.22391 [0.866708, 5.60365] | 3.35941 [0.348776, 5.27193] | 21 | 0.0167475 | 0.369988 | False |
| Lighting2 | left_knee | MAE | 3.768 [1.67269, 7.74937] | 2.56796 [0.653079, 3.98763] | 21 | 0.00474644 | 0.156223 | False |
| Lighting2 | left_knee | RMSE | 4.09883 [1.56954, 8.67674] | 2.21614 [0.244719, 4.23454] | 21 | 0.0126019 | 0.304596 | False |
| Lighting2 | right_hip | MAE | 2.8065 [0.665564, 4.8755] | 2.92885 [0.897607, 4.10982] | 21 | 0.0192499 | 0.168208 | False |
| Lighting2 | right_hip | RMSE | 2.78794 [0.41365, 4.9794] | 2.87268 [0.447987, 4.32931] | 21 | 0.0316639 | 0.304596 | False |
| Lighting2 | right_knee | MAE | 2.8599 [1.04807, 5.26771] | 1.71978 [0.466564, 4.0295] | 21 | 0.0143328 | 0.490786 | False |
| Lighting2 | right_knee | RMSE | 3.05479 [0.972125, 5.79081] | 1.87205 [-0.390024, 4.07878] | 21 | 0.022666 | 0.905094 | False |
| Lighting2 | squat_depth | MAE | 0.007169 [-0.000776835, 0.0233364] | 0.00271255 [-0.00385196, 0.00988752] | 21 | 0.247722 | 1 | False |
| Lighting2 | squat_depth | RMSE | 0.00889547 [-0.000684594, 0.0260631] | 0.00395776 [-0.00334071, 0.0157442] | 21 | 0.206698 | 1 | False |
| Lighting2 | trunk_inclination | MAE | 0.775775 [0.0452906, 3.62025] | 0.0619867 [-0.0423038, 0.115008] | 21 | 0.114861 | 1 | False |
| Lighting2 | trunk_inclination | RMSE | 0.892252 [0.0541389, 4.1621] | 0.0538244 [-0.0538523, 0.136301] | 21 | 0.103943 | 1 | False |

The field cohort is participant1–participant21. Baggy pairs have n=20; other primary contrasts have n=21. Seven condition-minus-baseline-LOO comparisons and far-minus-near distance are retained. Straight-on and 45° baseline geometries are distinct. No separate field angle contrast is invented. Original Holm corrections belong to the saved exact Wilcoxon families, not the new sign-flip tests. All 96 uniform-time sensitivity results, review flags and participant IDs remain in the numerical tables.

## LOSO influence ranges (camera-balanced MAE)

| Outcome | Method | Minimum | Maximum | Omit Subject 2 | Omit Subject 8 |
|---|---|---|---|---|---|
| left_hip | image_2d_plane | 21.2416 | 21.8945 | 21.3648 | 21.8945 |
| left_hip | image_3d_scaled | 25.0655 | 26.9037 | 25.4295 | 25.2853 |
| left_hip | world_3d_metric | 7.82709 | 8.758 | 8.27426 | 8.758 |
| left_knee | image_2d_plane | 17.952 | 18.6799 | 18.4544 | 18.6799 |
| left_knee | image_3d_scaled | 29.5319 | 31.6178 | 30.3608 | 29.6154 |
| left_knee | world_3d_metric | 8.73485 | 9.22307 | 9.07743 | 8.73485 |
| right_hip | image_2d_plane | 21.3301 | 22.0938 | 21.6413 | 22.0938 |
| right_hip | image_3d_scaled | 24.2038 | 26.113 | 24.6062 | 24.8743 |
| right_hip | world_3d_metric | 11.1476 | 11.844 | 11.6763 | 11.6455 |
| right_knee | image_2d_plane | 17.3457 | 18.2214 | 18.0406 | 18.2214 |
| right_knee | image_3d_scaled | 32.7689 | 34.9011 | 34.0963 | 33.1907 |
| right_knee | world_3d_metric | 7.1994 | 7.60514 | 7.41963 | 7.2604 |
| squat_depth | image_3d_scaled | 0.0460236 | 0.0493124 | 0.0484719 | 0.0493124 |
| trunk_inclination | original_2d_vs_3d | 7.88792 | 8.46092 | 7.9383 | 8.34565 |
| trunk_inclination | orthographic_camera_plane | 2.09228 | 2.44145 | 2.17049 | 2.09228 |

## LOSO principal paired-median ranges

| Outcome | Method | View | Minimum | Maximum | Omit Subject 2 | Omit Subject 8 |
|---|---|---|---|---|---|---|
| left_hip | image_2d_plane | -70 | 27.0713 | 28.6652 | 27.0713 | 27.0713 |
| left_hip | image_2d_plane | 70 | 22.2164 | 22.8475 | 22.532 | 22.2164 |
| left_hip | image_3d_scaled | -70 | 16.2668 | 17.4363 | 16.9263 | 17.4363 |
| left_hip | image_3d_scaled | 70 | 1.99698 | 3.00373 | 2.50035 | 1.99698 |
| left_hip | world_3d_metric | -70 | -3.24281 | -2.64075 | -2.64075 | -3.24281 |
| left_hip | world_3d_metric | 70 | -2.65581 | -0.0280674 | -1.34194 | -2.65581 |
| left_knee | image_2d_plane | -70 | 32.6877 | 33.4158 | 33.4158 | 32.6877 |
| left_knee | image_2d_plane | 70 | 27.2235 | 29.5729 | 28.3982 | 27.2235 |
| left_knee | image_3d_scaled | -70 | 45.6239 | 46.0195 | 46.0195 | 46.0195 |
| left_knee | image_3d_scaled | 70 | 37.6581 | 39.6248 | 38.6414 | 37.6581 |
| left_knee | world_3d_metric | -70 | 1.19153 | 2.03913 | 2.03913 | 1.2864 |
| left_knee | world_3d_metric | 70 | 2.31704 | 2.56951 | 2.44327 | 2.31704 |
| right_hip | image_2d_plane | -70 | 28.7005 | 30.1538 | 28.7005 | 28.7005 |
| right_hip | image_2d_plane | 70 | 29.6484 | 31.8016 | 30.725 | 29.6484 |
| right_hip | image_3d_scaled | -70 | 8.50855 | 9.30599 | 8.50855 | 9.30599 |
| right_hip | image_3d_scaled | 70 | 14.6076 | 18.0395 | 16.3236 | 18.0395 |
| right_hip | world_3d_metric | -70 | 7.55965 | 8.18786 | 8.18786 | 7.55965 |
| right_hip | world_3d_metric | 70 | 9.52653 | 9.79271 | 9.65962 | 9.52653 |
| right_knee | image_2d_plane | -70 | 29.7075 | 31.3038 | 31.3038 | 29.7075 |
| right_knee | image_2d_plane | 70 | 34.2046 | 34.5364 | 34.3705 | 34.2046 |
| right_knee | image_3d_scaled | -70 | 46.2316 | 47.9784 | 46.316 | 46.2316 |
| right_knee | image_3d_scaled | 70 | 39.1538 | 39.3613 | 39.2576 | 39.1538 |
| right_knee | world_3d_metric | -70 | 5.11305 | 7.55101 | 7.55101 | 5.11305 |
| right_knee | world_3d_metric | 70 | 4.84437 | 5.79691 | 5.32064 | 4.84437 |
| squat_depth | image_3d_scaled | -70 | 0.0225761 | 0.0233041 | 0.0233041 | 0.0233041 |
| squat_depth | image_3d_scaled | 70 | 0.0229892 | 0.0421731 | 0.0325811 | 0.0421731 |
| trunk_inclination | original_2d_vs_3d | -70 | 18.6111 | 19.0075 | 18.6111 | 18.6111 |
| trunk_inclination | original_2d_vs_3d | 70 | 18.3189 | 18.4512 | 18.3851 | 18.4512 |
| trunk_inclination | orthographic_camera_plane | -70 | -1.33732 | -1.19956 | -1.33732 | -1.19956 |
| trunk_inclination | orthographic_camera_plane | 70 | -0.951067 | -0.85789 | -0.904479 | -0.85789 |

## Subject 8 physical-azimuth sensitivity: camera-balanced MAE

| Outcome | Method | Nominal (42 pairs) | Physically swapped (42) | Excluded (37) |
|---|---|---|---|---|
| left_hip | image_2d_plane | 21.4676 | 21.4719 | 21.8945 |
| left_hip | image_3d_scaled | 25.5449 | 25.5883 | 25.2853 |
| left_hip | world_3d_metric | 8.30454 | 8.31346 | 8.758 |
| left_knee | image_2d_plane | 18.3284 | 18.3325 | 18.6799 |
| left_knee | image_3d_scaled | 30.3791 | 30.4397 | 29.6154 |
| left_knee | world_3d_metric | 8.99958 | 9.00739 | 8.73485 |
| right_hip | image_2d_plane | 21.7145 | 21.7125 | 22.0938 |
| right_hip | image_3d_scaled | 24.7351 | 24.7259 | 24.8743 |
| right_hip | world_3d_metric | 11.5929 | 11.5913 | 11.6455 |
| right_knee | image_2d_plane | 17.8242 | 17.824 | 18.2214 |
| right_knee | image_3d_scaled | 33.9579 | 33.9405 | 33.1907 |
| right_knee | world_3d_metric | 7.43633 | 7.42943 | 7.2604 |
| squat_depth | image_3d_scaled | 0.0478407 | 0.0478265 | 0.0493124 |
| trunk_inclination | original_2d_vs_3d | 8.26695 | 8.25722 | 8.34565 |
| trunk_inclination | orthographic_camera_plane | 2.33568 | 2.33593 | 2.09228 |

## Subject 8 sensitivity: principal paired contrasts

| Outcome | Method | View | Nominal median [IQR]; n | Swapped | Excluded |
|---|---|---|---|---|---|
| left_hip | image_2d_plane | -70 | 28.6395 [25.1634, 29.0447]; n=9 | 28.6395 [25.1634, 29.0447]; n=9 | 27.0713 [25.1283, 28.7793]; n=8 |
| left_hip | image_2d_plane | 70 | 22.532 [19.6756, 25.2776]; n=8 | 22.532 [19.6756, 25.2776]; n=8 | 22.2164 [19.1383, 23.9346]; n=7 |
| left_hip | image_3d_scaled | -70 | 16.7768 [12.6455, 20.1122]; n=9 | 16.7768 [12.6455, 20.1122]; n=9 | 17.4363 [14.979, 20.1598]; n=8 |
| left_hip | image_3d_scaled | 70 | 2.50035 [0.227129, 4.65313]; n=8 | 1.69561 [-4.64329, 4.65313]; n=8 | 1.99698 [-0.939982, 4.95338]; n=7 |
| left_hip | world_3d_metric | -70 | -2.79278 [-3.83786, -0.146998]; n=9 | -2.79278 [-3.83786, -0.146998]; n=9 | -3.24281 [-3.95192, -1.90329]; n=8 |
| left_hip | world_3d_metric | 70 | -1.34194 [-4.50909, 1.1021]; n=8 | -1.34194 [-4.50909, 0.196339]; n=8 | -2.65581 [-5.00551, 0.161553]; n=7 |
| left_knee | image_2d_plane | -70 | 32.9106 [28.5077, 34.9578]; n=9 | 32.9106 [28.5077, 35.3916]; n=9 | 32.6877 [25.9401, 35.1645]; n=8 |
| left_knee | image_2d_plane | 70 | 28.3982 [24.813, 32.0694]; n=8 | 28.3982 [24.813, 31.7018]; n=8 | 27.2235 [23.3258, 30.2674]; n=7 |
| left_knee | image_3d_scaled | -70 | 45.7683 [39.3482, 51.0572]; n=9 | 46.2707 [45.4795, 51.2026]; n=9 | 46.0195 [43.9467, 51.0935]; n=8 |
| left_knee | image_3d_scaled | 70 | 38.6414 [34.4883, 44.5719]; n=8 | 36.3841 [32.4638, 40.727]; n=8 | 37.6581 [33.8665, 41.8292]; n=7 |
| left_knee | world_3d_metric | -70 | 1.94427 [-1.163, 3.70293]; n=9 | 2.134 [-1.163, 4.75329]; n=9 | 1.2864 [-1.29049, 4.27171]; n=8 |
| left_knee | world_3d_metric | 70 | 2.44327 [-1.39556, 4.40747]; n=8 | 2.13065 [-1.39556, 3.00018]; n=8 | 2.31704 [-1.75858, 3.43086]; n=7 |
| right_hip | image_2d_plane | -70 | 29.9273 [26.7032, 31.0552]; n=9 | 29.9273 [26.7032, 31.0552]; n=9 | 28.7005 [24.4862, 30.5491]; n=8 |
| right_hip | image_2d_plane | 70 | 30.725 [27.6053, 32.4364]; n=8 | 30.725 [27.6053, 32.4364]; n=8 | 29.6484 [26.2223, 31.9064]; n=7 |
| right_hip | image_3d_scaled | -70 | 9.17325 [7.71138, 10.675]; n=9 | 9.17325 [7.71138, 10.675]; n=9 | 9.30599 [7.81074, 12.0796]; n=8 |
| right_hip | image_3d_scaled | 70 | 16.3236 [10.0637, 18.6712]; n=8 | 16.3236 [10.0637, 18.6712]; n=8 | 18.0395 [12.4846, 19.2175]; n=7 |
| right_hip | world_3d_metric | -70 | 8.07525 [6.98844, 10.3587]; n=9 | 8.07525 [6.98844, 9.79271]; n=9 | 7.55965 [6.7866, 8.9896]; n=8 |
| right_hip | world_3d_metric | 70 | 9.65962 [8.28482, 12.2988]; n=8 | 9.94261 [8.28482, 12.2988]; n=8 | 9.52653 [8.19215, 12.8632]; n=7 |
| right_knee | image_2d_plane | -70 | 30.0519 [28.7322, 35.7795]; n=9 | 30.0519 [28.7322, 35.7795]; n=9 | 29.7075 [27.9847, 33.3616]; n=8 |
| right_knee | image_2d_plane | 70 | 34.3705 [33.2063, 36.4061]; n=8 | 34.3705 [33.2063, 36.4632]; n=8 | 34.2046 [33.0994, 35.8819]; n=7 |
| right_knee | image_3d_scaled | -70 | 47.894 [42.8109, 49.587]; n=9 | 44.5692 [42.8109, 48.0628]; n=9 | 46.2316 [42.7161, 48.4439]; n=8 |
| right_knee | image_3d_scaled | 70 | 39.2576 [37.7872, 43.7353]; n=8 | 39.2576 [37.7872, 45.4203]; n=8 | 39.1538 [37.5034, 42.0373]; n=7 |
| right_knee | world_3d_metric | -70 | 7.24496 [2.46231, 8.08782]; n=9 | 5.79691 [2.46231, 7.85707]; n=9 | 5.11305 [2.36696, 7.91476]; n=8 |
| right_knee | world_3d_metric | 70 | 5.32064 [0.364649, 6.09639]; n=8 | 5.3884 [0.364649, 6.75292]; n=8 | 4.84437 [0.0396196, 6.26035]; n=7 |
| squat_depth | image_3d_scaled | -70 | 0.0226053 [-0.00851257, 0.0411807]; n=9 | 0.0226053 [-0.0117123, 0.0411807]; n=9 | 0.0233041 [0.013982, 0.041838]; n=8 |
| squat_depth | image_3d_scaled | 70 | 0.0325811 [0.0189117, 0.050297]; n=8 | 0.0325811 [0.0189117, 0.050297]; n=8 | 0.0421731 [0.022761, 0.0505017]; n=7 |
| trunk_inclination | original_2d_vs_3d | -70 | 18.8552 [18.1013, 21.8215]; n=9 | 18.3669 [18.1013, 19.1597]; n=9 | 18.6111 [17.014, 20.8039]; n=8 |
| trunk_inclination | original_2d_vs_3d | 70 | 18.3851 [15.6436, 19.2405]; n=8 | 18.7405 [15.6436, 20.3599]; n=8 | 18.4512 [14.5913, 19.4512]; n=7 |
| trunk_inclination | orthographic_camera_plane | -70 | -1.21449 [-1.61452, -1.08217]; n=9 | -1.21449 [-1.61452, -1.08217]; n=9 | -1.19956 [-1.49874, -0.871503]; n=8 |
| trunk_inclination | orthographic_camera_plane | 70 | -0.904479 [-1.35901, -0.611418]; n=8 | -0.904479 [-1.35901, -0.611418]; n=8 | -0.85789 [-1.10036, -0.572334]; n=7 |

Subject 8 optical-axis yaw reverses camera order; the sensitivity changes only grouping. Optical-axis yaw is not camera-location azimuth about the participant. World 3D trunk agreement remains withheld because its gravity registration is independently unverified.

## Strict LOSO transfer MAE: Raw / Offset / Linear

| Outcome | Method | Camera-balanced | 0° | −70° |
|---|---|---|---|---|
| right_knee | image_3d_scaled | 33.9579 / 12.3193 / 8.5913 | 58.8477 / 9.49946 / 9.00819 | 13.0061 / 9.93769 / 7.85608 |
| right_knee | image_2d_plane | 17.8242 / 10.6947 / 8.32117 | 38.064 / 22.0519 / 17.0089 | 7.25494 / 4.80719 / 4.48854 |
| right_knee | world_3d_metric | 7.43633 / 7.05945 / 6.62977 | 10.157 / 8.31933 / 8.02716 | 4.88359 / 4.63586 / 4.68355 |
| left_knee | image_3d_scaled | 30.3791 / 13.3625 / 9.5869 | 55.217 / 11.0386 / 9.85876 | 12.0446 / 12.5445 / 11.3464 |
| left_knee | image_2d_plane | 18.3284 / 10.8214 / 9.52016 | 36.0964 / 22.1764 / 20.435 | 6.21825 / 5.15225 / 4.97426 |
| left_knee | world_3d_metric | 8.99958 / 8.14749 / 6.73073 | 10.6329 / 9.07215 / 7.02243 | 9.18717 / 8.01997 / 6.27428 |
| right_hip | image_3d_scaled | 24.7351 / 13.9191 / 9.33852 | 30.8292 / 19.0114 / 8.93111 | 21.8058 / 10.7663 / 10.3007 |
| right_hip | image_2d_plane | 21.7145 / 12.8649 / 10.1468 | 39.0914 / 25.5333 / 16.1017 | 11.3047 / 5.40319 / 4.37143 |
| right_hip | world_3d_metric | 11.5929 / 6.65607 / 6.53515 | 17.0142 / 7.00385 / 7.12759 | 8.62483 / 6.51558 / 5.22314 |
| left_hip | image_3d_scaled | 25.5449 / 15.8914 / 10.3942 | 29.0354 / 20.9182 / 7.81649 | 15.4721 / 16.1041 / 16.6148 |
| left_hip | image_2d_plane | 21.4676 / 11.6375 / 8.90135 | 37.1081 / 23.6415 / 15.4877 | 9.42077 / 6.86452 / 3.50013 |
| left_hip | world_3d_metric | 8.30454 / 6.66095 / 6.41178 | 6.69509 / 6.24255 / 6.37543 | 9.55693 / 5.619 / 4.9374 |

## Does raw World 3D beat every prespecified image transfer variant?

| Outcome | Scope | World raw MAE | Lowest image variant MAE | World strictly lower |
|---|---|---|---|---|
| right_knee | balanced | 7.43633 | 8.32117 | True |
| right_knee | 0° | 10.157 | 9.00819 | False |
| right_knee | -70° | 4.88359 | 4.48854 | False |
| left_knee | balanced | 8.99958 | 9.52016 | True |
| left_knee | 0° | 10.6329 | 9.85876 | False |
| left_knee | -70° | 9.18717 | 4.97426 | False |
| right_hip | balanced | 11.5929 | 9.33852 | False |
| right_hip | 0° | 17.0142 | 8.93111 | False |
| right_hip | -70° | 8.62483 | 4.37143 | False |
| left_hip | balanced | 8.30454 | 8.90135 | True |
| left_hip | 0° | 6.69509 | 7.81649 | True |
| left_hip | -70° | 9.55693 | 3.50013 | False |

Comparing the lowest observed variant is descriptive, not nested model selection or a claim about a selected deployed calibration. No calibration uses the held-out participant. There are 504 evaluable view/method/outcome fold contexts and 36 explicitly unavailable Subject 2 contexts. All 1,512 held-out model rows preserve the exact frozen scored frames; RMSE, bias, coefficients and training identities are in the numerical tables.

## Descriptive timing sensitivity: native-unit camera-balanced MAE

| Outcome | Frozen 42 | Frozen 42 + verified S2 views | All 45 v3 UNVERIFIED | Inclusion (2−1) | Offset (3−2) |
|---|---|---|---|---|---|
| left_hip | 25.5449 | 25.7945 | 25.73 | 0.249546 | -0.0645015 |
| left_knee | 30.3791 | 30.1793 | 30.119 | -0.199724 | -0.0603725 |
| right_hip | 24.7351 | 24.695 | 24.6312 | -0.0401956 | -0.0637076 |
| right_knee | 33.9579 | 33.6526 | 33.5895 | -0.30527 | -0.0631006 |
| squat_depth | 0.0478407 | 0.0477761 | 0.0475863 | -6.4559e-05 | -0.000189832 |
| trunk_inclination | 8.26695 | 8.41858 | 8.45529 | 0.15163 | 0.0367095 |

## Timing cohort denominators

| Cohort | Pairs | Participants | Scored frames | Repetition-view windows |
|---|---|---|---|---|
| frozen_42 | 42 | 9 | 22860 | 131 |
| frozen_42_plus_subject2 | 45 | 9 | 23847 | 140 |
| all_45_v3_unverified | 45 | 9 | 23855 | 140 |

## Descriptive timing: principal paired contrasts

| Outcome | View | Frozen median [IQR]; n | S2 inclusion | All 45 v3 UNVERIFIED | Median inclusion shift | Median offset shift |
|---|---|---|---|---|---|---|
| left_hip | -70 | 16.7768 [12.6455, 20.1122]; n=9 | 16.7768 [12.6455, 20.1122]; n=9 | 16.596 [12.5971, 19.9059]; n=9 | 0 | -0.180859 |
| left_hip | 70 | 2.50035 [0.227129, 4.65313]; n=8 | 1.99698 [-3.01031, 4.35287]; n=9 | 1.7744 [-2.75649, 4.31693]; n=9 | -0.503373 | -0.222579 |
| left_knee | -70 | 45.7683 [39.3482, 51.0572]; n=9 | 45.7683 [39.3482, 51.0572]; n=9 | 45.4039 [39.2831, 50.2069]; n=9 | 0 | -0.364367 |
| left_knee | 70 | 38.6414 [34.4883, 44.5719]; n=8 | 39.6248 [35.1102, 44.0336]; n=9 | 39.3312 [34.8411, 44.0872]; n=9 | 0.983374 | -0.293621 |
| right_hip | -70 | 9.17325 [7.71138, 10.675]; n=9 | 9.17325 [7.71138, 10.675]; n=9 | 8.87885 [6.74163, 10.3956]; n=9 | 0 | -0.2944 |
| right_hip | 70 | 16.3236 [10.0637, 18.6712]; n=8 | 17.1814 [10.3615, 18.1248]; n=9 | 17.4673 [10.3896, 18.0622]; n=9 | 0.857796 | 0.285924 |
| right_knee | -70 | 47.894 [42.8109, 49.587]; n=9 | 47.894 [42.8109, 49.587]; n=9 | 47.3996 [42.4691, 48.8134]; n=9 | 0 | -0.494436 |
| right_knee | 70 | 39.2576 [37.7872, 43.7353]; n=8 | 39.3613 [38.0711, 43.4093]; n=9 | 39.0825 [38.2092, 43.3022]; n=9 | 0.103786 | -0.278879 |
| squat_depth | -70 | 0.0226053 [-0.00851257, 0.0411807]; n=9 | 0.0226053 [-0.00851257, 0.0411807]; n=9 | 0.0226152 [-0.00806923, 0.0411388]; n=9 | 0 | 9.8768e-06 |
| squat_depth | 70 | 0.0325811 [0.0189117, 0.050297]; n=8 | 0.0229892 [0.00804834, 0.0500923]; n=9 | 0.0248758 [0.00507978, 0.0486643]; n=9 | -0.00959198 | 0.0018866 |
| trunk_inclination | -70 | 18.8552 [18.1013, 21.8215]; n=9 | 18.8552 [18.1013, 21.8215]; n=9 | 18.687 [18.4138, 21.6597]; n=9 | 0 | -0.16818 |
| trunk_inclination | 70 | 18.3851 [15.6436, 19.2405]; n=8 | 18.4512 [16.6959, 19.8727]; n=9 | 18.6252 [16.8977, 20.0198]; n=9 | 0.0661482 | 0.173929 |

## BCa fallback accounting

{}

## Artwork and verification

```json
{
  "figure": {
    "minimum_font_points": 9.0,
    "clipped_text": [],
    "text_overlaps": [],
    "zero_clipping": true,
    "zero_text_overlap": true,
    "width_inches": 6.11,
    "height_inches": 7.6,
    "pixels": [
      1833,
      2280
    ],
    "dpi": 300,
    "bbox_inches": null,
    "layout": "3x2",
    "contrast_statistic": "paired median",
    "sensitivity_scale": "native camera-balanced MAE divided by its own Frozen42 MAE",
    "png_dpi_metadata": [
      299.9994,
      299.9994
    ]
  },
  "tests": {
    "final": {
      "phase": "final",
      "public_numerical": false,
      "tests_run": 74,
      "failures": 0,
      "errors": 0,
      "skipped": 0,
      "passed": true,
      "seconds": 49.849322400055826,
      "historical_diagnostics_and_raw_reads_blocked": false
    },
    "public_numerical": {
      "phase": "final",
      "public_numerical": true,
      "tests_run": 74,
      "failures": 0,
      "errors": 0,
      "skipped": 0,
      "passed": true,
      "seconds": 52.526385799981654,
      "historical_diagnostics_and_raw_reads_blocked": true
    },
    "component": {
      "phase": "component",
      "public_numerical": false,
      "tests_run": 62,
      "failures": 0,
      "errors": 0,
      "skipped": 0,
      "passed": true,
      "seconds": 26.31885390006937,
      "historical_diagnostics_and_raw_reads_blocked": false
    },
    "preflight": {
      "phase": "preflight",
      "public_numerical": false,
      "tests_run": 51,
      "failures": 0,
      "errors": 0,
      "skipped": 0,
      "passed": true,
      "seconds": 27.872201399994083,
      "historical_diagnostics_and_raw_reads_blocked": false,
      "component_tests": {
        "phase": "component",
        "public_numerical": false,
        "tests_run": 62,
        "failures": 0,
        "errors": 0,
        "skipped": 0,
        "passed": true,
        "seconds": 26.31885390006937,
        "historical_diagnostics_and_raw_reads_blocked": false
      }
    },
    "pytest": "deferred to v1.1.0 release verification"
  }
}
```

Complete native-unit CSV/JSON tables retain both sides and every oblique view. Full pytest is deferred to v1.1.0 release verification.
