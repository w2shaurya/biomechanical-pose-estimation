# Secondary and sensitivity analyses

All results are secondary analyses of frozen saved artifacts. Smartphone outcomes describe within-student baseline agreement; laboratory outcomes describe raw agreement with the supplied laboratory reference. The two cohorts and smartphone baseline geometries remain separate.

## Findings at a glance

| Analysis | Numerical takeaway |
| --- | --- |
| S1 | Low-camera hip MAE deltas: right 12.905°, left 12.558° (21/21 and 21/21 increased). Far-camera knee deltas: right 6.580°, left 11.607° (n=21). |
| S2 | Whole-clip holdout retains the low-camera hip pattern: 12.839° / 12.126° (right/left; n=21); far-camera knee deltas 6.502° / 10.671° (n=19). |
| S3 | Depth recording-mean RC is 0.0430 straight-on and 0.0420 at 45° (n=20/19). Angular absolute spread differs materially by measurement and geometry; see native-unit table. |
| S4 | 269/273 recordings are present; 530/546 expected repetitions are accepted (97.1%). Four recordings are missing, two present recordings have zero accepted repetitions, and four have one accepted repetition. |
| S5 | Low-camera right-hip signed deviation changes across phase: descent -14.161°, bottom 5.021°, ascent -18.903° (n=21). |
| S6 | Complete-case angular median shifts are at most 1.455° for MAE and 2.089° for RMSE. Maximum paired-MAE-delta shift is 1.751°. These subsets also require complete baselines. |
| S7 | Minimum Holm-adjusted Friedman p is 0.0812. This does not establish absence of order effects; nominal order is not a causal fatigue/practice test. |
| L1 | Straight-on knee MAE exceeds −70° MAE in all 9/9 subjects bilaterally; paired median differences are left_knee: 45.768° / right_knee: 47.894°. |
| L2 | Standing straight-on knee signed offsets are -54.986° right and -51.824° left (participant medians; n=9). Hip diagnostics show a different flexion-dependent pattern; no calibration is fitted to validation values. |
| L3 | Common all-view scoring intervals preserve the complete ascending MAE camera ranking for 6/6 primary measurements. Individual paired directions and other metric rankings remain separately tabulated. |
| L4 | Peak depth is underestimated in 44/45 trials and 136/140 matched repetitions. Range–nRMSE Spearman r=-0.531 (descriptive repeated-subject observations). |
| LOO | For low-camera right-hip paired MAE, the LOO median spans 12.775–13.252°, versus full 12.905°. All headline estimates have grouped omission records. |
| C1 | Largest absolute camera-group mean angular MAE change across the pre-specified filter grid is 0.148°. Synchronization, events, scored frames and lab values stay fixed. |
| C2 | Segmentation accepts 520 repetitions without smoothing and 530 under locked window 11. All four totals are unsmoothed: 520, savgol_w7_p2: 527, savgol_w11_p2_locked: 530, savgol_w15_p2: 532. Maximum absolute fixed-window cohort ICC shift is 0.0279. Individual peak effects remain separately tabulated. |


## Verification and denominators


| Test stage | Suite | Passed | Skipped | Failed |
| --- | --- | --- | --- | --- |
| preflight | existing | 62 | 0 | 0 |
| preflight | secondary | 24 | 0 | 0 |
| final | existing | 62 | 0 | 0 |
| final | secondary | 24 | 0 | 0 |
| presentation_review | existing | 62 | 0 | 0 |
| presentation_review | secondary | 24 | 0 | 0 |

Window-11 replay: lab_max_absolute_delta = 0.00000000000330; student_peak_max_absolute_delta = 0.00000000000000; student_segmentation_max_absolute_delta = 0.00000000000000. Absolute tolerance: 1e-10; counts, identities, null availability and flags matched.

Smartphone cohort N=21: 273 expected recordings, 269 present, 530 accepted repetitions. Complete-baseline peak ICC: n=20 straight-on and n=19 at 45°. Whole-clip holdout: 21 straight-on and 19 oblique participants have at least two usable clips. Participant9/Base2 has zero accepted repetitions; participant8 and participant9 lack Base5 and Base6. Participant2/Base5 remains included with its short-anchor review flag.

Laboratory cohort: nine subjects, 45 subject-view trials; subject6 has no matching Session0 recording. Only squats1 and primary_raw_mediapipe_vs_lab outcomes are analyzed. Angles Cam0–Cam4 = −70°, −45°, 0°, +45°, +70° are researcher-supplied, not independently specified by the inspected source/session metadata.

Angles are degrees; depth is a normalized length ratio; outside-band outcomes are fractions. Summaries use participant-balanced estimates. Brackets show the 25th–75th percentiles. NA denotes unavailable data, never zero.

## S1 — Paired perturbation-minus-baseline error

Primary knee-peak-anchored MAE deltas below; positive means the perturbation has greater error than the participant's baseline leave-one-repetition-out error. Knee curves retain included-angle values. Both phase methods, RMSE, full ranges, ties, raw exact signed-rank p-values and Holm corrections are in the data files. Tests are exploratory.

| Condition/comparison | Measurement | Median delta [IQR]; n | Increased / total |
| --- | --- | --- | --- |
| Lighting1 | right_knee | 0.145 [-1.663, 4.449]; n=21 | 12/21 |
| Lighting2 | right_knee | 1.720 [-0.727, 5.365]; n=21 | 15/21 |
| Height1 | right_knee | 2.404 [0.685, 5.582]; n=21 | 16/21 |
| Height2 | right_knee | 4.074 [0.643, 10.033]; n=21 | 19/21 |
| Baggy | right_knee | 5.057 [2.668, 8.897]; n=20 | 16/20 |
| Distance1 | right_knee | 2.550 [-0.973, 4.667]; n=21 | 14/21 |
| Distance2 | right_knee | 6.580 [2.311, 10.629]; n=21 | 20/21 |
| Lighting1 | left_knee | 0.384 [-2.190, 3.939]; n=21 | 14/21 |
| Lighting2 | left_knee | 2.568 [0.539, 4.261]; n=21 | 17/21 |
| Height1 | left_knee | 4.139 [1.771, 7.645]; n=21 | 18/21 |
| Height2 | left_knee | 3.661 [1.321, 10.151]; n=21 | 19/21 |
| Baggy | left_knee | 5.954 [1.803, 11.436]; n=20 | 18/20 |
| Distance1 | left_knee | 3.222 [0.592, 5.749]; n=21 | 17/21 |
| Distance2 | left_knee | 11.607 [7.865, 15.462]; n=21 | 20/21 |
| Lighting1 | right_hip | 1.605 [-0.705, 4.255]; n=21 | 13/21 |
| Lighting2 | right_hip | 2.929 [0.051, 4.544]; n=21 | 16/21 |
| Height1 | right_hip | 12.905 [7.328, 18.598]; n=21 | 21/21 |
| Height2 | right_hip | 8.244 [4.188, 11.438]; n=21 | 20/21 |
| Baggy | right_hip | 5.066 [1.933, 10.729]; n=20 | 17/20 |
| Distance1 | right_hip | 1.982 [-0.363, 3.827]; n=21 | 15/21 |
| Distance2 | right_hip | 4.609 [2.973, 5.995]; n=21 | 20/21 |
| Lighting1 | left_hip | 1.609 [-0.641, 3.706]; n=21 | 15/21 |
| Lighting2 | left_hip | 2.321 [0.497, 4.852]; n=21 | 17/21 |
| Height1 | left_hip | 12.558 [8.503, 18.409]; n=21 | 21/21 |
| Height2 | left_hip | 7.571 [4.748, 11.879]; n=21 | 21/21 |
| Baggy | left_hip | 5.853 [2.238, 9.388]; n=20 | 19/20 |
| Distance1 | left_hip | 3.050 [0.640, 4.942]; n=21 | 16/21 |
| Distance2 | left_hip | 8.285 [6.435, 15.213]; n=21 | 20/21 |
| Lighting1 | trunk_inclination | 0.008 [-0.049, 0.198]; n=21 | 12/21 |
| Lighting2 | trunk_inclination | 0.062 [-0.065, 0.151]; n=21 | 14/21 |
| Height1 | trunk_inclination | 0.150 [-0.003, 0.367]; n=21 | 15/21 |
| Height2 | trunk_inclination | 0.108 [-0.053, 0.242]; n=21 | 14/21 |
| Baggy | trunk_inclination | 0.121 [-0.005, 0.458]; n=20 | 15/20 |
| Distance1 | trunk_inclination | 0.379 [-0.440, 0.696]; n=21 | 13/21 |
| Distance2 | trunk_inclination | 0.381 [-0.150, 1.049]; n=21 | 12/21 |
| Lighting1 | squat_depth | 0.005 [-0.002, 0.017]; n=21 | 12/21 |
| Lighting2 | squat_depth | 0.003 [-0.004, 0.014]; n=21 | 13/21 |
| Height1 | squat_depth | 0.009 [-0.001, 0.019]; n=21 | 14/21 |
| Height2 | squat_depth | 0.026 [-0.008, 0.040]; n=21 | 15/21 |
| Baggy | squat_depth | 0.013 [0.001, 0.035]; n=20 | 15/20 |
| Distance1 | squat_depth | 0.008 [0.001, 0.017]; n=21 | 16/21 |
| Distance2 | squat_depth | 0.004 [-0.004, 0.010]; n=21 | 14/21 |
| Distance2_vs_Distance1 | right_knee | 6.222 [0.695, 8.442]; n=21 | 16/21 |
| Distance2_vs_Distance1 | left_knee | 8.486 [6.538, 9.832]; n=21 | 18/21 |
| Distance2_vs_Distance1 | right_hip | 3.203 [-0.349, 5.249]; n=21 | 14/21 |
| Distance2_vs_Distance1 | left_hip | 5.101 [1.508, 12.163]; n=21 | 17/21 |
| Distance2_vs_Distance1 | trunk_inclination | 0.452 [-0.702, 1.120]; n=21 | 11/21 |
| Distance2_vs_Distance1 | squat_depth | -0.003 [-0.012, 0.010]; n=21 | 7/21 |

## S2 — Whole-clip baseline holdout

Every held-out baseline clip is completely absent from its reference. Baseline and perturbation errors use the same reduced reference; folds receive equal weight within participants. A one-clip reference supports MAE/RMSE but no independent-clip SD-band claim.

| Condition | Measurement | Paired MAE delta [IQR]; n | Increased / total |
| --- | --- | --- | --- |
| Lighting1 | right_knee | -0.096 [-1.236, 4.764]; n=21 | 10/21 |
| Lighting1 | left_knee | 0.565 [-1.696, 3.808]; n=21 | 12/21 |
| Lighting1 | right_hip | 1.227 [-0.790, 4.215]; n=21 | 14/21 |
| Lighting1 | left_hip | 1.863 [-1.003, 3.891]; n=21 | 13/21 |
| Lighting1 | trunk_inclination | 0.052 [-0.041, 0.201]; n=21 | 13/21 |
| Lighting1 | squat_depth | 0.005 [-0.000, 0.021]; n=21 | 15/21 |
| Lighting2 | right_knee | 1.732 [-0.507, 5.102]; n=21 | 14/21 |
| Lighting2 | left_knee | 2.450 [1.056, 3.946]; n=21 | 17/21 |
| Lighting2 | right_hip | 3.010 [0.434, 4.820]; n=21 | 17/21 |
| Lighting2 | left_hip | 1.617 [0.239, 5.063]; n=21 | 17/21 |
| Lighting2 | trunk_inclination | 0.068 [-0.047, 0.176]; n=21 | 14/21 |
| Lighting2 | squat_depth | 0.004 [-0.002, 0.014]; n=21 | 14/21 |
| Height1 | right_knee | 2.437 [0.765, 5.759]; n=21 | 17/21 |
| Height1 | left_knee | 4.064 [1.995, 7.757]; n=21 | 18/21 |
| Height1 | right_hip | 12.839 [7.445, 18.829]; n=21 | 20/21 |
| Height1 | left_hip | 12.126 [8.489, 18.074]; n=21 | 20/21 |
| Height1 | trunk_inclination | 0.176 [-0.002, 0.369]; n=21 | 15/21 |
| Height1 | squat_depth | 0.012 [0.002, 0.022]; n=21 | 16/21 |
| Height2 | right_knee | 2.996 [0.981, 9.773]; n=21 | 19/21 |
| Height2 | left_knee | 3.567 [1.615, 10.225]; n=21 | 19/21 |
| Height2 | right_hip | 7.126 [4.591, 11.365]; n=21 | 20/21 |
| Height2 | left_hip | 7.646 [4.958, 12.183]; n=21 | 21/21 |
| Height2 | trunk_inclination | 0.102 [-0.016, 0.196]; n=21 | 14/21 |
| Height2 | squat_depth | 0.026 [-0.007, 0.041]; n=21 | 15/21 |
| Baggy | right_knee | 4.476 [2.880, 8.699]; n=20 | 17/20 |
| Baggy | left_knee | 5.400 [1.921, 10.415]; n=20 | 18/20 |
| Baggy | right_hip | 5.140 [1.577, 10.346]; n=20 | 17/20 |
| Baggy | left_hip | 5.656 [2.326, 9.062]; n=20 | 19/20 |
| Baggy | trunk_inclination | 0.146 [-0.013, 0.435]; n=20 | 15/20 |
| Baggy | squat_depth | 0.016 [0.003, 0.033]; n=20 | 17/20 |
| Distance1 | right_knee | 2.619 [-0.963, 4.979]; n=19 | 13/19 |
| Distance1 | left_knee | 1.550 [0.397, 5.706]; n=19 | 15/19 |
| Distance1 | right_hip | 2.911 [-0.195, 3.876]; n=19 | 13/19 |
| Distance1 | left_hip | 2.557 [0.156, 4.988]; n=19 | 14/19 |
| Distance1 | trunk_inclination | 0.297 [-0.532, 0.934]; n=19 | 13/19 |
| Distance1 | squat_depth | 0.009 [0.002, 0.017]; n=19 | 15/19 |
| Distance2 | right_knee | 6.502 [2.469, 11.637]; n=19 | 18/19 |
| Distance2 | left_knee | 10.671 [7.931, 14.862]; n=19 | 18/19 |
| Distance2 | right_hip | 4.378 [2.624, 6.391]; n=19 | 18/19 |
| Distance2 | left_hip | 8.086 [6.176, 15.161]; n=19 | 18/19 |
| Distance2 | trunk_inclination | 0.176 [-0.279, 0.984]; n=19 | 11/19 |
| Distance2 | squat_depth | 0.006 [-0.004, 0.009]; n=19 | 11/19 |

## S3 — Absolute recording-mean peak repeatability

Principal estimates use the exact complete-baseline ICC inclusion sets. Pooled within-person SD includes recording-order variation; repeatability coefficient (RC) = 2.77 × pooled SD. The all-available ≥2-clip sensitivity includes 21 straight-on and 19 oblique participants.

| Geometry | Measurement | n | Participant SD median [IQR] | Pooled sw | RC | ICC(A,1) |
| --- | --- | --- | --- | --- | --- | --- |
| straight_on | right_knee | 20 | 3.503 [1.838, 6.829]; n=20 | 6.508 | 18.026 | 0.902 |
| straight_on | left_knee | 20 | 4.356 [2.098, 7.301]; n=20 | 7.280 | 20.165 | 0.887 |
| straight_on | right_hip | 20 | 5.439 [3.202, 12.724]; n=20 | 9.364 | 25.938 | 0.839 |
| straight_on | left_hip | 20 | 5.350 [2.853, 11.449]; n=20 | 9.296 | 25.749 | 0.852 |
| straight_on | trunk_inclination | 20 | 0.468 [0.287, 0.717]; n=20 | 0.540 | 1.497 | 0.813 |
| straight_on | squat_depth | 20 | 0.010 [0.006, 0.017]; n=20 | 0.016 | 0.043 | 0.985 |
| 45_degree | right_knee | 19 | 2.092 [1.467, 2.934]; n=19 | 2.666 | 7.384 | 0.967 |
| 45_degree | left_knee | 19 | 1.850 [1.601, 3.131]; n=19 | 2.433 | 6.738 | 0.977 |
| 45_degree | right_hip | 19 | 2.284 [1.644, 2.793]; n=19 | 2.529 | 7.005 | 0.986 |
| 45_degree | left_hip | 19 | 2.210 [1.512, 2.661]; n=19 | 2.524 | 6.992 | 0.986 |
| 45_degree | trunk_inclination | 19 | 0.928 [0.641, 1.720]; n=19 | 1.349 | 3.737 | 0.971 |
| 45_degree | squat_depth | 19 | 0.011 [0.008, 0.017]; n=19 | 0.015 | 0.042 | 0.984 |

## S4 — Usability and rejection audit

Usability is accepted repetitions / 42 expected per condition. Candidate rejection reasons are multi-label and differ from review messages or missing recordings. Participant17/Lighting2 has one accepted rep, participant19/Baggy has none; all other partial/review cases are retained in the linked audit.

| Condition | Present / expected | 2 / 1 / 0 accepted-rep clips | Accepted reps | Usability % | Review clips |
| --- | --- | --- | --- | --- | --- |
| Base1 | 21/21 | 21 / 0 / 0 | 42 | 100.0 | 0 |
| Base2 | 21/21 | 20 / 0 / 1 | 40 | 95.2 | 1 |
| Base3 | 21/21 | 21 / 0 / 0 | 42 | 100.0 | 0 |
| Base4 | 21/21 | 21 / 0 / 0 | 42 | 100.0 | 0 |
| Base5 | 19/21 | 19 / 0 / 0 | 38 | 90.5 | 1 |
| Base6 | 19/21 | 19 / 0 / 0 | 38 | 90.5 | 0 |
| Lighting1 | 21/21 | 21 / 0 / 0 | 42 | 100.0 | 0 |
| Lighting2 | 21/21 | 19 / 2 / 0 | 40 | 95.2 | 2 |
| Height1 | 21/21 | 21 / 0 / 0 | 42 | 100.0 | 0 |
| Height2 | 21/21 | 20 / 1 / 0 | 41 | 97.6 | 1 |
| Baggy | 21/21 | 20 / 0 / 1 | 40 | 95.2 | 1 |
| Distance1 | 21/21 | 21 / 0 / 0 | 42 | 100.0 | 0 |
| Distance2 | 21/21 | 20 / 1 / 0 | 41 | 97.6 | 1 |

## S5 — Signed phase deviations and tempo

Participant curves average accepted repetitions before cohort medians/IQRs. Positive knee deviation means a larger included angle, not more knee flexion. Regions are descent [0,35), bottom [35,65], ascent (65,100]. Timestamps and durations depend on algorithmic repetition boundaries.

| Condition | Measurement | Descent signed deviation | Bottom signed deviation | Ascent signed deviation |
| --- | --- | --- | --- | --- |
| Height1 | right_hip | -14.161 [-19.634, -7.153]; n=21 | 5.021 [-19.063, 23.794]; n=21 | -18.903 [-27.195, -8.717]; n=21 |
| Height1 | left_hip | -14.157 [-19.758, -7.882]; n=21 | 6.078 [-26.779, 16.296]; n=21 | -18.750 [-28.026, -10.002]; n=21 |
| Distance2 | right_knee | -11.857 [-18.283, 0.365]; n=21 | -10.084 [-13.664, -8.495]; n=21 | -12.345 [-22.324, -4.120]; n=21 |
| Distance2 | left_knee | -17.751 [-23.656, -11.607]; n=21 | -11.937 [-19.976, -6.480]; n=21 | -22.378 [-26.114, -14.172]; n=21 |

| Condition | Duration delta seconds [IQR]; n | Descent-fraction delta [IQR]; n |
| --- | --- | --- |
| Lighting1 | -0.011 [-0.128, 0.206]; n=21 | 0.026 [0.006, 0.060]; n=21 |
| Lighting2 | -0.067 [-0.189, 0.100]; n=21 | 0.022 [-0.023, 0.074]; n=21 |
| Height1 | -0.056 [-0.256, 0.122]; n=21 | 0.018 [-0.034, 0.042]; n=21 |
| Height2 | -0.061 [-0.261, 0.117]; n=21 | -0.028 [-0.082, -0.009]; n=21 |
| Baggy | -0.158 [-0.286, 0.042]; n=20 | 0.022 [-0.045, 0.065]; n=20 |
| Distance1 | -0.056 [-0.206, 0.039]; n=21 | -0.044 [-0.076, 0.032]; n=21 |
| Distance2 | -0.033 [-0.094, 0.067]; n=21 | -0.011 [-0.045, 0.024]; n=21 |

## S6 — Complete two-repetition sensitivity

Restricted estimates require two accepted perturbation repetitions and two accepted repetitions in each of the three matched baseline clips. Review-marked complete recordings remain included. The table reports the largest absolute median shift across conditions and measurements, separated by metric and units.

| Phase method | Metric | Units | Maximum absolute median shift |
| --- | --- | --- | --- |
| peak_anchored | MAE | degrees | 1.455 |
| peak_anchored | MAE | normalized_length_ratio | 0.001 |
| peak_anchored | RMSE | degrees | 2.089 |
| peak_anchored | RMSE | normalized_length_ratio | 0.009 |
| peak_anchored | outside_baseline_sd_fraction | fraction | 0.084 |
| peak_anchored | paired_delta_MAE | degrees | 1.751 |
| peak_anchored | paired_delta_MAE | normalized_length_ratio | 0.008 |
| peak_anchored | paired_delta_RMSE | degrees | 1.852 |
| peak_anchored | paired_delta_RMSE | normalized_length_ratio | 0.006 |
| uniform_time | MAE | degrees | 3.158 |
| uniform_time | MAE | normalized_length_ratio | 0.009 |
| uniform_time | RMSE | degrees | 2.311 |
| uniform_time | RMSE | normalized_length_ratio | 0.001 |
| uniform_time | outside_baseline_sd_fraction | fraction | 0.062 |
| uniform_time | paired_delta_MAE | degrees | 1.889 |
| uniform_time | paired_delta_MAE | normalized_length_ratio | 0.004 |
| uniform_time | paired_delta_RMSE | degrees | 2.909 |
| uniform_time | paired_delta_RMSE | normalized_length_ratio | 0.004 |

## S7 — Nominal baseline-order drift

These are order associations, not causal evidence of fatigue or practice. Peak values are recording means; duration is mean accepted-repetition duration. Friedman tests use complete participants, with Holm correction across the 14 geometry/measurement tests.

| Geometry | Measurement | n | Clip3 − Clip1 [IQR] | Friedman p | Holm p |
| --- | --- | --- | --- | --- | --- |
| straight_on | right_knee | 20 | 1.387 [-5.003, 3.634]; n=20 | 0.21225 | 1.00000 |
| straight_on | left_knee | 20 | -1.590 [-5.014, 3.609]; n=20 | 0.24660 | 1.00000 |
| straight_on | right_hip | 20 | -2.496 [-8.205, 0.753]; n=20 | 0.11648 | 1.00000 |
| straight_on | left_hip | 20 | -4.995 [-7.030, -1.349]; n=20 | 0.00580 | 0.08119 |
| straight_on | trunk_inclination | 20 | 0.058 [-0.280, 0.621]; n=20 | 0.24660 | 1.00000 |
| straight_on | squat_depth | 20 | 0.000 [-0.009, 0.019]; n=20 | 0.28650 | 1.00000 |
| straight_on | duration | 20 | 0.008 [-0.192, 0.075]; n=20 | 0.91520 | 1.00000 |
| 45_degree | right_knee | 19 | 1.741 [-0.769, 2.885]; n=19 | 0.36788 | 1.00000 |
| 45_degree | left_knee | 19 | 0.759 [-1.739, 3.366]; n=19 | 0.53175 | 1.00000 |
| 45_degree | right_hip | 19 | 0.717 [-2.869, 3.555]; n=19 | 0.85394 | 1.00000 |
| 45_degree | left_hip | 19 | 0.967 [-3.160, 3.259]; n=19 | 0.50449 | 1.00000 |
| 45_degree | trunk_inclination | 19 | 0.781 [-1.225, 1.331]; n=19 | 0.69183 | 1.00000 |
| 45_degree | squat_depth | 19 | 0.003 [-0.014, 0.012]; n=19 | 0.85394 | 1.00000 |
| 45_degree | duration | 19 | -0.033 [-0.092, 0.025]; n=19 | 0.24146 | 1.00000 |

## L1 — Paired laboratory camera errors

The paired contrast is 0° minus the stated oblique view. Positive MAE differences mean greater straight-on error; frame metrics and repetition-level depth/peaks retain separate denominators.

| Measurement | Comparison | Median MAE difference [IQR]; n | Positive / total |
| --- | --- | --- | --- |
| left_hip | 0° minus -70° | 16.777 [12.645, 20.112]; n=9 | 8/9 |
| left_hip | 0° minus +70° | 1.997 [-3.274, 4.353]; n=9 | 6/9 |
| left_knee | 0° minus -70° | 45.768 [39.348, 51.057]; n=9 | 9/9 |
| left_knee | 0° minus +70° | 38.679 [35.110, 44.034]; n=9 | 9/9 |
| right_hip | 0° minus -70° | 9.173 [7.711, 10.675]; n=9 | 8/9 |
| right_hip | 0° minus +70° | 14.608 [9.171, 18.125]; n=9 | 9/9 |
| right_knee | 0° minus -70° | 47.894 [42.811, 49.587]; n=9 | 9/9 |
| right_knee | 0° minus +70° | 39.154 [36.936, 43.409]; n=9 | 9/9 |
| squat_depth | 0° minus -70° | 0.023 [-0.009, 0.041]; n=9 | 6/9 |
| squat_depth | 0° minus +70° | 0.023 [0.008, 0.050]; n=9 | 7/9 |
| trunk_inclination | 0° minus -70° | 18.855 [18.101, 21.821]; n=9 | 9/9 |
| trunk_inclination | 0° minus +70° | 18.451 [16.696, 19.873]; n=9 | 9/9 |

| View | Measurement | Subject MAE mean | Subject MAE median [IQR]; n |
| --- | --- | --- | --- |
| -70° | right_knee | 13.006 | 13.721 [9.212, 15.954]; n=9 |
| -70° | left_knee | 12.045 | 9.362 [8.670, 11.520]; n=9 |
| -70° | right_hip | 21.806 | 21.563 [18.957, 23.905]; n=9 |
| -70° | left_hip | 15.472 | 13.412 [11.454, 15.910]; n=9 |
| -70° | trunk_inclination | 2.357 | 2.094 [1.799, 2.680]; n=9 |
| -70° | squat_depth | 0.047 | 0.051 [0.029, 0.066]; n=9 |
| -45° | right_knee | 42.487 | 40.683 [39.601, 46.050]; n=9 |
| -45° | left_knee | 31.538 | 34.777 [26.046, 36.829]; n=9 |
| -45° | right_hip | 33.243 | 34.097 [30.901, 37.913]; n=9 |
| -45° | left_hip | 24.616 | 25.526 [20.220, 26.683]; n=9 |
| -45° | trunk_inclination | 6.815 | 6.277 [6.184, 7.286]; n=9 |
| -45° | squat_depth | 0.051 | 0.059 [0.036, 0.068]; n=9 |
| +0° | right_knee | 58.848 | 58.971 [56.827, 63.308]; n=9 |
| +0° | left_knee | 55.217 | 58.600 [54.438, 60.565]; n=9 |
| +0° | right_hip | 30.829 | 32.756 [29.632, 34.088]; n=9 |
| +0° | left_hip | 29.035 | 31.566 [27.003, 32.555]; n=9 |
| +0° | trunk_inclination | 22.163 | 20.461 [20.036, 23.592]; n=9 |
| +0° | squat_depth | 0.062 | 0.065 [0.043, 0.086]; n=9 |
| +45° | right_knee | 35.955 | 34.542 [28.211, 44.869]; n=9 |
| +45° | left_knee | 36.880 | 37.861 [31.264, 41.763]; n=9 |
| +45° | right_hip | 22.934 | 21.500 [20.728, 28.439]; n=9 |
| +45° | left_hip | 33.201 | 34.022 [32.069, 37.333]; n=9 |
| +45° | trunk_inclination | 7.954 | 7.205 [5.690, 9.747]; n=9 |
| +45° | squat_depth | 0.039 | 0.043 [0.029, 0.050]; n=9 |
| +70° | right_knee | 19.030 | 17.673 [15.767, 22.198]; n=9 |
| +70° | left_knee | 16.385 | 16.531 [12.413, 19.328]; n=9 |
| +70° | right_hip | 17.247 | 16.048 [14.937, 19.270]; n=9 |
| +70° | left_hip | 28.393 | 26.979 [21.449, 36.989]; n=9 |
| +70° | trunk_inclination | 3.768 | 3.765 [1.836, 4.875]; n=9 |
| +70° | squat_depth | 0.034 | 0.036 [0.022, 0.042]; n=9 |

## L2 — Standing shift and flexion-dependent error

Windows are reconstructed once using unchanged lab trajectories and verified against saved outcomes. First/final ten percent may include standing or an incomplete return; boundary flags remain explicit. Diagnostic regressions do not generate calibrated validity outcomes.

| View | Measurement | Standing error [IQR] | Bottom minus standing error [IQR] | Error vs flexion r [IQR] |
| --- | --- | --- | --- | --- |
| -70° | right_knee | -2.381 [-5.062, 0.090]; n=9 | -5.493 [-15.754, 1.008]; n=9 | -0.496 [-0.796, 0.157]; n=9 |
| -70° | left_knee | 3.488 [1.086, 6.497]; n=9 | 2.108 [0.510, 12.202]; n=9 | 0.103 [-0.172, 0.321]; n=9 |
| -70° | right_hip | 5.700 [-0.903, 21.078]; n=9 | 9.929 [-1.208, 18.676]; n=9 | 0.250 [-0.433, 0.367]; n=9 |
| -70° | left_hip | 18.733 [15.039, 24.279]; n=9 | -23.171 [-32.159, -18.085]; n=9 | -0.731 [-0.817, -0.630]; n=9 |
| +0° | right_knee | -54.986 [-65.002, -50.312]; n=9 | -0.043 [-4.020, 11.919]; n=9 | -0.054 [-0.247, 0.311]; n=9 |
| +0° | left_knee | -51.824 [-54.751, -43.366]; n=9 | -4.870 [-9.257, 9.311]; n=9 | -0.362 [-0.632, 0.252]; n=9 |
| +0° | right_hip | 3.264 [-0.798, 15.335]; n=9 | 26.075 [17.682, 42.921]; n=9 | 0.835 [0.611, 0.879]; n=9 |
| +0° | left_hip | -0.162 [-3.301, 8.916]; n=9 | 39.673 [31.673, 44.203]; n=9 | 0.861 [0.769, 0.906]; n=9 |
| +70° | right_knee | -0.163 [-2.943, 4.614]; n=9 | -20.706 [-28.302, -13.588]; n=9 | -0.717 [-0.893, -0.352]; n=9 |
| +70° | left_knee | -7.512 [-15.419, -4.826]; n=9 | 0.007 [-15.070, 13.383]; n=9 | -0.119 [-0.567, 0.134]; n=9 |
| +70° | right_hip | 20.078 [10.812, 28.467]; n=9 | -11.306 [-15.433, 3.401]; n=9 | -0.235 [-0.264, 0.188]; n=9 |
| +70° | left_hip | 22.139 [2.785, 33.411]; n=9 | -11.399 [-20.671, 23.564]; n=9 | -0.167 [-0.511, 0.672]; n=9 |

## L3 — Fixed-offset common-time sensitivity

All 45 offsets and fit/score ranges are tabulated. Common intervals retain each camera's original samples; identical duration does not imply identical timestamp grids. Peak/depth sensitivity retains only fully contained original events and original anchors.

| Comparison | Measurement | Ascending MAE view ranking preserved | Subject paired directions preserved / available |
| --- | --- | --- | --- |
| all_five_views | left_hip | True | 0−-70: 9/9; 0−-45: 9/9; 0−+45: 9/9; 0−+70: 9/9 |
| all_five_views | left_knee | True | 0−-70: 9/9; 0−-45: 9/9; 0−+45: 9/9; 0−+70: 9/9 |
| all_five_views | right_hip | True | 0−-70: 9/9; 0−-45: 9/9; 0−+45: 9/9; 0−+70: 8/9 |
| all_five_views | right_knee | True | 0−-70: 9/9; 0−-45: 9/9; 0−+45: 9/9; 0−+70: 9/9 |
| all_five_views | squat_depth | True | 0−-70: 9/9; 0−-45: 9/9; 0−+45: 9/9; 0−+70: 9/9 |
| all_five_views | trunk_inclination | True | 0−-70: 9/9; 0−-45: 9/9; 0−+45: 9/9; 0−+70: 9/9 |
| zero_vs_minus70 | left_hip | True | 0−-70: 9/9 |
| zero_vs_minus70 | left_knee | True | 0−-70: 9/9 |
| zero_vs_minus70 | right_hip | True | 0−-70: 9/9 |
| zero_vs_minus70 | right_knee | True | 0−-70: 9/9 |
| zero_vs_minus70 | squat_depth | True | 0−-70: 9/9 |
| zero_vs_minus70 | trunk_inclination | True | 0−-70: 9/9 |
| zero_vs_plus70 | left_hip | True | 0−+70: 9/9 |
| zero_vs_plus70 | left_knee | True | 0−+70: 9/9 |
| zero_vs_plus70 | right_hip | True | 0−+70: 8/9 |
| zero_vs_plus70 | right_knee | True | 0−+70: 9/9 |
| zero_vs_plus70 | squat_depth | True | 0−+70: 9/9 |
| zero_vs_plus70 | trunk_inclination | True | 0−+70: 9/9 |

## L4 — Peak-depth bias and reference-range audit

Depth is a matched-repetition peak ratio, not a continuous frame metric. Trial direction uses mean signed depth error. Range–nRMSE correlations are descriptive; pooled views are repeated observations from the same nine subjects.

| View | Trials / reps | Underestimated trials / reps | Bias median [IQR] | Lab range median [IQR] | Range–nRMSE Spearman r |
| --- | --- | --- | --- | --- | --- |
| all_views | 45 / 140 | 44 / 136 | -0.047 [-0.064, -0.029]; n=45 | 0.031 [0.017, 0.032]; n=45 | -0.531 |
| Cam0 | 9 / 28 | 9 / 28 | -0.051 [-0.066, -0.029]; n=9 | 0.031 [0.023, 0.032]; n=9 | -0.683 |
| Cam1 | 9 / 28 | 9 / 28 | -0.059 [-0.068, -0.036]; n=9 | 0.031 [0.017, 0.032]; n=9 | -0.583 |
| Cam2 | 9 / 28 | 9 / 28 | -0.065 [-0.086, -0.043]; n=9 | 0.031 [0.024, 0.032]; n=9 | -0.483 |
| Cam3 | 9 / 28 | 8 / 25 | -0.043 [-0.050, -0.029]; n=9 | 0.031 [0.017, 0.031]; n=9 | -0.500 |
| Cam4 | 9 / 28 | 9 / 27 | -0.036 [-0.042, -0.022]; n=9 | 0.031 [0.017, 0.031]; n=9 | -0.633 |

## Participant spread and leave-one-participant-out influence

All omissions keep a person's recordings/views together. Student estimates are recomputed for each of 21 omissions; lab estimates for each of nine subject omissions. ICC remains a cohort statistic; its LOO distribution is not a distribution of participant-specific ICCs.

| Student estimate | Measurement | Full estimate | LOO min–max | Largest absolute shift | Influential IDs |
| --- | --- | --- | --- | --- | --- |
| cohort_peak_ICC straight_on | right_knee | 0.902 | 0.876–0.923 | 0.026 | participant19 |
| cohort_peak_ICC straight_on | left_knee | 0.887 | 0.821–0.911 | 0.065 | participant19 |
| cohort_peak_ICC straight_on | right_hip | 0.839 | 0.813–0.868 | 0.029 | participant20 |
| cohort_peak_ICC straight_on | left_hip | 0.852 | 0.810–0.877 | 0.042 | participant19 |
| cohort_peak_ICC straight_on | trunk_inclination | 0.813 | 0.760–0.834 | 0.053 | participant13 |
| cohort_peak_ICC straight_on | squat_depth | 0.985 | 0.977–0.990 | 0.008 | participant7 |
| cohort_peak_ICC 45_degree | right_knee | 0.967 | 0.929–0.975 | 0.038 | participant19 |
| cohort_peak_ICC 45_degree | left_knee | 0.977 | 0.971–0.980 | 0.007 | participant19 |
| cohort_peak_ICC 45_degree | right_hip | 0.986 | 0.980–0.988 | 0.006 | participant5 |
| cohort_peak_ICC 45_degree | left_hip | 0.986 | 0.978–0.990 | 0.008 | participant5 |
| cohort_peak_ICC 45_degree | trunk_inclination | 0.971 | 0.963–0.976 | 0.007 | participant2 |
| cohort_peak_ICC 45_degree | squat_depth | 0.984 | 0.975–0.988 | 0.009 | participant7 |
| S1_paired_delta Distance2 | left_knee | 11.607 | 11.006–11.947 | 0.601 | participant1, participant2, participant3, participant4, participant5, participant6, participant8, participant15, participant18, participant19 |
| S1_paired_delta Distance2 | right_knee | 6.580 | 6.492–6.796 | 0.216 | participant2, participant3, participant4, participant7, participant8, participant13, participant14, participant17, participant20, participant21 |
| S1_paired_delta Height1 | left_hip | 12.558 | 12.426–13.093 | 0.535 | participant1, participant2, participant3, participant4, participant6, participant17, participant18, participant19, participant20, participant21 |
| S1_paired_delta Height1 | right_hip | 12.905 | 12.775–13.252 | 0.346 | participant2, participant3, participant4, participant6, participant8, participant11, participant18, participant19, participant20, participant21 |
| S2_holdout_delta Distance2 | left_knee | 10.671 | 10.043–11.562 | 0.891 | participant7, participant10, participant11, participant13, participant14, participant16, participant17, participant20, participant21 |
| S2_holdout_delta Distance2 | right_knee | 6.502 | 6.363–7.470 | 0.969 | participant2, participant3, participant4, participant7, participant13, participant14, participant17, participant20, participant21 |
| S2_holdout_delta Height1 | left_hip | 12.126 | 12.011–12.462 | 0.336 | participant1, participant2, participant3, participant4, participant6, participant17, participant18, participant19, participant20, participant21 |
| S2_holdout_delta Height1 | right_hip | 12.839 | 12.670–13.051 | 0.212 | participant2, participant3, participant4, participant6, participant8, participant11, participant18, participant19, participant20, participant21 |

| Lab estimate | Measurement | Full estimate | LOO min–max | Influential subjects |
| --- | --- | --- | --- | --- |
| Cam2_minus_Cam0 mean | left_hip | 13.563 | 12.682–16.835 | subject8 |
| Cam2_minus_Cam0 median | left_hip | 16.777 | 16.267–17.436 | subject5, subject8, subject9, subject11 |
| Cam2_minus_Cam0 mean | left_knee | 43.172 | 41.717–45.742 | subject9 |
| Cam2_minus_Cam0 median | left_knee | 45.768 | 45.624–46.019 | subject2, subject5, subject8, subject9 |
| Cam2_minus_Cam0 mean | right_hip | 9.023 | 7.940–10.300 | subject9 |
| Cam2_minus_Cam0 median | right_hip | 9.173 | 8.509–9.306 | subject2, subject3, subject5, subject10 |
| Cam2_minus_Cam0 mean | right_knee | 45.842 | 45.060–47.138 | subject9 |
| Cam2_minus_Cam0 median | right_knee | 47.894 | 46.232–47.978 | subject7, subject8, subject10, subject11 |
| Cam2_minus_Cam0 mean | squat_depth | 0.014 | 0.011–0.022 | subject2 |
| Cam2_minus_Cam0 median | squat_depth | 0.023 | 0.023–0.023 | subject2, subject8, subject9, subject11 |
| Cam2_minus_Cam0 mean | trunk_inclination | 19.806 | 18.537–20.719 | subject2 |
| Cam2_minus_Cam0 median | trunk_inclination | 18.855 | 18.611–19.007 | subject2, subject8, subject10, subject11 |

## C1 — Laboratory smoothing sensitivity

Only landmark filtering changes. Offsets, scored frames, lab signals, events and anchor indices remain fixed. Values below are means of each subject's five-view mean, equally weighted across nine subjects.

| Filter | right_knee | left_knee | right_hip | left_hip | trunk_inclination | squat_depth |
| --- | --- | --- | --- | --- | --- | --- |
| unsmoothed | 33.834 | 30.404 | 25.196 | 26.137 | 8.613 | 0.046 |
| savgol_w7_p2 | 33.854 | 30.406 | 25.205 | 26.139 | 8.612 | 0.047 |
| savgol_w11_p2_locked | 33.865 | 30.413 | 25.212 | 26.144 | 8.611 | 0.047 |
| savgol_w15_p2 | 33.870 | 30.417 | 25.224 | 26.151 | 8.612 | 0.046 |

## C2 — Smartphone smoothing sensitivity

Layer A fixes accepted windows and anchor frames but recomputes source-specific upright medians per filter. ICC inclusion remains n=20/n=19. Layer B replays the exact unchanged segmenter, allowing decisions to change without altering saved decisions.

| Filter | Geometry | right_knee | left_knee | right_hip | left_hip | trunk_inclination | squat_depth |
| --- | --- | --- | --- | --- | --- | --- | --- |
| unsmoothed | straight_on | 0.885 | 0.859 | 0.822 | 0.839 | 0.812 | 0.985 |
| unsmoothed | 45_degree | 0.962 | 0.978 | 0.986 | 0.986 | 0.970 | 0.985 |
| savgol_w7_p2 | straight_on | 0.896 | 0.882 | 0.831 | 0.846 | 0.812 | 0.985 |
| savgol_w7_p2 | 45_degree | 0.964 | 0.977 | 0.985 | 0.986 | 0.970 | 0.985 |
| savgol_w11_p2_locked | straight_on | 0.902 | 0.887 | 0.839 | 0.852 | 0.813 | 0.985 |
| savgol_w11_p2_locked | 45_degree | 0.967 | 0.977 | 0.986 | 0.986 | 0.971 | 0.984 |
| savgol_w15_p2 | straight_on | 0.906 | 0.884 | 0.829 | 0.842 | 0.817 | 0.985 |
| savgol_w15_p2 | 45_degree | 0.967 | 0.977 | 0.986 | 0.985 | 0.972 | 0.984 |

| Filter | Accepted reps | Change from locked 530 | No pre-descent plateau candidates | Insufficient excursion candidates |
| --- | --- | --- | --- | --- |
| unsmoothed | 520 | -10 | 12 | 4 |
| savgol_w7_p2 | 527 | -3 | 7 | 4 |
| savgol_w11_p2_locked | 530 | 0 | 4 | 4 |
| savgol_w15_p2 | 532 | 2 | 2 | 3 |

## Data and figures

Every JSON contains detailed records, denominators and available-case summaries. CSV companions provide analysis tables. Relative links below resolve from this summary.

### student_cohort

- [absolute_peak_repeatability.csv](student_cohort/absolute_peak_repeatability.csv)
- [absolute_peak_repeatability.json](student_cohort/absolute_peak_repeatability.json)
- [paired_condition_deltas.csv](student_cohort/paired_condition_deltas.csv)
- [paired_condition_deltas.json](student_cohort/paired_condition_deltas.json)
- [participant_spread_and_loo.json](student_cohort/participant_spread_and_loo.json)
- [phase_and_tempo_diagnostics.csv](student_cohort/phase_and_tempo_diagnostics.csv)
- [phase_and_tempo_diagnostics.json](student_cohort/phase_and_tempo_diagnostics.json)
- [sensitivity_complete_reps_and_drift.json](student_cohort/sensitivity_complete_reps_and_drift.json)
- [usability_by_condition.csv](student_cohort/usability_by_condition.csv)
- [usability_by_condition.json](student_cohort/usability_by_condition.json)
- [whole_clip_holdout.csv](student_cohort/whole_clip_holdout.csv)
- [whole_clip_holdout.json](student_cohort/whole_clip_holdout.json)

### lab_validation

- [common_scored_time_check.json](lab_validation/common_scored_time_check.json)
- [depth_bias_and_ranges.csv](lab_validation/depth_bias_and_ranges.csv)
- [depth_bias_and_ranges.json](lab_validation/depth_bias_and_ranges.json)
- [paired_camera_errors.csv](lab_validation/paired_camera_errors.csv)
- [paired_camera_errors.json](lab_validation/paired_camera_errors.json)
- [participant_spread_and_loo.json](lab_validation/participant_spread_and_loo.json)
- [straight_on_phase_diagnostics.json](lab_validation/straight_on_phase_diagnostics.json)

### smoothing_sensitivity

- [lab_smoothing_sensitivity.csv](smoothing_sensitivity/lab_smoothing_sensitivity.csv)
- [lab_smoothing_sensitivity.json](smoothing_sensitivity/lab_smoothing_sensitivity.json)
- [student_smoothing_sensitivity.csv](smoothing_sensitivity/student_smoothing_sensitivity.csv)
- [student_smoothing_sensitivity.json](smoothing_sensitivity/student_smoothing_sensitivity.json)

### figures

- [lab_depth_bias_and_range.png](figures/lab_depth_bias_and_range.png)
- [lab_paired_camera_errors.png](figures/lab_paired_camera_errors.png)
- [lab_paired_camera_errors_companion.png](figures/lab_paired_camera_errors_companion.png)
- [lab_straight_on_vs_oblique_curves.png](figures/lab_straight_on_vs_oblique_curves.png)
- [smoothing_sensitivity_comparison.png](figures/smoothing_sensitivity_comparison.png)
- [student_signed_phase_deviations.png](figures/student_signed_phase_deviations.png)
- [student_signed_phase_deviations_overview.png](figures/student_signed_phase_deviations_overview.png)

## Figure estimands and sample sizes

- `figures/student_signed_phase_deviations.png`: repetition signed deviations are averaged within each student; the curve is the participant median and shading is the participant IQR (n=21 for these focused panels).
- `figures/student_signed_phase_deviations_overview.png`: the same aggregation across all seven perturbations; available pointwise sample sizes are in the phase JSON.
- `figures/lab_paired_camera_errors.png` and its companion: each connected line is one laboratory subject (n=9); frame-angle and repetition-depth estimands retain separate units.
- `figures/lab_straight_on_vs_oblique_curves.png`: repetitions are averaged within subjects first (n=9). Left panels show pointwise participant medians for each source/view; right panels show participant median paired signed error and IQR. The median of paired errors need not equal the difference of source medians.
- `figures/lab_depth_bias_and_range.png`: subject lines show trial mean signed peak-depth error and laboratory peak-depth range; the scatter contains 45 repeated-subject trial observations from nine subjects.
- `figures/smoothing_sensitivity_comparison.png`: laboratory lines are camera-specific means across nine subjects; student ICCs use fixed n=20/n=19 inclusion sets, while acceptance bars replay all 269 available recordings. Greater acceptance alone does not establish that additional algorithmic detections are valid squats.

All new inferential tests are exploratory. Camera-angle labels use the researcher-confirmed mapping. Individual fixed-window angular peaks changed by as much as 17.671 degrees without smoothing; small group-average or ICC changes do not imply every individual peak is insensitive to filtering.

## Public-release verification

The tables above retain the frozen secondary-analysis values. Private workspace inventories are omitted. Historical test counts describe the original execution; use the README commands for current public tests. Verify distributed bytes with [release_checksums.sha256](../../release_checksums.sha256).
