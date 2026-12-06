# Session B v2 manuscript results

Completed prepare, pilot, run and finalize under coordinate_representation_v2. Agreement remains the frozen 42 retained laboratory pairs; all 45 videos received fresh extraction/parity verification.

Session A: all_three_subject2_views_verified=true; all_45_pairs_cycle_identity_verified=false; corrected_45_manifest=null. No corrected 45-pair agreement results were generated.

## Fixed scoring support

| Nominal view | Pairs | Scored frames | Repetition-view windows |
|---|---:|---:|---:|
| -70 | 9 | 4774 | 28 |
| -45 | 8 | 4433 | 25 |
| 0 | 9 | 4766 | 28 |
| 45 | 8 | 4437 | 25 |
| 70 | 8 | 4450 | 25 |
| Overall | 42 | 22860 | 131 |

Every one of the fourteen eligible definitions uses exactly this support. Camera-balanced values are equal means of five camera-specific participant means, matching Table 2 weighting. RMSE and correlation are averaged trial metrics, not pooled-frame metrics.

## Method 1 parity

At atol=1e-12, rtol=0: maximum angle/trial-metric difference 2.8421709430404007e-14; view-summary difference 1.4210854715202004e-14; camera-balanced difference 7.1054273576010019e-15. Five continuous angular outcomes reproduce the frozen Table 2/S1 source outputs. Squat depth is unchanged and was not redefined. Carbon-copy timing offsets and windows were retained, including their known timing limitations.

## Fresh extraction parity

| Subject 2 view | Saved / decoded frames | NaN masks | XYZ max / median | Visibility max / median |
|---|---:|---|---:|---:|
| Cam0 | 471 / 471 | exact | 1.11e-16 / 0 | 1.11e-16 / 0 |
| Cam1 | 471 / 471 | exact | 2.22e-16 / 0 | 1.11e-16 / 0 |
| Cam2 | 471 / 471 | exact | 2.22e-16 / 0 | 1.11e-16 / 0 |
| Cam3 | 471 / 471 | exact | 2.22e-16 / 0 | 1.11e-16 / 0 |
| Cam4 | 471 / 471 | exact | 1.11e-16 / 0 | 1.11e-16 / 0 |

All 45 videos passed, preserving 34195 decoded frames. Maximum XYZ difference 2.22e-16; maximum visibility difference 1.11e-16. All median differences are zero. Counts, IDs, portrait dimensions, detection flags and NaN masks agree exactly. AVI header counts are not substituted for actual decoding.

## Coordinate comparison: frozen 42 pairs

Cells are **MAE / RMSE / signed bias / Pearson r**. Angular values are degrees; signed bias is MediaPipe minus laboratory. Knee values are included angles (straight knee = 180 degrees). Hip values are shoulder-hip-knee geometric flexion proxies, not anatomical joint rotations.

| Outcome | Nominal view | Image 3D | Image 2D | World 3D |
|---|---|---|---|---|
| Right knee | Balanced | 33.96 / 36.39 / -32.58 / 0.974 | 17.82 / 20.86 / 17.35 / 0.974 | 7.44 / 8.86 / -2.01 / 0.986 |
| Right knee | -70 | 13.01 / 15.41 / -10.30 / 0.962 | 7.25 / 8.35 / 6.73 / 0.992 | 4.88 / 5.83 / -1.75 / 0.988 |
| Right knee | -45 | 44.42 / 45.51 / -44.42 / 0.984 | 25.84 / 30.47 / 25.82 / 0.988 | 8.04 / 9.76 / -4.40 / 0.987 |
| Right knee | 0 | 58.85 / 59.60 / -58.85 / 0.965 | 38.06 / 44.96 / 38.06 / 0.899 | 10.16 / 11.71 / -6.66 / 0.980 |
| Right knee | 45 | 34.84 / 39.24 / -34.08 / 0.976 | 12.86 / 14.32 / 12.72 / 0.994 | 7.00 / 8.34 / 1.56 / 0.986 |
| Right knee | 70 | 18.67 / 22.19 / -15.24 / 0.981 | 5.10 / 6.21 / 3.41 / 0.996 | 7.10 / 8.65 / 1.21 / 0.989 |
| Left knee | Balanced | 30.38 / 32.94 / -26.96 / 0.975 | 18.33 / 21.25 / 17.80 / 0.975 | 9.00 / 10.64 / 1.00 / 0.985 |
| Left knee | -70 | 12.04 / 14.11 / 1.05 / 0.964 | 6.22 / 7.40 / 4.75 / 0.992 | 9.19 / 10.96 / 5.89 / 0.986 |
| Left knee | -45 | 30.88 / 36.37 / -30.62 / 0.980 | 12.67 / 14.00 / 12.26 / 0.995 | 6.91 / 8.09 / -1.35 / 0.988 |
| Left knee | 0 | 55.22 / 56.12 / -55.22 / 0.968 | 36.10 / 42.93 / 35.88 / 0.918 | 10.63 / 12.89 / -7.61 / 0.980 |
| Left knee | 45 | 37.58 / 39.25 / -37.58 / 0.990 | 26.27 / 30.43 / 25.97 / 0.975 | 8.31 / 9.82 / 1.34 / 0.980 |
| Left knee | 70 | 16.18 / 18.84 / -12.45 / 0.973 | 10.38 / 11.50 / 10.17 / 0.994 | 9.96 / 11.45 / 6.73 / 0.990 |
| Right geometric hip proxy | Balanced | 24.74 / 27.93 / 23.14 / 0.970 | 21.71 / 25.29 / -21.41 / 0.972 | 11.59 / 12.96 / -9.65 / 0.988 |
| Right geometric hip proxy | -70 | 21.81 / 24.31 / 20.34 / 0.958 | 11.30 / 12.41 / -10.88 / 0.996 | 8.62 / 9.77 / -6.17 / 0.995 |
| Right geometric hip proxy | -45 | 33.54 / 36.15 / 33.35 / 0.981 | 33.30 / 38.42 / -33.28 / 0.941 | 15.55 / 16.51 / -15.55 / 0.993 |
| Right geometric hip proxy | 0 | 30.83 / 36.31 / 29.82 / 0.971 | 39.09 / 47.61 / -39.09 / 0.937 | 17.01 / 18.62 / -16.92 / 0.985 |
| Right geometric hip proxy | 45 | 21.70 / 24.91 / 19.13 / 0.980 | 15.80 / 17.16 / -15.79 / 0.991 | 10.60 / 12.40 / -8.89 / 0.981 |
| Right geometric hip proxy | 70 | 15.80 / 17.96 / 13.05 / 0.961 | 9.08 / 10.88 / -8.01 / 0.996 | 6.18 / 7.49 / -0.70 / 0.986 |
| Left geometric hip proxy | Balanced | 25.54 / 28.76 / 21.85 / 0.968 | 21.47 / 24.55 / -21.14 / 0.978 | 8.30 / 9.79 / -6.41 / 0.990 |
| Left geometric hip proxy | -70 | 15.47 / 17.67 / 5.00 / 0.937 | 9.42 / 11.38 / -8.17 / 0.996 | 9.56 / 10.50 / -8.39 / 0.996 |
| Left geometric hip proxy | -45 | 23.41 / 27.46 / 21.58 / 0.977 | 15.01 / 15.90 / -14.99 / 0.993 | 8.24 / 9.45 / -6.19 / 0.993 |
| Left geometric hip proxy | 0 | 29.04 / 34.96 / 26.81 / 0.974 | 37.11 / 45.02 / -37.11 / 0.962 | 6.70 / 8.50 / -4.77 / 0.988 |
| Left geometric hip proxy | 45 | 32.68 / 34.07 / 32.59 / 0.987 | 31.96 / 35.80 / -31.96 / 0.943 | 9.01 / 11.12 / -7.05 / 0.978 |
| Left geometric hip proxy | 70 | 27.13 / 29.63 / 23.29 / 0.967 | 13.83 / 14.65 / -13.50 / 0.996 | 8.01 / 9.39 / -5.66 / 0.994 |

## Equivalent trunk comparison

The orthographic camera-plane vector reference rotates raw laboratory shoulder-midpoint minus HJC-midpoint vectors: v_cam = R_camera @ Q @ v_lab; angle = degrees(atan2(abs(v_cam_x), -v_cam_y)). Q is the inverse of OpenCap backWall Ry(90) followed by Rz(180):

```text
 0  0 -1
 0 -1  0
-1  0  0
```

The source convention is pinned to OpenCap commit e5d29f12e725a2e14e6e4e85617834685f738753. It passes all 45 exact-gravity and nine Cam2 chirality checks, with minimum gravity upward cosine 0.99243853598624743. This is a qualified source-convention sensitivity, not proof of the archive's complete historical registration. The unspecified origin translation is unused. Perspective, focal scaling and distortion differences remain; this is not pinhole endpoint projection. No fitted corrections or standing-offset subtraction were applied.

Cells use the same MAE / RMSE / signed bias / r format.

| Nominal view | Original 2D video versus 3D lab | Orthographic camera-plane vector |
|---|---|---|
| Balanced | 8.27 / 10.02 / -7.47 / 0.886 | 2.34 / 2.87 / 0.18 / 0.914 |
| -70 | 2.36 / 2.91 / -0.31 / 0.995 | 2.71 / 3.26 / 0.64 / 0.995 |
| -45 | 6.26 / 7.32 / -6.06 / 0.988 | 2.77 / 3.37 / 0.79 / 0.990 |
| 0 | 22.16 / 27.55 / -22.13 / 0.477 | 1.86 / 2.33 / -1.28 / 0.600 |
| 45 | 7.43 / 8.67 / -7.21 / 0.979 | 2.14 / 2.67 / 0.25 / 0.990 |
| 70 | 3.12 / 3.66 / -1.61 / 0.992 | 2.20 / 2.72 / 0.52 / 0.995 |

**3D world-trunk agreement is withheld**: MediaPipe-world axes were not independently registered to laboratory gravity. Rotation-invariant world knee and hip-proxy angles remain eligible. Calibrated gravity tilt ranges from 0.478 to 7.050 degrees. Standing trunk lean is not used as a substitute for exact gravity.

| Subject 2 camera | Pitch component | Roll component | Total gravity tilt |
|---|---:|---:|---:|
| Cam0 | -6.366 | 3.056 | 7.050 |
| Cam1 | 1.719 | -0.228 | 1.734 |
| Cam2 | -1.345 | 0.694 | 1.514 |
| Cam3 | -3.078 | -0.831 | 3.188 |
| Cam4 | -5.396 | 1.712 | 5.659 |

Pitch=atan2(g_z,-g_y), roll=atan2(g_x,-g_y), tilt=acos(-g_y), for g=R_camera @ Q @ laboratory +Y. These are defined gravity-tilt components, not unspecified Euler angles. Full 45-camera diagnostics are in camera_gravity_diagnostics.csv.

**Subject 8 exception:** physical optical-axis order is reversed. Original nominal groups and all contrasts are preserved, using each camera's own calibration. Optical-axis yaw is not participant-centred camera-location azimuth.

Independent Subject 2 checkerboard reprojection means with stored distortion were 0.565-0.606 px, versus 1.196-4.715 px without distortion; no MediaPipe or extrinsic refitting was involved. All 471 synchronized Cam2 frames were pixel-identical to original frames j+84 under sequential decoding. Random AVI seeking is unreliable for this comparison and is not used by extraction. Public checkerboard numerical evidence is saved separately; diagnostic video images remain optional local-only.

## Paired camera contrasts

Cells are median [q25, q75] degrees; positive-count/paired-n. Positive means larger MAE at nominal 0 degrees. All individual paired values and mean/median/quartile statistics are retained in coordinate_paired_values and coordinate_paired_contrasts CSV/JSON files.

| Outcome / definition | 0 minus -70 | 0 minus -45 | 0 minus +45 | 0 minus +70 |
|---|---|---|---|---|
| Right knee / Image 3D | 47.89 [42.81, 49.59]; 9/9 | 16.40 [10.61, 19.82]; 8/8 | 24.03 [19.92, 27.66]; 8/8 | 39.26 [37.79, 43.74]; 8/8 |
| Right knee / Image 2D | 30.05 [28.73, 35.78]; 9/9 | 12.07 [10.38, 16.73]; 7/8 | 26.58 [25.20, 27.94]; 8/8 | 34.37 [33.21, 36.41]; 8/8 |
| Right knee / World 3D | 7.24 [2.46, 8.09]; 8/9 | 2.52 [1.05, 3.75]; 6/8 | 3.06 [1.51, 5.36]; 7/8 | 5.32 [0.36, 6.10]; 6/8 |
| Left knee / Image 3D | 45.77 [39.35, 51.06]; 9/9 | 23.36 [20.13, 28.41]; 8/8 | 15.06 [8.79, 25.26]; 8/8 | 38.64 [34.49, 44.57]; 8/8 |
| Left knee / Image 2D | 32.91 [28.51, 34.96]; 9/9 | 25.70 [22.73, 27.14]; 8/8 | 13.43 [8.69, 17.19]; 7/8 | 28.40 [24.81, 32.07]; 8/8 |
| Left knee / World 3D | 1.94 [-1.16, 3.70]; 6/9 | 3.90 [2.41, 5.98]; 8/8 | 2.86 [0.47, 4.94]; 7/8 | 2.44 [-1.40, 4.41]; 5/8 |
| Right geometric hip proxy / Image 3D | 9.17 [7.71, 10.67]; 8/9 | -4.81 [-5.63, -2.41]; 2/8 | 9.61 [6.30, 12.17]; 7/8 | 16.32 [10.06, 18.67]; 8/8 |
| Right geometric hip proxy / Image 2D | 29.93 [26.70, 31.06]; 9/9 | 3.78 [-1.87, 6.73]; 5/8 | 24.17 [19.05, 26.95]; 8/8 | 30.72 [27.61, 32.44]; 8/8 |
| Right geometric hip proxy / World 3D | 8.08 [6.99, 10.36]; 9/9 | 0.69 [-1.89, 3.66]; 5/8 | 6.45 [5.25, 7.41]; 8/8 | 9.66 [8.28, 12.30]; 8/8 |
| Left geometric hip proxy / Image 3D | 16.78 [12.65, 20.11]; 8/9 | 3.21 [2.49, 7.54]; 7/8 | -6.06 [-7.22, -0.17]; 2/8 | 2.50 [0.23, 4.65]; 6/8 |
| Left geometric hip proxy / Image 2D | 28.64 [25.16, 29.04]; 9/9 | 21.78 [20.29, 23.75]; 8/8 | 3.36 [-1.33, 10.82]; 6/8 | 22.53 [19.68, 25.28]; 8/8 |
| Left geometric hip proxy / World 3D | -2.79 [-3.84, -0.15]; 2/9 | -1.44 [-3.10, 1.10]; 3/8 | -2.43 [-4.97, 0.48]; 3/8 | -1.34 [-4.51, 1.10]; 3/8 |
| Trunk / Original trunk | 18.86 [18.10, 21.82]; 9/9 | 14.29 [12.70, 16.20]; 8/8 | 14.17 [12.13, 15.48]; 8/8 | 18.39 [15.64, 19.24]; 8/8 |
| Trunk / Orthographic trunk | -1.21 [-1.61, -1.08]; 1/9 | -1.41 [-1.62, -1.03]; 0/8 | -1.20 [-1.52, -0.28]; 1/8 | -0.90 [-1.36, -0.61]; 1/8 |

## Rankings and standing-versus-bottom bias

Frontal disadvantage is not universal across representations. Image 2D retains larger frontal MAEs for all four joint/proxy outcomes. World knees retain the highest frontal mean MAE, but much smaller and less unanimous paired penalties. World left hip proxy changes to lowest frontal mean MAE, while world right hip proxy remains highest frontally. Original trunk ranks frontal worst; the orthographic reference ranks it best. Thus absolute magnitudes, detailed view rankings, and interpretation change.

| Outcome / definition | Nominal views, lowest to highest mean MAE | Frontal rank (1=best) |
|---|---|---:|
| Right knee / Image 3D | -70, 70, 45, -45, 0 | 5 |
| Right knee / Image 2D | 70, -70, 45, -45, 0 | 5 |
| Right knee / World 3D | -70, 45, 70, -45, 0 | 5 |
| Left knee / Image 3D | -70, 70, -45, 45, 0 | 5 |
| Left knee / Image 2D | -70, 70, -45, 45, 0 | 5 |
| Left knee / World 3D | -45, 45, -70, 70, 0 | 5 |
| Right geometric hip proxy / Image 3D | 70, 45, -70, 0, -45 | 4 |
| Right geometric hip proxy / Image 2D | 70, -70, 45, -45, 0 | 5 |
| Right geometric hip proxy / World 3D | 70, -70, 45, -45, 0 | 5 |
| Left geometric hip proxy / Image 3D | -70, -45, 70, 0, 45 | 4 |
| Left geometric hip proxy / Image 2D | -70, 70, -45, 45, 0 | 5 |
| Left geometric hip proxy / World 3D | 0, 70, -45, 45, -70 | 1 |
| Trunk / Original trunk | -70, 70, -45, 45, 0 | 5 |
| Trunk / Orthographic trunk | 0, 45, 70, -70, -45 | 1 |

The next table is camera-balanced mean signed error at saved upright anchors versus frozen laboratory-derived bottoms. Repetitions are averaged within participant before camera balancing; all 131 repetition-view windows are retained. Negative knee included-angle bias represents apparent flexion, not reduced flexion.

| Outcome / definition | Standing-anchor bias | Bottom bias |
|---|---:|---:|
| Right knee / Image 3D | -23.97 | -33.79 |
| Right knee / Image 2D | 6.88 | 27.85 |
| Right knee / World 3D | -7.01 | 0.56 |
| Left knee / Image 3D | -20.45 | -27.83 |
| Left knee / Image 2D | 7.16 | 28.90 |
| Left knee / World 3D | -9.56 | 8.68 |
| Right geometric hip proxy / Image 3D | 11.27 | 26.62 |
| Right geometric hip proxy / Image 2D | -11.84 | -30.54 |
| Right geometric hip proxy / World 3D | -7.66 | -8.07 |
| Left geometric hip proxy / Image 3D | 17.40 | 23.71 |
| Left geometric hip proxy / Image 2D | -13.37 | -28.48 |
| Left geometric hip proxy / World 3D | -2.78 | -6.96 |
| Trunk / Original trunk | -1.64 | -12.20 |
| Trunk / Orthographic trunk | -0.31 | 1.92 |

The scaled-image 3D knee standing offset is substantially reduced with world coordinates, but is not eliminated. Image 2D changes the knee bias sign and increases bottom disagreement. Hip-proxy bias switches from positive with scaled-image 3D to negative with 2D/world representations. Original trunk bottom underestimation is largely removed by the equivalent camera-plane reference. These are coordinate/reference sensitivities under unchanged frozen timing, not a timing correction.

## Publication artwork

lab_coordinate_comparison_publication.png: 1833 x 2280 px; 6.11 x 7.60 inches; nominal 300 DPI (PNG pHYs metadata [299.9994, 299.9994]); bbox_inches=None. DejaVu Sans, 9-point ticks/legends and minimum text, 10-point axes/panel titles. Zero measured visible-text clipping and overlap. All 30 plotted series replay from saved numerical tables. Left panels retain bilateral outcomes; knee/hip full-cycle panels use the prespecified right side. Phase is 101 uniform-time points within each unchanged repetition window, with repetition means within participants and participant medians by nominal camera. No interpolation bridges missing segments.

## Verification and preservation

Existing component tests: 62 passed before inference. Coordinate preflight: 54 passed. Pilot suite: 61 passed. Final coordinate suite: 75 passed, 0 failures, 0 errors. Public numerical rerun: 75 run, 74 passed, 1 optional AVI test skipped, zero failures/errors; diagnostic and AVI/TRC/MOT/calibration-pickle access blocked. Full pytest is deferred to v1.1.0 release verification.

Integrity: 24664 pre-existing files checked, 10989 SHA-256 hashes, 642 Session A files, and 99 historical Session B pilot receipt files verified. Only tools/secondary_analysis/analyze_lab_coordinates.py and tools/secondary_analysis/test_lab_coordinates.py changed. Archived v1 module hashes match the historical pilot receipt. No protected existing outputs changed; no public-sibling access, package installations or Git operations were performed.

All numerical dependencies are public outputs; local diagnostic provenance is optional. The complete local created/modified inventory and detailed integrity evidence are optional under diagnostics/validation_extensions_coordinates/v2_20261203T020641Z/file_inventory.json and verification.json. They are not required for public numerical replay.
