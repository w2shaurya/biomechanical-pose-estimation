# Kinematic Audit Changelog — Schema v4

## Corrected defects

### KNEE-001 — Midpoint hip used for both knee angles

- **Root cause:** MediaPipe knee angles used a bilateral hip midpoint, whereas
  the laboratory reference uses the corresponding `R_HJC` or `L_HJC`.
- **Correction:** Right and left knees now use same-side hip–knee–ankle vectors.
- **Effect:** The compared joint geometry now matches across sources. Existing
  included-angle calculation and coordinate scaling are unchanged.

### DEPTH-001 — Incompatible image/global depth definitions

- **Root cause:** MediaPipe screen-space hip displacement was divided by a 3-D
  Euclidean hip-to-ankle length, while the laboratory measure used global
  pelvis displacement. This mixed coordinate systems and anatomical points.
- **Correction:** Both sources use baseline-to-trough bilateral hip/HJC vertical
  displacement normalized by their own baseline bilateral hip/HJC-to-ankle
  vertical separation. The ankle coordinate from the upright baseline is fixed
  throughout the repetition.
- **Effect:** Depth is now a matched, dimensionless fixed-anchor quantity.

### TRUNK-001 — Global trunk inclination compared with lumbar joint flexion

- **Root cause:** MediaPipe shoulder-to-hip global inclination was compared to
  OpenSim `lumbar_extension`, a relative lumbar-joint coordinate.
- **Correction:** Primary trunk inclination now uses TRC shoulder-midpoint to
  bilateral-HJC-midpoint inclination relative to global vertical. Negative
  OpenSim `lumbar_extension` remains a clearly labelled supplementary proxy.
- **Effect:** Primary trunk validity compares the same landmark geometry; the
  cross-construct lumbar result is not included in primary aggregates.

### SYNC-001 — Time-span approximation of the 30% fit window

- **Root cause:** The fit boundary was 30% of the valid signal's elapsed time,
  which can differ from the first 30% of valid observations when detections are
  missing.
- **Correction:** The fit set is the first `ceil(0.30 × valid right-knee
  frames)` in chronological order. Scoring starts strictly after the final fit
  timestamp.
- **Effect:** Synchronization and scoring are explicitly disjoint by valid-frame
  order. Laboratory interpolation remains bounded and never extrapolates.

## Verified safeguards retained

- MediaPipe extraction stores image-normalized `pose_landmarks`; it does not
  use `pose_world_landmarks` or a dynamic hip-origin coordinate system.
- x/z are scaled by image width and y by image height before 3-D angle vectors.
- Landmark smoothing remains gap-aware and laboratory signals remain unsmoothed.
- MAE, RMSE, nRMSE, Pearson correlation, ICC(A,1), and Bland–Altman formulas
  are unchanged. Schema v4 additionally reports the laboratory range used by
  nRMSE.
- `arccos` remains appropriate for the bounded, unsigned included-angle knee
  and hip definitions; no signed/quadrant transformation was introduced.

## Output and validation policy

- Version-3 artifacts are read-only. Version-4 output is isolated at
  `outputs/lab_validation/v4/`; staged Subject 5 artifacts are isolated at
  `outputs/lab_validation/audit_v4/`.
- Every v4 `metrics.json` ends with `viewpoint_limitations`. This documents the
  known Cam2 trunk-view limitation without automatically excluding results.
- Subject 5 stage outcomes and full-cohort manifests are appended below after
  execution.

## Execution record — 2026-08-25

- **Component tests:** 26 passed.
- **Subject 5 sandbox:** Cam0–Cam4 completed in schema v4. Cached-landmark
  reproducibility passed for all five cameras at `1e-6` tolerance with all
  read-only v3 metrics hashes unchanged.
- **Depth verification:** Mean Subject 5 depth MAE changed from `0.112458`
  (v3) to `0.045173` (v4), a `59.8%` reduction. The remaining high depth
  nRMSE values are interpretable against the newly reported small laboratory
  range; they are not a changed statistical formula.
- **Required preflight:** subject2/Cam2, Cam3, and Cam4 completed without
  failures.
- **Full rollout:** `squats1` finished all 45 expected trials (subjects 2–5
  and 7–11, Cam0–Cam4) with zero failures. The final integrity audit found no
  missing metrics/plots, schema mismatch, holdout overlap, or extrapolation
  flag. `squatsAsym1` was not processed.
