# Technical Architecture

**Documentation revision:** November 12, 2026; December 2026 v1.1.0 validation-extension and public-replay note. Laboratory metrics schema v4; smartphone segmentation v3.

**Analysis status: Locked.** Data collection and analysis are complete for the final original-smartphone cohort of N=21 participants. The verified analytical pipeline is permanently locked. Documentation updates permit comments and docstrings only; executable logic, thresholds, statistical definitions, and analytical outputs remain unchanged.

N=21 describes the original-smartphone study cohort. Complete-baseline peak ICC(A,1) includes n=20 participants for straight-on recordings and n=19 for 45° recordings. Participant9 is excluded from straight-on ICC because Base2 has no accepted repetitions; participants8 and 9 are excluded from 45° ICC because Base5 and Base6 are missing. These analysis-specific exclusions do not change the study cohort size. The laboratory-validation dataset is separate.

Participant demographics, including age, height, weight, and demographic composition, belong in a separate demographics file and are excluded from this document.

This specification is derived from the active Python source, `requirements.txt`, static AST/module inspection, tests, and the schema-v4 artifacts under `outputs/lab_validation/v4/`. Active source code is authoritative when a generated artifact or historical file differs. No external implementation details of MediaPipe, OpenCap, OpenSim, or the source dataset are inferred.

## 1. High-Level System Architecture & Data Flow

The primary system is a file-oriented Python validation pipeline. `src.lab_validation.run_pipeline:process_trial` coordinates a single trial; `run_batch` discovers source triplets, checkpoints each trial, then produces cohort aggregates. The pipeline writes only below a versioned child of `outputs/lab_validation/`, enforced by `resolve_output_root`.

```text
Video (.avi)                                  Laboratory files (.trc, .mot)
    |                                                   |
    v                                                   +--> TRC parser / marker geometry
MediaPipe Pose extraction                                |    - knee and hip angles
    |  one row per video frame                            |    - matched global trunk trajectory
    |  failed detection -> pose_detected=False, NaNs      |    - laboratory depth inputs
    v                                                     |
Gap-aware Savitzky-Golay landmark smoothing               +--> MOT parser
    |  valid contiguous segments only                         - validates degree declaration
    +-------------------------------+                         - lumbar proxy = -lumbar_extension
    |                               |
    v                               v
Same-side knee angles          Hip, trunk, depth-input trajectories
    |                               |
    +---------------+---------------+
                    |
                    v
Right-knee offset search on first ordinal 30% of valid MediaPipe right-knee samples
    |  candidates: -2.00 to +2.00 seconds, step 0.01 seconds
    |  criterion: maximum finite Pearson correlation after bounded interpolation
    v
Held-out scoring rows: MediaPipe times strictly after fit endpoint,
restricted to the laboratory right-knee time range
    |
    +--> synchronized_scoring_angles.csv
    +--> join/interpolate hip, trunk, lumbar, and depth columns at lab_time
    v
synchronized_biomechanical_scoring.csv
    |
    +--> frame metrics and validation plots
    +--> laboratory-knee-event-derived repetition windows
    |      -> peak-flexion and fixed-anchor squat-depth metrics
    v
metrics.json (schema 4) + synchronization.json
    |
    +--> batch aggregate CSV / subject-balanced aggregate JSON
    +--> tools/aggregate_camera_metrics_v4.py camera-grouped summary JSON
    +--> tools/audit_metric_reproducibility.py recomputation audit

Separate supplementary path:
OpenSim MOT -> OpenCap knee conversion -> independent synchronization ->
common scored overlap with primary MediaPipe -> outputs/lab_validation/opencap/... artifacts
```

### Separate original-smartphone data flow

```text
Condition-named original-smartphone MOV recordings (explicit absolute input directory)
    -> run_smartphone_extraction: shared extraction, one landmark filter, scaled geometry
    -> outputs/raw_smartphone_kinematics/<participant>/<condition>/
       full-frame CSVs + original repetition decisions/metadata
    -> resegment_saved_kinematics: locked segmentation v3 from saved trajectories
    -> outputs/raw_smartphone_kinematics/segmentation_v3/<participant>/<condition>/
       full timeline + accepted rows + versioned decisions/metadata
    +-> plot_smartphone_kinematics: full-video and accepted-repetition inspection PNGs
    -> analysis_common + analyze_repeatability / analyze_robustness
    -> outputs/statistical_analysis/<participant>/repeatability.json and robustness.json
    +-> plot_statistical_analysis: 36 saved-statistic/accepted-waveform PNGs per participant
    -> extract_summary_stats: read-only scalar selection; no pipeline imports/recalculation
    -> outputs/publication_summary/cohort_icc_results.json and participant_metrics.json
```

This workflow has no laboratory ground truth or synchronization fitting/scoring split. Its baseline is a within-subject reference. Straight-on and 45° groups remain independent throughout. This diagram describes the completed workflow and is not an instruction to rerun it.

### Primary data sources and temporal behavior

- `media_pipe_extraction.extract_mediapipe_landmarks` obtains FPS, width, and height from OpenCV and assigns video time as `frame / fps`. It creates a record for every decoded frame, initializes all landmark fields to `NaN`, and sets `pose_detected=True` only when `results.pose_landmarks` is available.
- `sync_knee_angles.synchronize_knee_angles` selects the first `ceil(0.30 * N)` valid right-knee MediaPipe samples by ordinal order after sorting by video time. It does not use the first 30% of elapsed time. The scoring selection is `mp[time > fit_end]`, then restricted to shifted values within the laboratory right-knee range. Thus fitting and scoring do not share a MediaPipe time row.
- Laboratory source-to-target interpolation helpers construct `NaN` output values and fill only targets within the first and last finite source time. They use `numpy.interp` inside those bounds; no helper uses extrapolation.
- The laboratory synchronization path contains no percent-phase normalization, optical-to-camera rate conversion policy, dynamic time warping, or explicit event/anchor alignment for synchronization. Smartphone percent-phase normalization is a separate downstream workflow described above. `[Unverified / Code Reference Missing]` whether such operations occur in upstream acquisition/export systems.

### Runtime and static-verification status

`requirements.txt` declares OpenCV, MediaPipe, NumPy, pandas, matplotlib, and SciPy. Static AST inspection confirms the active modules and imports listed below and confirms that the ICC is a local implementation, not a call to a statistical package. The November 6, 2026 documentation-session baseline passed all 62 existing tests; the annotation audit records the final suite and per-batch checks separately. Historical N=21 execution passed the then-current 53-test suite. Comments/docstrings were checked for byte-reconstructible insertions and unchanged executable AST/tokens; no production analysis was rerun for documentation.

## 2. Directory & Module Breakdown

| Module / Script | Primary Responsibility | Key Inputs | Key Outputs / Dependencies |
| --- | --- | --- | --- |
| `requirements.txt` | Declares runtime packages and version bounds. | Environment. | OpenCV, MediaPipe, NumPy, pandas, matplotlib, SciPy. |
| `src.shared` | Shared MediaPipe kinematic package. | Video-derived landmarks. | Reusable, lab-independent kinematic processing. |
| `src.shared.media_pipe_extraction` | Frame-preserving MediaPipe Pose extraction. | Video file, OpenCV, lazily imported MediaPipe Pose. | Landmark CSV with frame/time/dimensions/detection flag and x/y/z/visibility fields for all pose landmarks. |
| `src.shared.smooth_landmarks` | Smooths required kinematic landmark coordinates without bridging detection gaps. | Landmark CSV; `pose_detected`; window/order parameters. | Smoothed CSV; `scipy.signal.savgol_filter`. |
| `src.shared.calculate_knee_angle` | Computes bilateral included knee angles from scaled MediaPipe coordinates. | Smoothed landmarks and image dimensions. | Frame-aligned knee-angle CSV. |
| `src.shared.calculate_biomechanical_angles` | Computes hip flexion, image-plane trunk inclination, and image-space depth inputs. | Smoothed landmarks and image dimensions. | Frame-aligned biomechanical CSV. |
| `src.lab_validation` | Laboratory-reference validation package. | Video-derived kinematics plus TRC/MOT files. | Versioned validation artifacts and supplementary laboratory comparisons. |
| `src.lab_validation.run_pipeline` | Primary single-trial and batch orchestrator. `process_trial`, `discover_trials`, and `run_batch` manage execution, checkpointing, and basic cohort aggregation. | Source video/TRC/MOT triplets; optional cached landmarks; CLI filters. | Versioned trial artifacts, manifests, aggregate CSV/JSON; imports shared and laboratory modules. |
| `src.lab_validation.trc_angle_extraction` | Finds and validates TRC headers, loads markers, and derives laboratory knee/hip angles. | TRC text file. | Laboratory angle CSV; uses required HJC, knee, ankle, and shoulder markers. |
| `src.lab_validation.mot_angle_extraction` | Validates and reads OpenSim MOT files for supplementary OpenCap knee use. | MOT text file with `endheader`, dimensions, degree declaration, and knee columns. | Flexion-positive OpenCap knee CSV. **Supplementary/isolated.** |
| `src.lab_validation.mot_biomechanical_extraction` | Produces laboratory matched trunk and depth trajectories plus lumbar proxy. | MOT and TRC files. | `lab_mot_biomechanical.csv` and provenance dictionary. |
| `src.lab_validation.sync_knee_angles` | Estimates offset on a fitting window and emits the non-extrapolated held-out knee table. | MediaPipe/laboratory knee CSVs, fit fraction, offset grid. | Synchronized scoring CSV and synchronization metadata. |
| `src.lab_validation.compare_validation_metrics` | Builds the integrated scoring table, computes metrics/repetition summaries, writes plots, and builds schema-v4 metrics payload. | Synchronized knees; MediaPipe biomechanical, TRC-angle, and laboratory-biomechanical CSVs. | Scoring CSV, seven validation plots, `metrics.json` payload. |
| `src.lab_validation.augment_biomechanical_measurements` | Rebuilds v4 derived artifacts from existing raw landmark CSVs, without extracting video again. | Cached trial landmarks plus source TRC/MOT. | Recomputed trial artifacts and regeneration manifest. |
| `src.lab_validation.opencap_comparison` | Runs an independent, supplementary three-way knee comparison. | MOT, completed primary synchronized knees, laboratory angles. | `outputs/lab_validation/opencap/...` CSVs, plots, metrics, and manifest. **Not part of primary validation outputs.** |
| `src.smartphone_experiments.run_smartphone_extraction` | Reads condition-named smartphone MOV files, preserves every frame, and segments squat repetitions without laboratory inputs. | External-drive videos and shared extraction modules. | Per-trial raw and repetition kinematics, metadata, and manifests. |
| `src.smartphone_experiments.plot_smartphone_kinematics` | Plots stored smartphone trajectories and accepted repetitions without changing their measurements. | Per-trial `kinematics.csv`, `repetitions.json`, and `metadata.json`. | Six PNGs each in `plots_full_video/` and `plots_repetitions/`; plot manifest. |
| `src.smartphone_experiments.resegment_saved_kinematics` | Applies segmentation v3 to cached trajectories without rerunning MediaPipe or changing earlier outputs. | Saved full-frame `kinematics.csv` and metadata. | Four derived files per trial under `outputs/raw_smartphone_kinematics/segmentation_v3/`. |
| `src.smartphone_experiments.analysis_common` | Validates accepted reps and supplies gap-aware phase normalization and statistical helpers. | Versioned repetition CSVs and decision metadata. | 101-point curves, baseline distributions, raw peaks, CMC, errors, and ICC(A,1). |
| `src.smartphone_experiments.analyze_repeatability` | Reports separate baseline geometries and cohort-scoped peak ICC. | Versioned smartphone trial folders. | `outputs/statistical_analysis/<participant>/repeatability.json`. |
| `src.smartphone_experiments.analyze_robustness` | Compares each perturbation with the matching within-subject baseline. | Versioned smartphone trial folders. | `outputs/statistical_analysis/<participant>/robustness.json`. |
| `src.smartphone_experiments.plot_statistical_analysis` | Plots peak-anchored baseline distributions and condition overlays without changing statistics. | Participant statistical JSON and versioned accepted repetitions. | Four 300-dpi PNGs per baseline geometry or perturbation under each participant's `plots/` folder. |
| `src.smartphone_experiments.extract_summary_stats` | Standalone locked-report scalar export; no analysis-module imports or recalculation. | Exactly 42 saved reports for participant1–participant21. | Exclusively creates `outputs/publication_summary/cohort_icc_results.json` and `participant_metrics.json`; refuses an existing destination. |
| `tools/aggregate_camera_metrics_v4.py` | Strictly validates completed schema-v4 metrics and creates camera-first, subject-balanced summaries with diagnostic outlier flags. | Recursive `metrics.json` collection. | Camera-grouped JSON; local `MeasurementSpec` dataclass. |
| `tools/audit_metric_reproducibility.py` | Recomputes selected trials into a scratch root, compares nested metric values, and records hashes/deltas. | Existing artifacts, source data, tolerance, temporary output root. | Audit report and console report. |
| `tools/write_v4_stage_validation.py` | Writes immutable Subject 5 stage comparisons from fixed audit artifact paths. | `audit_v4` stage artifacts. | Strict JSON stage-validation report. |
| `tests/test_pipeline_components.py` | Unit tests for geometry, smoothing, TRC/MOT validation, holdout rules, statistical helpers, depth, supplementary overlap, and audit helpers. | Synthetic data and selected repository data. | Static test coverage evidence; not a production module. |
| `tests/test_camera_aggregation_v4.py` | Unit tests for schema-v4 discovery, finite means, outlier flags, and strict camera-summary output. | Temporary metrics documents. | Static test coverage evidence; not a production module. |
| `outputs/lab_validation/v3/` | Preserved legacy schema-v3 batches and `squats1` trials; relocated without changing file contents. | Historical pipeline output. | Archived trial and aggregate artifacts. |
| `outputs/lab_validation/v4/` | Active generated laboratory-validation artifact root, not executable source. | Pipeline output. | Per-trial metrics, synchronization, scoring tables, plots, batch outputs. |
| `outputs/raw_smartphone_kinematics/` | Active smartphone-only extraction root. | Original smartphone MOV recordings. | Frame-aligned kinematics, repetition decisions, metadata, and plots by participant and trial. |
| `outputs/statistical_analysis/<participant>/` | Active participant-level smartphone statistics. | Versioned saved kinematics and analysis JSON. | `repeatability.json`, `robustness.json`, and `plots/`; root remains available for cohort results. |

## 3. Core Kinematic & Biomechanical Methods

### Common vector-angle operation

`calculate_knee_angle.calculate_angle` and `trc_angle_extraction.calculate_angle` implement the included angle at point $\mathbf{b}$:

$$
\theta = \cos^{-1}\left(\operatorname{clip}\left(
\frac{(\mathbf{a}-\mathbf{b})\cdot(\mathbf{c}-\mathbf{b})}
{\|\mathbf{a}-\mathbf{b}\|\,\|\mathbf{c}-\mathbf{b}\|}, -1, 1\right)\right).
$$

The denominator is checked for non-finite or zero values; either condition returns `NaN`. Clipping prevents numerical ratios marginally beyond $[-1,1]$ from invalidating `arccos`.

### MediaPipe coordinate space and smoothing

`calculate_knee_angle._point` and `calculate_biomechanical_angles.scaled_point` transform each MediaPipe landmark as:

$$
\mathbf{p}_{px}=(x\cdot W,\; y\cdot H,\; z\cdot W),
$$

where $W$ and $H$ are the per-row image width and height written during extraction. The active code therefore scales $x$ and $z$ with width and $y$ with height before any vector geometry. `[Unverified / Code Reference Missing]` the physical-world units or camera calibration of MediaPipe's $z$ coordinate; the pipeline operates on this pixel-scaled coordinate construction.

`smooth_landmarks.smooth_landmarks` requires shoulders, hips, knees, and ankles across all three coordinates. Validity requires complete required coordinates and, if present, a truthy `pose_detected`. `smooth_valid_segments` applies Savitzky-Golay filtering only to contiguous valid runs of length at least 11, with `window_length=11` and `polyorder=2`; shorter runs remain unchanged. The code does not smooth laboratory trajectories or computed angle series.

### Primary joint and posture measures

- **Knee:** `calculate_knee_angles` uses same-side MediaPipe hip, knee, and ankle landmarks. Right is `RIGHT_HIP → RIGHT_KNEE → RIGHT_ANKLE`; left is the corresponding left chain. The output is an included angle, so a straight knee is approximately $180^\circ$.
- **Laboratory knee:** `extract_lab_knee_angles` uses `R_HJC → r_knee → r_ankle` and `L_HJC → L_knee → L_ankle` with the same included-angle formula.
- **Hip flexion:** MediaPipe uses `shoulder → hip → knee` on each side, then `flexion_from_included_angle` returns $180^\circ-\theta$. TRC hip flexion uses the matching side's shoulder, HJC, and knee and also calculates $180^\circ-\theta$.
- **Trunk inclination:** `trunk_inclination_from_points` forms bilateral shoulder and hip midpoints, uses only $(x,y)$, then measures the angle of `hip_midpoint - shoulder_midpoint` from image down $(0,1)$. It returns `NaN` for non-finite or zero-length 2-D vectors. Laboratory trunk in `lab_biomechanical_trajectories_from_trc` uses the full 3-D bilateral-HJC-midpoint minus bilateral-shoulder-midpoint vector and computes $\cos^{-1}(-v_y/\|\mathbf{v}\|)$, aligning an upright laboratory $-Y$ vector with image down. The pipeline itself records camera-roll and out-of-plane limitations; it does not perform camera-pose correction.
- **Lumbar proxy:** `extract_lab_biomechanical_data` sets `lumbar_flexion = -data['lumbar_extension']`. It is reported only under `supplementary_mediapipe_vs_lab.lumbar_flexion_proxy`, where MediaPipe global trunk inclination is compared with laboratory lumbar flexion. It is not a primary matched-geometry trunk reference.

### Fixed-anchor squat depth and repetition windows

`detect_depth_repetitions` uses the row-wise mean of right and left laboratory included knee angles with `skipna=False`. For each contiguous valid segment, it finds local minima in the negated signal using `scipy.signal.find_peaks`, a default prominence of $10^\circ$, and a time-derived minimum separation of 1.0 second. Before each trough, it requires local extension maxima. From maxima within $2^\circ$ of maximum extension, it chooses the latest candidate; it then selects the highest laboratory hip position on that near-extension plateau, breaking ties by later index. A trough without a local pre-descent extension maximum is rejected rather than assigned an arbitrary baseline.

For each valid event, `calculate_squat_depth_metrics` fixes the baseline bilateral ankle midpoint and uses source-specific vertical separation:

$$
d_{MP}=\frac{\max(y_{hip,MP})-y_{hip,MP}^{base}}
{y_{ankle,MP}^{base}-y_{hip,MP}^{base}},
\qquad
d_{lab}=\frac{y_{hip,lab}^{base}-\min(y_{hip,lab})}
{y_{hip,lab}^{base}-y_{ankle,lab}^{base}}.
$$

The MediaPipe numerator uses increasing-downward image $y$ pixels; the laboratory numerator uses increasing-upward laboratory $Y$ metres. Both baseline denominators must be finite and positive. Invalid anchors, missing baseline measurements, or missing repetition trajectories are rejected and recorded.

Peak flexion uses the same laboratory-derived repetition windows but selects peaks independently per source. Knee peak flexion is $180^\circ-\min(\text{included angle})$; hip peak flexion is $max(\text{flexion-positive angle})$.

### Laboratory parsing and resampling

`trc_angle_extraction.load_trc` locates the header by searching for a `Frame`/`Time` row rather than assuming a line number. It validates header widths, XYZ triplets, marker names, numeric frame/time rows, and required knee markers. `mot_angle_extraction.load_opensim_mot` requires `endheader`, `inDegrees=yes`, declared `nRows`/`nColumns`, and `time`, `knee_angle_r`, and `knee_angle_l` columns. `mot_biomechanical_extraction` additionally requires `lumbar_extension` and `pelvis_ty`.

All source-to-target resampling implemented in `sync_knee_angles`, `compare_validation_metrics`, and `mot_biomechanical_extraction` is bounded linear interpolation. A source column with fewer than two finite samples yields all-`NaN` target values. `[Unverified / Code Reference Missing]` the original sampling rates of any input recording; no active function resamples by an assumed camera or optical frequency.

### Statistical agreement

`compare_validation_metrics._paired_values` replaces $\pm\infty$ with `NaN` and retains only rows containing finite predicted and reference values. Time-series metrics are computed from these pairs only. With errors $e_i=p_i-r_i$ and $n$ finite pairs:

$$
\text{MAE}=\frac{1}{n}\sum_i |e_i|,
\qquad
\text{RMSE}=\sqrt{\frac{1}{n}\sum_i e_i^2},
$$

$$
\text{nRMSE}_{\%}=100\frac{\text{RMSE}}{\max(r_i)-\min(r_i)},
\qquad
r=\operatorname{corr}(p_i,r_i).
$$

The laboratory range in the nRMSE denominator is the range of the same finite paired reference values, not a separately precomputed trial range. nRMSE is `null` when fewer than two pairs exist or the paired reference range is effectively zero. Pearson correlation is `null` with fewer than three pairs or when either sample variance is effectively zero.

`calculate_bland_altman_metrics` defines differences as MediaPipe minus laboratory, so:

$$
\text{Mean Bias}=\bar e,
\qquad
\text{LoA}_{upper/lower}=\bar e\pm1.96\cdot\text{SD}_{\mathrm{diff}},
$$

where the standard deviation uses `ddof=1`. With one pair, mean bias is available but both limits are `null`; with no pairs, all three are `null`.

`calculate_icc_a1` is a custom implementation, not a `pingouin` or other package call. Its docstring explicitly names **ICC(A,1): two-way random, absolute-agreement, single-measure ICC**. For $n$ targets and $k=2$ methods, it computes target, method, total, and residual sums of squares; then $MS_T$, $MS_M$, and $MS_E$. Its implemented result is:

$$
\operatorname{ICC}(A,1)=
\frac{MS_T-MS_E}
{MS_T+(k-1)MS_E+\frac{k(MS_M-MS_E)}{n}}.
$$

It returns `null` for fewer than three targets, zero variance in either method, a non-finite denominator, or a denominator effectively equal to zero. A tiny negative residual sum of squares close to zero is clamped to zero as floating-point roundoff.

## 4. Key Technical Decisions & Design Rationale

### Schema-v4 geometry and reporting choices

- The active knee code uses same-side hip/HJC geometry; it does not form a bilateral hip midpoint for knee angles. `Kinematic_Audit_Changelog.md` records this as the v4 correction, and the implementation is in `calculate_knee_angle.calculate_knee_angles` and `trc_angle_extraction.extract_lab_knee_angles`.
- Primary trunk validation compares MediaPipe global trunk inclination against matched TRC shoulder-to-bilateral-HJC geometry. `-lumbar_extension` is retained only as a labelled supplementary cross-construct proxy.
- Depth avoids mixing an image-space displacement with a 3-D length: each source uses its own baseline vertical hip/HJC-to-ankle separation and a fixed baseline bilateral ankle anchor.
- Active primary metrics are raw. No primary source module contains calibration fitting, transformed validation values, or a calibration model. `analyze_uncertainty_holdout.py` implements an explicitly authorized standalone secondary LOSO mean-offset/linear calibration-transfer experiment; it does not replace raw primary validation. The component tests explicitly assert that former calibration and standalone OpenCap runner modules are absent. `[Unverified / Code Reference Missing]` any preprocessing/calibration performed before files enter this repository.

### Missingness, interpolation, and safeguards

- Failed pose frames remain represented with `NaN` landmark values and `pose_detected=False`; they are not removed at extraction time.
- Landmark smoothing does not cross a missing-pose gap. Knee, hip, and trunk calculations propagate invalid coordinate inputs to `NaN` through their finite/zero-length checks or exception handling.
- Synchronization optimizes correlation using only the fitting subset but emits later scoring rows. The code maintains independent left/right missingness in the synchronized output; left missingness does not delete valid right-knee score rows.
- Laboratory values outside their finite time range are `NaN`, not extrapolated; the synchronization metadata records `lab_extrapolation_used: false`.
- `compare_validation_metrics._viewpoint_limitations` labels Cam0/Cam4 as sagittal-informative and Cam2 as least sagittally informative for global trunk inclination. It explicitly says no camera or measurement is automatically excluded from aggregate reporting.

### Smartphone-only segmentation and statistics

All segmentation settings are Locked. Candidate acceptance requires at least **30° knee-flexion excursion**, measured from the local upright included-knee baseline to the minimum included knee angle. This is an operational movement screen, not a clinical depth threshold or a newly optimized cutoff. A visibly completed squat can therefore be rejected when landmark/projection error attenuates its estimated excursion.

The standard plateau search requires contiguous locally extended frames with hip and ankle movement each bounded by 0.05 upright vertical-separation units. Low-contrast jitter can violate extension, duration, or position-stability support without an obvious visual protocol violation. The first-candidate exception below uses substantially tighter stability bounds; it does not relax later repetitions or substitute a later upright state.

Segmentation v3 keeps the standard 0.20-second pre-descent and return-plateau rule. If the first candidate lacks the standard pre-descent run, a 0.10-second search requires at least three contiguous frames with knee range at most 5 degrees, hip range at most 0.005 body heights, and ankle range at most 0.01 body heights. A short anchor is flagged for review; a later upright state cannot replace a missing pre-descent depth baseline. Historically, the two-participant pilot changed only `participant2/Base5` from one to two accepted repetitions; this is a development-history statement, not the current cohort size. Original outputs remain intact and corrected derived files reside below `outputs/raw_smartphone_kinematics/segmentation_v3/`.

Repeatability and robustness use separate straight-on (`Base1`–`Base3`) and 45-degree (`Base4`–`Base6`) references. Accepted cycles are interpolated to 101 points using Piecewise Cubic Hermite Interpolating Polynomials (PCHIP) to preserve local monotonicity without overshoots, distinct from the bounded linear interpolation (`numpy.interp`) used strictly for laboratory synchronization. The knee-peak-anchored phase is primary, with uniform-time phase retained for sensitivity analysis. Interpolation stays within contiguous finite spans. Pointwise baseline means and sample SDs describe observed within-subject variation, not an acceptance threshold or laboratory truth. Per-participant CMC describes waveform agreement; peak ICC(A,1) uses participants as targets and the three trial means as repeated measurements, and was undefined for the historical two-participant pilot. The final N=21 cohort has complete-baseline ICC subsets n=20 straight-on and n=19 at 45°, as detailed above. Perturbation MAE/RMSE are means of repetition-level errors against the matched baseline mean; leave-one-out baseline errors and fractions outside the descriptive SD band provide context. Missing or review-marked source trials propagate review flags into derived results.

Participant JSON now resides under `outputs/statistical_analysis/<participant>/`. A separate plotting command reads the saved primary-phase baseline curves from those JSON files and overlays accepted normalized repetitions from the versioned CSVs. Four baseline figures per geometry and four robustness figures per condition use paired knee/hip panels plus trunk and depth, preserve NaN gaps, mark review-required results, and write 300-dpi PNGs only when absent.

### Methodological findings: algorithmic false rejections

Researcher-confirmed visual review identified three algorithmic false-rejection mechanisms. These observations are primary methodological findings and established constraints of the locked pipeline. Visual explanations are distinguished from the rejection decisions recorded by the software.

1. **Out-of-plane kinematics:** Knee valgus and external foot rotation produced view-dependent foreshortening and errors in image-derived 3D landmark geometry, reducing estimated knee-flexion excursion below the locked 30° acceptance threshold despite visually completed squats.
2. **Baggy clothing:** Loose clothing obscured the body outline and corrupted landmark localization, artificially reducing derived knee-flexion excursion. Participant19/Baggy had no accepted repetitions; its detected candidate measured 23.550923° excursion and failed `insufficient_knee_excursion`. The pipeline processes MediaPipe landmarks and does not implement a separate silhouette-extraction stage.
3. **Low contrast:** Dark clothing under dim lighting produced landmark jitter that was not readily apparent on visual inspection but prevented mathematical upright-plateau/stability criteria from being satisfied. Participant17/Lighting2 retained one of two expected repetitions; the first detected candidate failed `no_pre_descent_upright_plateau`.

These findings describe the reviewed cases rather than universal causal effects or estimated population failure rates. Rejections and review flags remain unchanged.

**Evidence and attribution:** Visual mechanisms are researcher-confirmed observations; the saved software records establish algorithmic decisions. The traceable examples are `outputs/raw_smartphone_kinematics/segmentation_v3/participant19/Baggy/repetitions.json` and `outputs/raw_smartphone_kinematics/segmentation_v3/participant17/Lighting2/repetitions.json`. The out-of-plane mechanism is recorded at the finding level without assigning an unsupported participant identifier. These are three failure mechanisms, not a claim that exactly three repetitions were rejected. No smartphone mocap reference independently establishes their anatomical motion.

### Final analysis sources for manuscript preparation

- **Verified N=21 execution:** `diagnostics/golden_dataset_audit_report_final.md`; associated `mathematical_safeguards.json` and `new_review_flags.json` retain inclusion and flag provenance. The 2026-10-28 run passed 53 tests at that time; this historical count is separate from the current documentation-session test suite.
- **Source smartphone statistics:** `outputs/statistical_analysis/<participant>/repeatability.json` and `robustness.json` for participant1–participant21; each repeatability file repeats the same `cohort_peak_icc` object. The 42 reports and 756 statistical figures were verified in the completed N=21 run.
- **Publication scalars:** `outputs/publication_summary/cohort_icc_results.json` and `participant_metrics.json`. `extract_summary_stats.py` copies stored scalars without recomputing or rounding them; retain source units, counts, nulls, geometry, phase method, and review flags.
- **Laboratory validity:** `outputs/lab_validation/v4/squats1/<subject>/<camera>/metrics.json` and the saved `v4/batches/` summaries. Read primary outcomes under `primary_raw_mediapipe_vs_lab`; the separately labelled lumbar proxy is supplementary.

Report recording-level failures, partially accepted recordings, missing recordings, inherited baseline flags, and cohort-ICC participant exclusions separately. In particular, participant17/Lighting2 contributes one accepted repetition; participant19/Baggy contributes none. Participant2 remains included with review for 45° ICC because Base5 uses the permitted short first upright anchor. Do not silently remove review-marked values or treat unavailable measurements as zero.

### Batch execution and reproducibility

`run_batch` validates a checkpoint against schema version, movement, fit fraction, reuse flag, and requested trial pairs before reusing it. Completed artifacts are accepted only when the complete report, scoring table, and all required plots exist and `metrics.json` identifies the active schema and primary measurement set. Failed work records an error and traceback in the checkpoint/manifest; successful runs produce aggregate artifacts from completed trials only. Optional process parallelism uses `ProcessPoolExecutor`.

`tools/audit_metric_reproducibility.py` independently reconstructs the same derived stages in a scratch output root, hashes selected artifacts, and recursively compares metrics subject to a numeric tolerance. This utility is an audit mechanism; it does not alter the primary source inputs.

### Aggregation and outlier policy

`run_pipeline._aggregate` first records a row per subject-camera-measurement, then averages cameras within each subject and averages those subject means across the cohort. It ignores `NaN` values through pandas mean behavior. The primary batch aggregate does not add the supplementary lumbar proxy.

`tools/aggregate_camera_metrics_v4.py` independently creates a camera-first summary from per-trial schema-v4 metrics. It validates exact required metric paths via `MeasurementSpec`, accepts only finite numeric values or `null`, and calculates simple finite subject means by camera. For three or more finite values, it marks values outside mean $\pm 2\cdot\text{sample SD}$ (`statistics.stdev`) as outliers. The generated policy string is `flag_only_included_in_subject_balanced_means`: detected outliers remain included in the reported mean.

## 5. Data Schemas & Validation Rules

### Per-trial schema-v4 artifacts

`run_pipeline.build_paths` establishes this active layout:

```text
outputs/lab_validation/v4/<movement>/<subject>/<camera>/
  mediapipe_landmarks.csv
  mediapipe_landmarks_smoothed.csv
  mediapipe_knee_angles.csv
  mediapipe_biomechanical_angles.csv
  lab_knee_angles.csv
  lab_mot_biomechanical.csv
  synchronized_scoring_angles.csv
  synchronized_biomechanical_scoring.csv
  synchronization.json
  metrics.json
  *_validation.png
```

`metrics.json` is constructed by `compare_validation_metrics.compare_validation_metrics` with top-level fields:

```text
schema_version: 4
subject, camera, movement
primary_raw_mediapipe_vs_lab:
  right_knee, left_knee, right_hip, left_hip, trunk_inclination, squat_depth
supplementary_mediapipe_vs_lab:
  lumbar_flexion_proxy
synchronization
measurement_provenance
viewpoint_limitations
```

Time-series primary blocks have degree-named `MAE_degrees`, `RMSE_degrees`, `laboratory_range_degrees`, `mean_bias_degrees`, and 95% LoA fields, alongside `nRMSE_percent`, `correlation`, `ICC`, and `frame_count`. Knee and hip blocks additionally contain `peak_flexion_error` with `repetition_count`, repetition records, MAE/RMSE, and rejected repetitions. Trunk has no peak block. Squat depth uses unitless `MAE`, `RMSE`, `laboratory_range`, `mean_bias`, and LoA names plus the common agreement metrics and `repetition_count`; it retains baseline times and both source depths for each accepted repetition.

`synchronization.json` is written from the dictionary returned by `synchronize_knee_angles`: best offset, fitting correlation/fraction/time range/frame count, scoring time range/frame count, and `lab_extrapolation_used`. `_canonical_synchronization` preserves compatibility by translating legacy score-count names to `score_frame_count` before emitting `metrics.json`.

The synchronized knee CSV contains `frame`, video `time`, shifted `lab_time`, bilateral MediaPipe knee values, and interpolated bilateral laboratory knee values. The integrated scoring CSV joins frame-indexed MediaPipe hip/trunk/depth inputs and adds laboratory hip, trunk, lumbar, HJC-height, and ankle-height columns interpolated at `lab_time`.

### Batch and camera-grouped artifacts

`run_batch` writes `outputs/lab_validation/v4/batches/<movement>_manifest.checkpoint.json` during processing and `<movement>_manifest.json` at completion. Manifest trial records hold subject, camera, status, and on failure an error plus traceback. Batch aggregation writes `<movement>_aggregate_metrics.csv` and `<movement>_aggregate_summary.json`; rows include subject, camera, movement, measurement, unit, count type/count, and agreement statistics.

`tools/aggregate_camera_metrics_v4.py` reads recursive `metrics.json` records for exactly `schema_version == 4` and creates `<movement>_camera_grouped_summary.json`. Its root fields are `movement`, `metrics_schema_version`, `grouping_type`, `outlier_method`, `outlier_policy`, and `by_camera`. Every camera has a `subject_count` and measurement entries containing the unit, count type, finite-value mean and count for each supported statistic, and `outliers` diagnostics. The static `MeasurementSpec` set contains 11 reporting items: bilateral frame-level hips/knees, bilateral peak-flexion summaries, squat depth, trunk inclination, and the supplementary lumbar proxy.

### Nulls and JSON finite-number handling

The metric helpers intentionally return Python `None` for undefined output statistics. In JSON, these serialize as `null`. This includes unavailable MAE/RMSE, invalid nRMSE, undefined correlation/ICC, unavailable LoA, and zero-count aggregate statistics. The tests cover these JSON-safe metric edge cases and schema validation behavior.

The active JSON writers are not uniform:

| Writer | Serialization behavior verified from source |
| --- | --- |
| `run_pipeline._write_json` | Uses `json.dumps(..., allow_nan=False)`. Primary trial metrics, synchronization files, manifests, and primary aggregate summary fail rather than emit non-finite JSON values. |
| `tools.aggregate_camera_metrics_v4.write_camera_grouped_summary` | Validates every source statistic as finite or `null` with `_finite_number`, then uses `allow_nan=False`. |
| `tools.write_v4_stage_validation.write_stage` | Uses `allow_nan=False`. |
| `augment_biomechanical_measurements._write_json` | Uses default `json.dumps` behavior; no explicit `allow_nan=False` flag. Its payloads originate from metric/synchronization functions but strict serialization is not enforced by this writer itself. |
| `opencap_comparison` JSON writes | Use default `json.dumps` behavior; no explicit non-finite sanitizer. Its local `_metrics` can assign `np.nan` to an undefined correlation, so strict JSON validity is not guaranteed by this supplementary path. |
| `tools.audit_metric_reproducibility.py` | Explicitly writes its audit report with `allow_nan=True`; this audit output is not a strict JSON finite-number artifact. |

No custom JSON encoder or generic recursive `np.nan -> null` transformer is present in the inspected active source. Strict primary writer behavior depends on metric functions returning `None` for undefined values and `allow_nan=False` rejecting any leaked non-finite value.

### Supporting audit utility limitation

Static inspection during the November 6, 2026 annotation pass found `tools/write_v4_stage_validation.py` references `LEGACY_ROOT` without defining it. A normal invocation with camera outputs therefore reaches `NameError` unless that global has been supplied externally. The writer also does not enforce destination immutability itself. These pre-existing supporting-utility limitations are documented without changing executable code; the utility is separate from the verified N=21 smartphone analysis. Do not infer that the existing suite exercises successful stage-report writing.

### Explicit uncertainty boundaries

- `[Unverified / Code Reference Missing]` MediaPipe Pose's internal landmark-estimation model, coordinate calibration, confidence semantics beyond the extracted field, and world-coordinate definition.
- `[Unverified / Code Reference Missing]` OpenCap/OpenSim algorithms that generated input TRC/MOT files; the repository validates/parses their file formats but does not implement those upstream systems.
- `[Unverified / Code Reference Missing]` physical measurement units and coordinate conventions beyond the code comments and transformations: TRC vertical values are treated as millimetres and converted to metres in `mot_biomechanical_extraction`; no independent metadata validator establishes all dataset conventions.
- `[Unverified / Code Reference Missing]` whether source acquisition introduces temporal corrections before the files consumed here; active code only documents and implements its local offset search and bounded interpolation.

## Documentation revision history

**November 12, 2026.** Finalized N=21/Locked status, denominator/exclusion provenance, separate smartphone data flow, publication-summary contracts, locked segmentation rationale, and researcher-confirmed failure findings. Participant demographics remain in a separate file. Active Python annotations were added in seven verified batches without changes to executable tokens/AST, scientific definitions, or existing research outputs; the detailed private session audit is not distributed.

**December 2026 (v1.1.0).** Added sealed timing v3, coordinate v2, uncertainty/LOSO and Table 4/5 CI replay contracts, consolidated publication artwork, and the lean Option A public-dependency policy. Locked primary definitions and outputs remain unchanged.

## Public secondary analyses and manuscript reproduction

The locked primary implementation and numeric outputs are preserved. The public `tools/secondary_analysis/` replay reads saved numeric artifacts and preserves primary geometry, filtering, synchronization, events, and anchors. The completed one-time local extraction in `analyze_lab_coordinates.py` decoded acquisition recordings to create the bundled raw world-landmark CSVs. Public verification reconstructs downstream values without decoding those recordings. `outputs/secondary_analyses/` contains unfiltered student/laboratory extensions, smoothing sensitivity, polished figures, and manuscript summaries.

The original laboratory summary contains 45 trials, 23,847 paired frames per continuous measure, and 140 repetition-view pairs. Subject 2 Cam1, Cam3, and Cam4 are excluded only in the synchronization-QC layer. Its camera-balanced summary uses 42 trials, 22,860 frames, and 131 repetition-view pairs, with n=9 at -70 and 0 degrees and n=8 at other views. The complete-five-view summary uses eight complete subjects, 40 trials, 22,202 frames, and 125 repetition-view pairs. It averages five views within subjects, then subjects; camera balancing averages the five camera means. Subject 2's two-view mean is never pooled as an equally weighted complete subject.

The `manuscript_checks/` exports reproduce participant-clustered peak ICC confidence intervals, the 28-frame/56-knee upright z-omission diagnostic, and Subject 2's numeric hip-height alignment check. The latter two are descriptive diagnostics and never replace primary angles or saved synchronization. The bootstrap uses one default_rng(2026), 10,000 draws per outcome, straight-on then 45-degree geometry, and right knee, left knee, right hip, left hip, trunk, depth order. Each participant's three recording means remain together.

Public runners use `--verify` for temporary reproduction or `--output-dir DIR` for fresh external outputs. They refuse existing destinations and keep caches outside bundled results. See [reviewer commands](README.md#reproduction-and-verification). JSON uses finite values or null with strict serialization. No private workspace inventories are distributed.

### Validation extensions (v1.1.0)

| Script / verification module (`tools/secondary_analysis/`) | Contract and bundled results |
| --- | --- |
| `export_publication_figures.py` / `test_publication_figures.py` | Frozen Figures 1, 2 and S1; unchanged arrays and Subject 2 NaN gaps. |
| `assemble_publication_figures.py` / `test_publication_figure_assembly.py` | Six-PNG selection, copy integrity, deterministic Table S2 rendering and exact Option A compatibility bindings. |
| `analyze_lab_timing.py` / `test_lab_timing.py` | Sealed v3 fixed-interior timing audit, chronological cycle identities, precision tier, frozen manifest and blocked corrected-cohort status. |
| `analyze_lab_coordinates.py` / `test_lab_coordinates.py` | Frozen 42-pair coordinate comparison, calibrated camera-plane vectors, raw world-landmark replay and withheld unregistered World 3D trunk agreement. |
| `analyze_uncertainty_holdout.py` / `test_uncertainty_holdout.py` | Participant uncertainty, exact paired tests, LOSO influence/transfer, physical-azimuth and descriptive timing sensitivities. |
| `analyze_field_table4_table5_ci.py` / `test_field_table4_table5_ci.py` | Whole-participant Table 4 RC and Table 5 whole-clip confidence intervals, matched-fold distance contrasts and point-estimate parity. |

All six scripts provide non-stage `--verify` entrypoints. [README commands](README.md#validation-extension-replay) use an isolated runner with owned scratch, disabled bytecode/plugin autoload/cache, and explicit expected historical/raw-input skips. Stage commands retain their local acquisition contracts. Public numerical verification needs bundled `outputs/` dependencies; diagnostic provenance is optional. It does not require raw videos, TRC/MOT files, calibration pickles or historical runs.

Timing v3 preserves the original ordinal 30% fitting endpoint and subsequent scoring boundary. Independent upward-positive hip height uses original fitting rows at video time at least 0.50 s with complete bounded support, at least 60 samples and one second. The candidate grid remains -2.00 to +2.00 s in 0.01-s steps. Every eligible qualified cycle must match chronologically; identity uses bottom residual at most 0.25 s, while 0.10-s precision is reported separately. Upright interval gaps remain at most 0.10 s, with explicit symmetric recording-boundary exceptions. The sealed flags are `all_three_subject2_views_verified=true`, `all_45_pairs_cycle_identity_verified=false`, and `corrected_45_manifest=null`. No corrected primary 45-pair cohort is distributed.

Coordinate replay retains original frozen offsets, 22,860 frame IDs and 131 repetition-view windows across 42 pairs and nine adults. Image 3D uses `(xW,yH,zW)`, Image 2D uses `(xW,yH)`, and World 3D uses metric world coordinates for rotation-invariant joint geometry. Shoulder-hip-knee estimates are geometric hip proxies. The 45 raw world CSVs are filtered once with SG11/2 within complete contiguous runs; gaps, visibility and short runs remain intact. Laboratory and derived angle series receive no smoothing.

The orthographic trunk reference rotates the raw shoulder-midpoint minus HJC-midpoint vector with `R_camera @ R_lab_to_checker`, where `R_lab_to_checker=[[0,0,-1],[0,-1,0],[-1,0,0]]`. It measures `degrees(atan2(abs(v_cam_x), -v_cam_y))`. Translation cancels, but perspective and distortion differences remain; this is not pinhole endpoint projection. Calibration-derived gravity/chirality evidence supports the convention with the documented historical-registration qualification. World 3D trunk agreement is withheld without independent axis registration. Subject 8's reversed physical camera order is documented; nominal groups remain frozen and swapping/exclusion are separate sensitivities.

Camera-balanced summaries average participant trial metrics within each camera, then the five camera means. RMSE retains trial-level aggregation. Participant bootstraps use seed 20261203 and 10,000 whole-participant draws, with percentile and BCa intervals, participant-deletion jackknives and explicit degeneracy fallbacks. Paired sign-flip tests exhaust all `2^n` assignments; conditional signed-rank tests retain ties/zeros as specified. LOSO calibration trains only on other adults with equal total participant weight and evaluates unchanged held-out frames; missing views remain unavailable. Raw primary estimates remain separately reported.

Field baselines stay separate: Base1-3 straight-on and Base4-6 at 45 degrees. Table 4 uses `s_w=sqrt(sum_i sum_j (m_ij-mean_i)^2 / sum_i(k_i-1))` and `RC=2.77*s_w`; bootstrap duplicates retain their full repeated-recording clusters and degrees of freedom. Table 5 Distance2-minus-Distance1 uses identical whole-clip folds from 19 participants, excluding participants8/9. Height1's 12.84-degree right and 12.13-degree left hip-proxy values are condition-minus-held-out-baseline MAE deltas. Existing Holm-adjusted results remain unchanged.

Option A omits fresh-image CSVs (45), smoothed-world CSVs (45), Method 1 scoring CSVs (42), and `phase_repetition_errors.csv` (one). Replay re-smooths raw worlds and rebuilds scoring/phase rows in memory; recorded image-extraction parity is checked as sealed evidence, not newly rerun inference. Superseded timing v1/v2, the coordinate v1 pilot, private verification logs, and uncertainty delivery-only integrity/completion files are excluded. Exact omitted path/hash bindings remain historical provenance in unchanged seals. The shared public profile verifies all distributed dependencies and 42 sanitized student JSONs canonically, removing only root `input_root`. Historical implementation hashes identify original code; `release_checksums.sha256` binds current public implementations. Session C's statistical-core AST hash is unchanged.

[Publication artwork](outputs/publication_figures/publication_figure_manifest.json) contains six 300-DPI PNGs with fixed canvases and no tight cropping. The S2, coordinate and uncertainty figures are 6.11 by 7.60 in (1833 by 2280 px); Figures 1/2 retain 1833-pixel widths and Figure S1 retains its approved 1755-pixel width. DejaVu Sans text is at least 9 pt, with 10-pt labels/titles. Mandatory tests check saved/plotted numerical parity, image geometry/DPI, text bounds/overlap and unchanged copy hashes.
