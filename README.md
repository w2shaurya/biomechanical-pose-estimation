# Smartphone Squat Biomechanics: Golden Dataset (N=21)

This release distributes de-identified numeric kinematics, locked primary scripts and tests, secondary analyses, and figures. Version v1.1.0 adds sealed timing and coordinate audits, participant-clustered uncertainty and holdout analyses, field Table 4/5 confidence intervals, and six publication figures. Identifiable participant recordings, private acquisition filename inventories, manuscript drafts, and private workspace verification snapshots are excluded. Condition-based provenance aliases are retained; they do not identify participants.

## Setup

Use Python 3.10 or later and an environment outside the checkout:

```text
python -m pip install -r requirements.txt
python -m pip install pytest==8.3.5
```

[requirements.txt](requirements.txt) includes NumPy, pandas, SciPy, Matplotlib, OpenCV, and MediaPipe. Pillow is supplied through Matplotlib. Pytest is a test dependency rather than a change to the locked requirements. All commands below disable bytecode. The isolated test runner disables plugin autoloading and the pytest cache provider, and cleans temporary caches.

## Analysis status and cohorts

Primary scientific definitions are locked. Secondary analyses are separate. Straight-on and 45-degree student baselines remain separate; complete-baseline ICC includes n=20 and n=19 respectively, within N=21.

The unfiltered laboratory analysis retains 45 trials (23,847 paired frames per continuous measure; 140 repetition-view pairs). Synchronization QC excludes Subject 2 Cam1, Cam3, and Cam4 only. Its 42-trial camera-balanced analysis contains 22,860 frames and 131 repetition-view pairs; its eight-subject complete-five-view analysis contains 40 trials, 22,202 frames, and 125 repetition-view pairs. The two weightings are reported separately.

See the [unfiltered summary](outputs/secondary_analyses/SECONDARY_ANALYSIS_SUMMARY.md) and [QC summary](outputs/secondary_analyses/lab_validation_sync_qc/LAB_SYNC_QC_SUMMARY.md).

### Validation extensions (v1.1.0)

- [Timing v3](outputs/validation_extensions/timing/v3/timing_handoff.json) verifies Subject 2's three excluded views (`all_three_subject2_views_verified=true`). The all-45 cycle-identity gate remains false and `corrected_45_manifest` remains null. The all-45 offset comparison is an unverified descriptive sensitivity, not a corrected primary cohort.
- [Coordinates v2](outputs/validation_extensions/coordinates/v2/coordinate_handoff.json) retains the frozen 42 pairs, original offsets, 22,860 scored frames and 131 repetition-view windows. It compares Image 3D, Image 2D and World 3D knees and geometric hip proxies, plus orthographic camera-plane trunk inclination. The release bundles 45 raw `pose_world_landmarks.csv` files. Public replay reconstructs SG11/2 world landmarks, Method 1 tables and repetition-phase rows in memory. Redundant fresh-image, smoothed-world and Method 1 CSVs, and `phase_repetition_errors.csv`, are omitted. World 3D trunk agreement is withheld because axis registration is unverified. Subject 8's physical camera order is reversed; frozen nominal labels remain primary.
- [Uncertainty and holdout results](outputs/validation_extensions/uncertainty/uncertainty_handoff.json) provide participant-clustered confidence intervals, exact paired tests, LOSO influence, and timing/physical-azimuth sensitivities. Mean-offset and linear calibration transfer form an authorized standalone secondary experiment; primary validation stays raw.
- [Field Table 4/5 intervals](outputs/validation_extensions/field_table4_table5_ci/field_ci_handoff.json) cover repeatability coefficients, whole-clip condition deltas and paired far-minus-near contrasts. Distance pairing retains the same 19 participants and baseline folds. The RC multiplier remains 2.77.
- [Publication figures](outputs/publication_figures/publication_figure_manifest.json) selects six 300-DPI PNGs, including the re-rendered Table S2 smoothing figure and the coordinate and uncertainty figures.

These are saved numerical replays. They need no acquisition videos, raw TRC/MOT trajectories, calibration pickles, superseded timing/coordinate runs or private verification logs. The one-time local world-landmark inference is recorded by sealed extraction gates; public replay does not repeat inference.

## Reproduction and verification

Run from the repository root. Verification recreates results temporarily without overwriting bundled outputs. For the two original runners, fresh-output destinations must not exist and must be outside both protected project folders.

```text
python -B tools/secondary_analysis/run_all_secondary_analyses.py --verify
python -B tools/secondary_analysis/run_all_secondary_analyses.py --output-dir ../secondary-reproduction
python -B tools/secondary_analysis/analyze_lab_sync_qc.py --verify
python -B tools/secondary_analysis/analyze_lab_sync_qc.py --output-dir ../sync-qc-reproduction

python -B tools/secondary_analysis/bootstrap_student_peak_icc.py --verify
python -B tools/secondary_analysis/check_upright_z_omission.py --verify
python -B tools/secondary_analysis/check_subject2_hip_height_alignment.py --verify
python -B tools/secondary_analysis/analyze_lab_sync_qc.py --pytest-target tools/secondary_analysis/test_manuscript_checks.py
```

The checks reproduce all 12 Table IV bootstrap intervals using a single NumPy default_rng(2026), 10,000 participant-cluster draws per outcome, straight-on before 45 degrees, and RK/LK/RH/LH/Trunk/Depth order; the 28-frame upright diagnostic; and the 301-frame Subject 2 alignment diagnostic. Every participant's three recording means remain grouped. Geometry and alignment diagnostics do not alter primary results.

Results: [bootstrap JSON](outputs/secondary_analyses/manuscript_checks/bootstrap_student_peak_icc.json), [bootstrap CSV](outputs/secondary_analyses/manuscript_checks/bootstrap_student_peak_icc.csv), [upright JSON](outputs/secondary_analyses/manuscript_checks/upright_z_omission.json), [upright CSV](outputs/secondary_analyses/manuscript_checks/upright_z_omission.csv), [alignment JSON](outputs/secondary_analyses/manuscript_checks/subject2_hip_height_alignment.json), and [alignment CSV](outputs/secondary_analyses/manuscript_checks/subject2_hip_height_alignment.csv).

Entrypoints: [secondary runner](tools/secondary_analysis/run_all_secondary_analyses.py), [QC runner](tools/secondary_analysis/analyze_lab_sync_qc.py), [bootstrap script](tools/secondary_analysis/bootstrap_student_peak_icc.py), [upright script](tools/secondary_analysis/check_upright_z_omission.py), [alignment script](tools/secondary_analysis/check_subject2_hip_height_alignment.py), and [manuscript tests](tools/secondary_analysis/test_manuscript_checks.py).

### Validation-extension replay

Each entrypoint below runs its numerical verification in an isolated process. It creates owned temporary fixtures and caches, removes them on exit, and never invokes an analysis stage or changes bundled scientific outputs. Local `--stage` interfaces remain available for acquisition workflows with their original inputs; use `--verify` for this public release.

```text
python -B tools/secondary_analysis/export_publication_figures.py --verify
python -B tools/secondary_analysis/assemble_publication_figures.py --verify
python -B tools/secondary_analysis/analyze_lab_timing.py --verify
python -B tools/secondary_analysis/analyze_lab_coordinates.py --verify
python -B tools/secondary_analysis/analyze_uncertainty_holdout.py --verify
python -B tools/secondary_analysis/analyze_field_table4_table5_ci.py --verify
```

Entrypoints: [export_publication_figures](tools/secondary_analysis/export_publication_figures.py), [assemble_publication_figures](tools/secondary_analysis/assemble_publication_figures.py), [analyze_lab_timing](tools/secondary_analysis/analyze_lab_timing.py), [analyze_lab_coordinates](tools/secondary_analysis/analyze_lab_coordinates.py), [analyze_uncertainty_holdout](tools/secondary_analysis/analyze_uncertainty_holdout.py), [analyze_field_table4_table5_ci](tools/secondary_analysis/analyze_field_table4_table5_ci.py).

## Tests

```text
python -B tools/secondary_analysis/analyze_lab_sync_qc.py --pytest-target tests
python -B tools/secondary_analysis/analyze_lab_sync_qc.py --pytest-target tools/secondary_analysis/test_secondary_analyses.py
python -B tools/secondary_analysis/analyze_lab_sync_qc.py --pytest-target tools/secondary_analysis/test_lab_sync_qc.py
python -B tools/secondary_analysis/analyze_lab_sync_qc.py --pytest-target tools/secondary_analysis/test_manuscript_checks.py
```

Only two external-reference skips are expected in the existing suite: `test_trc_parser_reads_repository_validation_file` and `test_mot_biomechanical_extraction_reads_confirmed_columns`. Their private external reference inputs are not distributed. The secondary and manuscript suites permit no skips. The manuscript suite validates relative Markdown links across the release.

The six new suites use a thin wrapper around the unchanged isolated public runner:

```text
python -B tools/secondary_analysis/test_publication_figure_assembly.py --pytest-target tools/secondary_analysis/test_publication_figures.py
python -B tools/secondary_analysis/test_publication_figure_assembly.py --pytest-target tools/secondary_analysis/test_lab_timing.py
python -B tools/secondary_analysis/test_publication_figure_assembly.py --pytest-target tools/secondary_analysis/test_lab_coordinates.py
python -B tools/secondary_analysis/test_publication_figure_assembly.py --pytest-target tools/secondary_analysis/test_uncertainty_holdout.py
python -B tools/secondary_analysis/test_publication_figure_assembly.py --pytest-target tools/secondary_analysis/test_field_table4_table5_ci.py
python -B tools/secondary_analysis/test_publication_figure_assembly.py --pytest-target tools/secondary_analysis/test_publication_figure_assembly.py
```

Set `BIOMECH_RESTRICTED_NUMERICAL=1` to repeat a new suite with private diagnostic and raw-input reads blocked. The wrapper rejects unexpected skips. The following optional historical/acquisition checks skip in the lean public tree; their numerical counterparts remain mandatory:

| Suite/class | Expected skipped test |
| --- | --- |
| `PipelineComponentTests` | `test_trc_parser_reads_repository_validation_file` |
| `PipelineComponentTests` | `test_mot_biomechanical_extraction_reads_confirmed_columns` |
| Timing `NumericalTimingTests` | `test_v1_numerical_artifacts_and_frozen_copy_unchanged` |
| Timing `NumericalTimingTests` | `test_subject2_fitting_profiles_match_v1_when_pilot_exists` |
| Timing `BoundaryRuleTests` | `test_historical_v1_threshold_parity` |
| Timing `V3ProtocolTests` | `test_historical_v2_numerical_seals_are_preserved` |
| Timing `OptionalLocalVideoTests` | `test_local_video_decodes_without_writing_frames` |
| Coordinates `PilotNumericalTests` | `test_actual_image_parity_replay` |
| Coordinates `FinalNumericalTests` | `test_fresh_image_landmark_parity_replay_all_45` |
| Coordinates `OptionalVideoTests` | `test_local_video_dimensions_and_first_frame` |
| Uncertainty `PreparedTests` | `test_historical_private_source_receipts` |
| Field CI `PreparedTests` | `test_historical_private_receipt_bindings` |
| Assembly `SourceAndLayoutTests` | `test_all_sixteen_candidate_receipts_match` |

Missing retained numerical inputs are failures. The 42 sanitized student reports are checked by strict canonical JSON after removing only the root `input_root` field. Exact path/hash exceptions identify omitted historical artifacts; they do not exempt other missing files. Raw world-landmark integrity, reconstructed smoothing and scoring, all six final figures, and parity at absolute tolerance `1e-12` remain checked.

## Integrity and documentation

The [historical audit](diagnostics/golden_dataset_audit_report_final.md) records the original private dataset's 17,010-check PASS result before release sanitization. It is historical evidence, not a checksum certification of this release. Raw filenames and private inventories are omitted.

[release_checksums.sha256](release_checksums.sha256) covers every v1.1.0 distributed file except itself using sorted repository-relative POSIX paths. Original seals preserve historical implementation and source provenance, including relative references to omitted artifacts; the release checksum binds the amended public code and distributed bytes. Check hashes and absence of unlisted files. This establishes distributed-byte integrity, not consent or ethics approval.

See [technical architecture](TECHNICAL_ARCHITECTURE.md), [schema changelog](Kinematic_Audit_Changelog.md), and the preserved [MIT license](LICENSE.md).
