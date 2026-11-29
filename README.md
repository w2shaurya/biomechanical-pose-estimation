# Smartphone Squat Biomechanics: Golden Dataset (N=21)

This release distributes de-identified numeric kinematics, locked primary scripts and tests, secondary analyses, and figures. Identifiable participant recordings, private acquisition filename inventories, manuscript drafts, and private workspace verification snapshots are excluded. Condition-based provenance aliases are retained; they do not identify participants.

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

## Reproduction and verification

Run from the repository root. Verification recreates results temporarily without overwriting bundled outputs. Fresh-output destinations must not exist and must be outside both protected project folders.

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

## Tests

```text
python -B tools/secondary_analysis/analyze_lab_sync_qc.py --pytest-target tests
python -B tools/secondary_analysis/analyze_lab_sync_qc.py --pytest-target tools/secondary_analysis/test_secondary_analyses.py
python -B tools/secondary_analysis/analyze_lab_sync_qc.py --pytest-target tools/secondary_analysis/test_lab_sync_qc.py
python -B tools/secondary_analysis/analyze_lab_sync_qc.py --pytest-target tools/secondary_analysis/test_manuscript_checks.py
```

Only two external-reference skips are expected in the existing suite: `test_trc_parser_reads_repository_validation_file` and `test_mot_biomechanical_extraction_reads_confirmed_columns`. Their private external reference inputs are not distributed. The secondary and manuscript suites permit no skips. The manuscript suite validates relative Markdown links across the release.

## Integrity and documentation

The [historical audit](diagnostics/golden_dataset_audit_report_final.md) records the original private dataset's 17,010-check PASS result before release sanitization. It is historical evidence, not a checksum certification of this release. Raw filenames and private inventories are omitted.

[release_checksums.sha256](release_checksums.sha256) covers every distributed file except itself using sorted repository-relative POSIX paths. Check hashes and absence of unlisted files. This establishes distributed-byte integrity, not consent or ethics approval.

See [technical architecture](TECHNICAL_ARCHITECTURE.md), [schema changelog](Kinematic_Audit_Changelog.md), and the preserved [MIT license](LICENSE.md).
