"""Command-line runner for primary raw biomechanical validation.

Pipeline role:
    Laboratory single-trial/batch orchestrator. Resolves video/TRC/MOT triplets,
    invokes shared landmark geometry, derives matched laboratory references,
    fits the locked holdout offset, and writes raw schema-v4 metrics/plots.
    Batch mode checkpoints each outcome and aggregates successful trials with
    cameras first averaged within subjects. Smartphone analyses are separate.

Notes:
    Primary comparisons are uncalibrated. The fitting/scoring split is 30/70,
    laboratory interpolation is bounded, and only landmarks are smoothed.
    The default movement is squats1. Path validation confines writes beneath
    outputs/lab_validation but is not an overwrite-protection mechanism;
    callers must preserve prior artifacts and choose an appropriate new root.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.lab_validation.compare_validation_metrics import METRICS_SCHEMA_VERSION, compare_validation_metrics
from src.lab_validation.mot_biomechanical_extraction import extract_lab_biomechanical_data
from src.lab_validation.sync_knee_angles import synchronize_knee_angles
from src.lab_validation.trc_angle_extraction import extract_lab_knee_angles
from src.shared.calculate_biomechanical_angles import calculate_biomechanical_angles
from src.shared.calculate_knee_angle import calculate_knee_angles
from src.shared.media_pipe_extraction import extract_mediapipe_landmarks
from src.shared.smooth_landmarks import smooth_landmarks


LAB_VALIDATION_ROOT = PROJECT_ROOT / "outputs" / "lab_validation"
DEFAULT_OUTPUT_ROOT = LAB_VALIDATION_ROOT / "v4"
PLOT_FILENAMES = tuple(
    f"{measurement}_validation.png"
    for measurement in (
        "right_knee", "left_knee", "right_hip", "left_hip", "trunk_inclination", "squat_depth",
        "lumbar_flexion_proxy",
    )
)
AGGREGATE_METRIC_COLUMNS = (
    "MAE", "RMSE", "nRMSE_percent", "correlation", "ICC",
    "mean_bias", "upper_loa_95", "lower_loa_95",
)


def resolve_output_root(output_root=None):
    """Resolve an output root while preventing writes into legacy artifact trees.

    Resolve the laboratory container boundary without creating directories.

    Args:
        output_root (str or pathlib.Path or None): Versioned child of
            outputs/lab_validation; None selects v4.

    Returns:
        pathlib.Path: Absolute versioned output root.

    Raises:
        ValueError: Root equals or lies outside the laboratory-validation container.
    """
    candidate = Path(output_root) if output_root is not None else DEFAULT_OUTPUT_ROOT
    candidate = candidate.resolve()
    container = LAB_VALIDATION_ROOT.resolve()
    if candidate == container or not candidate.is_relative_to(container):
        raise ValueError(f"Output root must be a versioned subdirectory of {container}")
    return candidate


def build_paths(subject, camera, movement, output_root=None):
    """Return source inputs and isolated laboratory-validation output locations.

    Map a trial identity to source and derived artifact paths.

    Args:
        subject (str): Laboratory subject folder, for example subject2.
        camera (str): Laboratory camera folder, for example Cam4.
        movement (str): Trial stem; default reporting uses squats1 only.
        output_root (str or pathlib.Path or None): Versioned child of
            outputs/lab_validation; None selects v4.

    Returns:
        dict[str, pathlib.Path]: Video/TRC/MOT sources, trial directory, and artifact
            paths.

    Raises:
        ValueError: Requested output root violates the container boundary.
    """
    video = (PROJECT_ROOT / "LabValidation_withVideos" / subject / "VideoData" / "Session0"
             / camera / movement / f"{movement}_syncdWithMocap.avi")
    trc = PROJECT_ROOT / "LabValidation_withVideos" / subject / "MarkerData" / "Mocap" / f"{movement}.trc"
    mot = (PROJECT_ROOT / "LabValidation_withVideos" / subject / "OpenSimData" / "Video" /
           "OpenPose_highAccuracy" / "2-cameras" / "IK" / f"{movement}.mot")
    trial_root = resolve_output_root(output_root) / movement / subject / camera
    return {
        "video": video, "trc": trc, "mot": mot, "root": trial_root,
        "mp_raw": trial_root / "mediapipe_landmarks.csv",
        "mp_smoothed": trial_root / "mediapipe_landmarks_smoothed.csv",
        "knee_angles": trial_root / "mediapipe_knee_angles.csv",
        "mp_biomechanical": trial_root / "mediapipe_biomechanical_angles.csv",
        "lab_angles": trial_root / "lab_knee_angles.csv",
        "lab_mot": trial_root / "lab_mot_biomechanical.csv",
        "synced": trial_root / "synchronized_scoring_angles.csv",
        "metrics": trial_root / "metrics.json",
        "sync_info": trial_root / "synchronization.json",
    }


def _write_json(path, payload):
    """Write primary JSON with explicit rejection of non-finite values.

    Args:
        path (str or pathlib.Path): Output JSON path; parent directories are created.
        payload (object): JSON-ready metrics, synchronization, manifest, or summary
            payload.

    Returns:
        None. Serializes payload at path.

    Raises:
        ValueError: Payload contains NaN/infinity.
        OSError: Destination cannot be created or written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def _primary_artifacts_exist(paths):
    """Check presence of the intermediate files used by the reuse branch.

    Args:
        paths (dict[str, pathlib.Path]): Trial path mapping from build_paths.

    Returns:
        bool: Whether the five reuse-required intermediate paths exist.
    """
    return all(paths[key].exists() for key in ("mp_biomechanical", "lab_angles", "lab_mot", "synced", "sync_info"))


def _current_trial_artifacts_exist(subject, camera, movement, output_root=None):
    """Return whether a checkpointed trial has the complete current metric report.

    Validate completion against active schema, primary measurements, and plots.

    Args:
        subject (str): Laboratory subject folder, for example subject2.
        camera (str): Laboratory camera folder, for example Cam4.
        movement (str): Trial stem; default reporting uses squats1 only.
        output_root (str or pathlib.Path or None): Versioned child of
            outputs/lab_validation; None selects v4.

    Returns:
        bool: True only if required reports/tables/plots and the current primary schema
            are present.
    """
    paths = build_paths(subject, camera, movement, output_root)
    required_paths = (paths["metrics"], paths["synced"], paths["sync_info"], paths["root"] / "synchronized_biomechanical_scoring.csv")
    if not all(path.exists() for path in required_paths) or not all((paths["root"] / name).exists() for name in PLOT_FILENAMES):
        return False
    try:
        metrics = json.loads(paths["metrics"].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    primary = metrics.get("primary_raw_mediapipe_vs_lab", {})
    required_measurements = {"right_knee", "left_knee", "right_hip", "left_hip", "trunk_inclination", "squat_depth"}
    return metrics.get("schema_version") == METRICS_SCHEMA_VERSION and required_measurements <= set(primary)


def process_trial(
    subject,
    camera,
    movement="squats1",
    fit_fraction=0.30,
    reuse_existing=False,
    output_root=None,
    reuse_raw_landmarks_from=None,
):
    """Run one complete raw primary validation trial.

    Coordinate a complete trial or requested intermediate reuse and write raw reports.

    Args:
        subject (str): Laboratory subject folder, for example subject2.
        camera (str): Laboratory camera folder, for example Cam4.
        movement (str): Trial stem; default reporting uses squats1 only.
        fit_fraction (float): Synchronization fitting fraction; locked study value is
            0.30.
        reuse_existing (bool): Reuse available primary intermediate artifacts when
            requested.
        output_root (str or pathlib.Path or None): Versioned child of
            outputs/lab_validation; None selects v4.
        reuse_raw_landmarks_from (str or pathlib.Path or None): Read-only source tree
            from which raw landmarks are copied.

    Returns:
        dict: Trial identity, path mapping, and synchronization provenance.

    Raises:
        FileNotFoundError: Required source or requested reusable landmark file is
            absent.
        ValueError: Geometry, parsing, synchronization, reporting, or output-root
            validation fails.
    """
    paths = build_paths(subject, camera, movement, output_root)
    for key in ("video", "trc", "mot"):
        if not paths[key].exists():
            raise FileNotFoundError(f"Missing {key}: {paths[key]}")
    if reuse_existing and _primary_artifacts_exist(paths):
        sync_info = json.loads(paths["sync_info"].read_text(encoding="utf-8"))
        extract_lab_knee_angles(paths["trc"], paths["lab_angles"])
        extract_lab_biomechanical_data(paths["mot"], paths["trc"], paths["lab_mot"])
    else:
        if reuse_raw_landmarks_from is None:
            extract_mediapipe_landmarks(paths["video"], paths["mp_raw"])
        else:
            source_root = Path(reuse_raw_landmarks_from).resolve()
            source_raw = source_root / movement / subject / camera / "mediapipe_landmarks.csv"
            if not source_raw.exists():
                raise FileNotFoundError(f"Missing reusable raw landmark input: {source_raw}")
            paths["mp_raw"].parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_raw, paths["mp_raw"])
        smooth_landmarks(paths["mp_raw"], paths["mp_smoothed"])
        calculate_knee_angles(paths["mp_smoothed"], paths["knee_angles"])
        calculate_biomechanical_angles(paths["mp_smoothed"], paths["mp_biomechanical"])
        extract_lab_knee_angles(paths["trc"], paths["lab_angles"])
        extract_lab_biomechanical_data(paths["mot"], paths["trc"], paths["lab_mot"])
        _, sync_info = synchronize_knee_angles(
            paths["knee_angles"], paths["lab_angles"], paths["synced"], fit_fraction=fit_fraction
        )
        _write_json(paths["sync_info"], sync_info)
    metrics = compare_validation_metrics(
        paths["synced"], paths["mp_biomechanical"], paths["lab_angles"], paths["lab_mot"], paths["root"],
        subject, camera, movement, sync_info,
    )
    _write_json(paths["metrics"], metrics)
    return {"subject": subject, "camera": camera, "movement": movement, "paths": paths, "sync_info": sync_info}


def _process_batch_trial(arguments):
    """Expose a positional trial invocation for process-pool workers.

    Args:
        arguments (tuple): Positional process_trial arguments prepared by run_batch.

    Returns:
        dict: process_trial result; worker exceptions propagate to the batch recorder.
    """
    return process_trial(*arguments)


def discover_trials(movement="squats1", subjects=None, cameras=None):
    """Discover source video/TRC/MOT triplets under the OpenCap Session0 layout.

    List complete source triplets matching the movement and optional filters.

    Args:
        movement (str): Trial stem; default reporting uses squats1 only.
        subjects (Iterable[str] or None): Subject filter; falsey selects the
            available/default cohort.
        cameras (Iterable[str] or None): Camera filter; falsey selects available/default
            cameras.

    Returns:
        list[tuple[str, str]]: Available subject-camera pairs; no output files are
            written.
    """
    data_root = PROJECT_ROOT / "LabValidation_withVideos"
    chosen_subjects = set(subjects) if subjects else None
    chosen_cameras = set(cameras) if cameras else None
    trials = []
    for subject_dir in sorted(data_root.glob("subject*")):
        subject = subject_dir.name
        if chosen_subjects and subject not in chosen_subjects:
            continue
        trc = subject_dir / "MarkerData" / "Mocap" / f"{movement}.trc"
        mot = (subject_dir / "OpenSimData" / "Video" / "OpenPose_highAccuracy" / "2-cameras" / "IK" /
               f"{movement}.mot")
        for camera_dir in sorted((subject_dir / "VideoData" / "Session0").glob("Cam*")):
            camera = camera_dir.name
            if chosen_cameras and camera not in chosen_cameras:
                continue
            video = camera_dir / movement / f"{movement}_syncdWithMocap.avi"
            if video.exists() and trc.exists() and mot.exists():
                trials.append((subject, camera))
    return trials


def _aggregate_row(subject, camera, movement, measurement, values, unit, count_type, degree_keys):
    """Normalize one metrics.json block into a unit-explicit aggregate CSV row.

    Translate degree/ratio metric keys into a common unit-labelled row.

    Args:
        subject (str): Laboratory subject folder, for example subject2.
        camera (str): Laboratory camera folder, for example Cam4.
        movement (str): Trial stem; default reporting uses squats1 only.
        measurement (str): Primary continuous or peak-flexion measurement key.
        values (dict): One stored measurement metric block.
        unit (str): Degrees or normalized_length_ratio.
        count_type (str): Frame or repetition observation unit.
        degree_keys (bool): Select degree-suffixed source fields when True.

    Returns:
        dict: One flat row containing identity, unit/count metadata, and agreement
            statistics.
    """
    row = {
        "subject": subject,
        "camera": camera,
        "movement": movement,
        "measurement": measurement,
        "unit": unit,
        "count_type": count_type,
        "count": values.get("frame_count", values.get("repetition_count")),
        "MAE": values.get("MAE_degrees" if degree_keys else "MAE"),
        "RMSE": values.get("RMSE_degrees" if degree_keys else "RMSE"),
        "nRMSE_percent": values.get("nRMSE_percent"),
        "correlation": values.get("correlation"),
        "ICC": values.get("ICC"),
        "mean_bias": values.get("mean_bias_degrees" if degree_keys else "mean_bias"),
        "upper_loa_95": values.get("upper_loa_95_degrees" if degree_keys else "upper_loa_95"),
        "lower_loa_95": values.get("lower_loa_95_degrees" if degree_keys else "lower_loa_95"),
    }
    return row


def _aggregate(records, movement, output_root=None):
    """Write unit-aware trial and subject-balanced cohort metrics for schema v3.

    Aggregate the active schema-v4 reports; the retained opening v3 label is historical.

    Args:
        records (list[dict]): Successful trial records with identities and metrics
            paths.
        movement (str): Trial stem; default reporting uses squats1 only.
        output_root (str or pathlib.Path or None): Versioned child of
            outputs/lab_validation; None selects v4.

    Returns:
        tuple[pathlib.Path, pathlib.Path]: Trial-level CSV and subject-balanced summary
            JSON.
    """
    rows = []
    for record in records:
        metrics = json.loads(record["paths"]["metrics"].read_text(encoding="utf-8"))
        primary = metrics["primary_raw_mediapipe_vs_lab"]
        for measurement in ("right_knee", "left_knee", "right_hip", "left_hip", "trunk_inclination"):
            rows.append(_aggregate_row(
                record["subject"], record["camera"], movement, measurement, primary[measurement],
                "degrees", "frame", degree_keys=True,
            ))
        rows.append(_aggregate_row(
            record["subject"], record["camera"], movement, "squat_depth", primary["squat_depth"],
            "normalized_length_ratio", "repetition", degree_keys=False,
        ))
        for measurement in ("right_knee", "left_knee", "right_hip", "left_hip"):
            rows.append(_aggregate_row(
                record["subject"], record["camera"], movement, f"{measurement}_peak_flexion",
                primary[measurement]["peak_flexion_error"], "degrees", "repetition", degree_keys=True,
            ))

    columns = ("subject", "camera", "movement", "measurement", "unit", "count_type", "count", *AGGREGATE_METRIC_COLUMNS)
    frame = pd.DataFrame(rows, columns=columns)
    if not frame.empty:
        frame = frame.sort_values(["subject", "camera", "measurement"]).reset_index(drop=True)
    output_dir = resolve_output_root(output_root) / "batches"
    output_dir.mkdir(parents=True, exist_ok=True)
    trial_csv = output_dir / f"{movement}_aggregate_metrics.csv"
    frame.to_csv(trial_csv, index=False)

    summary = []
    if not frame.empty:
        # Average cameras within each subject first so a subject with more
        # available camera results cannot dominate the cohort mean.
        group_columns = ["subject", "measurement", "unit", "count_type"]
        subject_means = frame.groupby(group_columns, as_index=False)[list(AGGREGATE_METRIC_COLUMNS)].mean()
        for (measurement, unit, count_type), group in subject_means.groupby(["measurement", "unit", "count_type"], sort=True):
            entry = {
                "measurement": measurement,
                "unit": unit,
                "count_type": count_type,
                "subject_count": int(group["subject"].nunique()),
            }
            for column in AGGREGATE_METRIC_COLUMNS:
                values = group[column].dropna()
                entry[f"mean_subject_{column}"] = float(values.mean()) if not values.empty else None
                entry[f"subject_count_{column}"] = int(values.count())
            summary.append(entry)
    summary_json = output_dir / f"{movement}_aggregate_summary.json"
    _write_json(summary_json, {
        "movement": movement,
        "metrics_schema_version": METRICS_SCHEMA_VERSION,
        "summary": summary,
        "source_csv": str(trial_csv),
    })
    return trial_csv, summary_json


def run_batch(
    movement="squats1",
    subjects=None,
    cameras=None,
    fit_fraction=0.30,
    reuse_existing=False,
    workers=1,
    output_root=None,
    reuse_raw_landmarks_from=None,
):
    """Process the available raw-validation cohort with per-trial checkpoints.

    Resume compatible completed trials and record every requested trial outcome.

    Args:
        movement (str): Trial stem; default reporting uses squats1 only.
        subjects (Iterable[str] or None): Subject filter; falsey selects the
            available/default cohort.
        cameras (Iterable[str] or None): Camera filter; falsey selects available/default
            cameras.
        fit_fraction (float): Synchronization fitting fraction; locked study value is
            0.30.
        reuse_existing (bool): Reuse available primary intermediate artifacts when
            requested.
        workers (int): Positive number of trial workers; one runs sequentially.
        output_root (str or pathlib.Path or None): Versioned child of
            outputs/lab_validation; None selects v4.
        reuse_raw_landmarks_from (str or pathlib.Path or None): Read-only source tree
            from which raw landmarks are copied.

    Returns:
        pathlib.Path: Final batch manifest with completion/failure counts and aggregate
            paths.

    Raises:
        ValueError: No matching complete source triplets, invalid worker count, or
            unsafe output root.
        OSError: Checkpoint or aggregate files cannot be written.
    """
    trial_pairs = discover_trials(movement, subjects, cameras)
    if not trial_pairs:
        raise ValueError("No complete video/TRC/MOT trial triplets match the requested filters.")
    resolved_output_root = resolve_output_root(output_root)
    checkpoint = resolved_output_root / "batches" / f"{movement}_manifest.checkpoint.json"

    if workers < 1:
        raise ValueError("workers must be at least 1")
    requested_pairs = sorted(trial_pairs)
    manifest = None
    if checkpoint.exists():
        try:
            candidate = json.loads(checkpoint.read_text(encoding="utf-8"))
            candidate_pairs = sorted((item["subject"], item["camera"]) for item in candidate.get("trials", []))
            # Checkpoint reuse requires matching analysis settings and requested
            # trial pairs; a different cohort/configuration is not a valid resume.
            compatible = (
                candidate.get("metrics_schema_version") == METRICS_SCHEMA_VERSION
                and candidate.get("movement") == movement
                and candidate.get("fit_fraction") == fit_fraction
                and candidate.get("reuse_existing") == bool(reuse_existing)
                and candidate_pairs == requested_pairs
            )
            if compatible:
                manifest = candidate
        except (OSError, ValueError, TypeError, KeyError):
            manifest = None
    if manifest is None:
        manifest = {
            "movement": movement,
            "fit_fraction": fit_fraction,
            "reuse_existing": bool(reuse_existing),
            "metrics_schema_version": METRICS_SCHEMA_VERSION,
            "requested_trials": len(requested_pairs),
            "trials": [{"subject": subject, "camera": camera, "status": "pending"} for subject, camera in requested_pairs],
        }

    trial_entries = {(entry["subject"], entry["camera"]): entry for entry in manifest["trials"]}
    for subject, camera in requested_pairs:
        entry = trial_entries[(subject, camera)]
        if entry.get("status") == "complete" and not _current_trial_artifacts_exist(subject, camera, movement, resolved_output_root):
            entry.clear()
            entry.update({"subject": subject, "camera": camera, "status": "pending"})
        elif entry.get("status") != "complete" and _current_trial_artifacts_exist(
            subject, camera, movement, resolved_output_root
        ):
            entry.clear()
            entry.update({"subject": subject, "camera": camera, "status": "complete", "resumed": True})

    # Persist outcomes as they finish so an interrupted batch can resume
    # completed work while retaining an explicit failure manifest.
    def write_checkpoint():
        """Persist the enclosing batch manifest after each recorded outcome.

        Returns:
            None. Writes the captured manifest to the captured checkpoint path.
        """
        _write_json(checkpoint, manifest)

    def record_result(subject, camera, error=None):
        """Update the enclosing trial entry and checkpoint failure details immediately.

        Args:
            subject (str): Laboratory subject folder, for example subject2.
            camera (str): Laboratory camera folder, for example Cam4.
            error (Exception or None): Captured trial failure, or None for completion.

        Returns:
            None. Mutates the captured manifest entry and writes the checkpoint.
        """
        entry = trial_entries[(subject, camera)]
        entry.clear()
        entry.update({"subject": subject, "camera": camera})
        if error is None:
            entry["status"] = "complete"
        else:
            entry.update({"status": "failed", "error": str(error), "traceback": traceback.format_exc()})
        write_checkpoint()

    pending_pairs = [
        (subject, camera) for subject, camera in requested_pairs
        if trial_entries[(subject, camera)].get("status") != "complete"
    ]
    arguments = [
        (subject, camera, movement, fit_fraction, reuse_existing, resolved_output_root, reuse_raw_landmarks_from)
        for subject, camera in pending_pairs
    ]
    if workers == 1:
        for item, (subject, camera) in zip(arguments, pending_pairs):
            try:
                process_trial(*item)
                record_result(subject, camera)
            except Exception as error:
                record_result(subject, camera, error=error)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_process_batch_trial, item): item[:2] for item in arguments}
            for future in as_completed(futures):
                subject, camera = futures[future]
                try:
                    future.result()
                    record_result(subject, camera)
                except Exception as error:
                    record_result(subject, camera, error=error)

    successful = [
        {
            "subject": subject,
            "camera": camera,
            "movement": movement,
            "paths": build_paths(subject, camera, movement, resolved_output_root),
        }
        for subject, camera in requested_pairs
        if trial_entries[(subject, camera)].get("status") == "complete"
        and _current_trial_artifacts_exist(subject, camera, movement, resolved_output_root)
    ]
    aggregate_csv, aggregate_json = _aggregate(successful, movement, resolved_output_root)
    manifest.update({
        "successful_trials": len(successful),
        "failed_trials": sum(entry.get("status") == "failed" for entry in manifest["trials"]),
        "aggregate_metrics_csv": str(aggregate_csv),
        "aggregate_summary_json": str(aggregate_json),
    })
    manifest_path = resolved_output_root / "batches" / f"{movement}_manifest.json"
    _write_json(manifest_path, manifest)
    write_checkpoint()
    return manifest_path


def main():
    """Dispatch command-line options to single-trial or checkpointed batch processing.

    Returns:
        None. Writes artifacts through the selected processing path.

    Raises:
        SystemExit: CLI arguments cannot be parsed.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("single", "batch"), default="single")
    parser.add_argument("--subject", default="subject2")
    parser.add_argument("--camera", default="Cam4")
    parser.add_argument("--movement", default="squats1")
    parser.add_argument("--subjects", nargs="*", help="Optional batch subject filter")
    parser.add_argument("--cameras", nargs="*", help="Optional batch camera filter")
    parser.add_argument("--fit-fraction", type=float, default=0.30)
    parser.add_argument("--reuse-existing", action="store_true", help="Reuse existing primary intermediate artifacts")
    parser.add_argument(
        "--reuse-raw-landmarks-from",
        type=Path,
        help="Copy previously extracted raw landmarks from this read-only output root before recomputing all derived outputs",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Versioned output root beneath outputs/lab_validation (default: v4)",
    )
    parser.add_argument("--workers", type=int, default=1, help="Parallel video workers for batch processing")
    args = parser.parse_args()
    if args.mode == "single":
        process_trial(
            args.subject,
            args.camera,
            args.movement,
            args.fit_fraction,
            args.reuse_existing,
            args.output_root,
            args.reuse_raw_landmarks_from,
        )
    else:
        print(
            "Batch complete. Manifest: "
            f"{run_batch(args.movement, args.subjects, args.cameras, args.fit_fraction, args.reuse_existing, args.workers, args.output_root, args.reuse_raw_landmarks_from)}"
        )


if __name__ == "__main__":
    main()
