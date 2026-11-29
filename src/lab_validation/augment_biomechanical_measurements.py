"""Regenerate integrated primary biomechanical metrics from existing trial artifacts.

Pipeline role:
    Laboratory regeneration utility that reads cached raw MediaPipe landmarks
    and source TRC/MOT inputs, reruns derived geometry/holdout reporting, and
    records completed/failed subject-camera outcomes. No video inference is
    repeated. Uses the same raw primary schema-v4 definitions as the runner.

Notes:
    This utility writes derived artifacts and is not a read-only inspector.
    Preserve pre-existing research outputs before any separately authorized
    regeneration. Its local JSON writer retains historical serialization
    behavior; unlike the main runner it does not set allow_nan=False.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.lab_validation.compare_validation_metrics import compare_validation_metrics
from src.lab_validation.mot_biomechanical_extraction import extract_lab_biomechanical_data
from src.lab_validation.run_pipeline import DEFAULT_OUTPUT_ROOT, resolve_output_root
from src.lab_validation.sync_knee_angles import synchronize_knee_angles
from src.lab_validation.trc_angle_extraction import extract_lab_knee_angles
from src.shared.calculate_biomechanical_angles import calculate_biomechanical_angles
from src.shared.calculate_knee_angle import calculate_knee_angles
from src.shared.smooth_landmarks import smooth_landmarks


SUBJECTS = tuple(f"subject{number}" for number in (2, 3, 4, 5, 7, 8, 9, 10, 11))
CAMERAS = ("Cam0", "Cam1", "Cam2", "Cam3", "Cam4")


def _paths(subject, camera, movement, output_root=None):
    """Resolve cached landmark, laboratory source, and regenerated artifact locations.

    Args:
        subject (str): Laboratory subject folder, for example subject2.
        camera (str): Laboratory camera folder, for example Cam4.
        movement (str): Trial stem; default reporting uses squats1 only.
        output_root (str or pathlib.Path or None): Versioned child of
            outputs/lab_validation; None selects v4.

    Returns:
        dict[str, pathlib.Path]: Source/derived paths under the selected versioned root.
    """
    root = resolve_output_root(output_root) / movement / subject / camera
    source = PROJECT_ROOT / "LabValidation_withVideos" / subject
    return {
        "root": root,
        "raw": root / "mediapipe_landmarks.csv",
        "smoothed": root / "mediapipe_landmarks_smoothed.csv",
        "knee": root / "mediapipe_knee_angles.csv",
        "mp_bio": root / "mediapipe_biomechanical_angles.csv",
        "sync": root / "synchronized_scoring_angles.csv",
        "sync_info": root / "synchronization.json",
        "metrics": root / "metrics.json",
        "trc": source / "MarkerData" / "Mocap" / f"{movement}.trc",
        "mot": source / "OpenSimData" / "Video" / "OpenPose_highAccuracy" / "2-cameras" / "IK" / f"{movement}.mot",
        "lab_trc": root / "lab_knee_angles.csv",
        "lab_mot": root / "lab_mot_biomechanical.csv",
    }


def _write_json(path, payload):
    """Write regeneration metadata using the existing serializer behavior.

    Args:
        path (pathlib.Path): Destination JSON path; parents are created.
        payload (object): JSON-serializable report or manifest.

    Returns:
        None. Writes JSON without an explicit non-finite-number prohibition.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def augment_trial(subject, camera, movement="squats1", output_root=None):
    """Rebuild all v4 derived artifacts from cached raw landmarks without video extraction.

    Rebuild one raw-landmark-derived trial using the locked shared methods.

    Args:
        subject (str): Laboratory subject folder, for example subject2.
        camera (str): Laboratory camera folder, for example Cam4.
        movement (str): Trial stem; default reporting uses squats1 only.
        output_root (str or pathlib.Path or None): Versioned child of
            outputs/lab_validation; None selects v4.

    Returns:
        dict: Subject/camera identity, completion status, and metrics path.

    Raises:
        FileNotFoundError: Raw landmarks, TRC, or MOT input is absent.
        ValueError: Parsing, geometry, synchronization, or output-root validation fails.
    """
    paths = _paths(subject, camera, movement, output_root)
    for key in ("raw", "trc", "mot"):
        if not paths[key].exists():
            raise FileNotFoundError(f"Missing required {key} input: {paths[key]}")
    # Regenerate from raw landmarks so this derivation applies the one
    # allowed landmark filter once, never smoothing already-smoothed angles.
    smooth_landmarks(paths["raw"], paths["smoothed"])
    calculate_knee_angles(paths["smoothed"], paths["knee"])
    calculate_biomechanical_angles(paths["smoothed"], paths["mp_bio"])
    extract_lab_knee_angles(paths["trc"], paths["lab_trc"])
    extract_lab_biomechanical_data(paths["mot"], paths["trc"], paths["lab_mot"])
    _, synchronization = synchronize_knee_angles(paths["knee"], paths["lab_trc"], paths["sync"])
    _write_json(paths["sync_info"], synchronization)
    metrics = compare_validation_metrics(
        paths["sync"], paths["mp_bio"], paths["lab_trc"], paths["lab_mot"], paths["root"], subject, camera,
        movement, synchronization,
    )
    _write_json(paths["metrics"], metrics)
    return {"subject": subject, "camera": camera, "status": "complete", "metrics": str(paths["metrics"])}


def run_augmentation(movement="squats1", subjects=None, cameras=None, output_root=None):
    """Regenerate integrated primary reports for completed trials.

    Attempt selected trial regenerations and retain each failure in a manifest.

    Args:
        movement (str): Trial stem; default reporting uses squats1 only.
        subjects (Iterable[str] or None): Subject filter; falsey selects the
            available/default cohort.
        cameras (Iterable[str] or None): Camera filter; falsey selects available/default
            cameras.
        output_root (str or pathlib.Path or None): Versioned child of
            outputs/lab_validation; None selects v4.

    Returns:
        tuple[pathlib.Path, list[dict]]: Manifest path and all trial outcome records.
    """
    chosen_subjects = tuple(subjects or SUBJECTS)
    chosen_cameras = tuple(cameras or CAMERAS)
    records = []
    for subject in chosen_subjects:
        for camera in chosen_cameras:
            try:
                records.append(augment_trial(subject, camera, movement, output_root))
            except Exception as error:
                records.append({"subject": subject, "camera": camera, "status": "failed", "error": str(error)})
    manifest = {"movement": movement, "requested_trials": len(chosen_subjects) * len(chosen_cameras), "records": records}
    manifest_path = resolve_output_root(output_root) / "batches" / f"{movement}_biomechanical_regeneration_manifest.json"
    _write_json(manifest_path, manifest)
    return manifest_path, records


def main():
    """Parse regeneration filters and print the resulting manifest path.

    Returns:
        None. Executes the selected regeneration and writes its artifacts.

    Raises:
        SystemExit: Command-line parsing fails.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--movement", default="squats1")
    parser.add_argument("--subjects", nargs="*")
    parser.add_argument("--cameras", nargs="*")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()
    manifest, _ = run_augmentation(args.movement, args.subjects, args.cameras, args.output_root)
    print(manifest)


if __name__ == "__main__":
    main()
