"""Deterministically audit cached-pipeline metric reproducibility.

This tool never invokes MediaPipe video extraction and never writes beneath
``outputs/lab_validation``. All regenerated artifacts are isolated in a
scratch directory.


Pipeline role:
    Separately invoked laboratory reproducibility audit. Loads saved baseline
    metrics and cached raw landmarks, rebuilds derived stages in a caller-
    supplied or temporary scratch directory, compares selected metric fields,
    and verifies baseline metric hashes. Stops at the first camera mismatch.

Notes:
    This utility recomputes derived stages and is not needed for comment-only
    equivalence checks. It must not be invoked on production destinations for
    a documentation task. Audit JSON retains allow_nan=True; primary JSON
    finite-number guarantees are specified in the main reporting modules.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.lab_validation.compare_validation_metrics import compare_validation_metrics
from src.lab_validation.mot_biomechanical_extraction import extract_lab_biomechanical_data
from src.lab_validation.run_pipeline import DEFAULT_OUTPUT_ROOT, build_paths, resolve_output_root
from src.lab_validation.sync_knee_angles import synchronize_knee_angles
from src.lab_validation.trc_angle_extraction import extract_lab_knee_angles
from src.shared.calculate_biomechanical_angles import calculate_biomechanical_angles
from src.shared.calculate_knee_angle import calculate_knee_angles
from src.shared.smooth_landmarks import smooth_landmarks


DEFAULT_CAMERAS = ("Cam0", "Cam1", "Cam2", "Cam3", "Cam4")
COMPARISON_FIELDS = (
    "schema_version",
    "primary_raw_mediapipe_vs_lab",
    "supplementary_mediapipe_vs_lab",
    "synchronization",
    "measurement_provenance",
    "viewpoint_limitations",
)


def sha256_file(path: Path) -> str:
    """Identify the exact stored bytes of a baseline artifact.

    Args:
        path (pathlib.Path): Existing file to hash.

    Returns:
        str: Hexadecimal SHA-256 digest.

    Raises:
        OSError: File cannot be read.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _is_number(value):
    """Distinguish supported Python/NumPy numerical scalars from booleans.

    Args:
        value (object): Candidate leaf value from a metric structure.

    Returns:
        bool: True for int/float and NumPy equivalents, excluding bool.
    """
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def compare_metric_values(baseline, recomputed, tolerance, path=""):
    """Return recursive structural and numeric mismatches for two JSON values.

    Recursively compare structure and scalars with an absolute numerical tolerance.

    Args:
        baseline (object): Original JSON-like metric value.
        recomputed (object): Recomputed counterpart.
        tolerance (float): Maximum allowed absolute finite numeric difference.
        path (str): Current dotted/indexed metric location for discrepancy records.

    Returns:
        list[dict]: Structural/value differences and absolute deltas; paired NaNs match.
    """
    differences = []
    if isinstance(baseline, dict) and isinstance(recomputed, dict):
        baseline_keys, recomputed_keys = set(baseline), set(recomputed)
        for key in sorted(baseline_keys - recomputed_keys):
            differences.append({"metric": f"{path}.{key}".strip("."), "baseline": baseline[key],
                                "recomputed": "<missing>", "absolute_delta": None})
        for key in sorted(recomputed_keys - baseline_keys):
            differences.append({"metric": f"{path}.{key}".strip("."), "baseline": "<missing>",
                                "recomputed": recomputed[key], "absolute_delta": None})
        for key in sorted(baseline_keys & recomputed_keys):
            differences.extend(compare_metric_values(
                baseline[key], recomputed[key], tolerance, f"{path}.{key}".strip(".")
            ))
        return differences
    if isinstance(baseline, list) and isinstance(recomputed, list):
        if len(baseline) != len(recomputed):
            differences.append({"metric": f"{path}.length", "baseline": len(baseline),
                                "recomputed": len(recomputed), "absolute_delta": None})
        for index, (left, right) in enumerate(zip(baseline, recomputed)):
            differences.extend(compare_metric_values(left, right, tolerance, f"{path}[{index}]"))
        return differences
    if _is_number(baseline) and _is_number(recomputed):
        left, right = float(baseline), float(recomputed)
        if math.isnan(left) and math.isnan(right):
            return differences
        delta = abs(left - right)
        if not math.isfinite(delta) or delta > tolerance:
            differences.append({"metric": path, "baseline": baseline, "recomputed": recomputed,
                                "absolute_delta": delta})
        return differences
    if baseline != recomputed:
        differences.append({"metric": path, "baseline": baseline, "recomputed": recomputed,
                            "absolute_delta": None})
    return differences


def recompute_camera(subject, camera, movement, scratch_root, fit_fraction=0.30, output_root=None):
    """Rebuild one trial entirely from cached landmarks into ``scratch_root``.

    Rebuild derived laboratory artifacts only beneath the supplied scratch root.

    Args:
        subject (str): Laboratory subject identifier.
        camera (str): Camera identifier.
        movement (str): Trial stem, normally squats1.
        scratch_root (str or pathlib.Path): Isolated root for regenerated trial
            artifacts.
        fit_fraction (float): Synchronization fitting fraction; locked default 0.30.
        output_root (str or pathlib.Path or None): Versioned baseline source root; None
            uses v4.

    Returns:
        dict: Recomputed raw schema-v4 metrics payload.

    Raises:
        FileNotFoundError: Required cached landmarks or laboratory sources are absent.
        ValueError: Parsing, geometry, synchronization, or output-root validation fails.
    """
    baseline_paths = build_paths(subject, camera, movement, output_root)
    raw_landmarks = baseline_paths["mp_raw"]
    if not raw_landmarks.exists():
        raise FileNotFoundError(f"Missing cached MediaPipe landmarks: {raw_landmarks}")
    for name in ("trc", "mot"):
        if not baseline_paths[name].exists():
            raise FileNotFoundError(f"Missing laboratory source input: {baseline_paths[name]}")

    root = Path(scratch_root) / movement / subject / camera
    root.mkdir(parents=True, exist_ok=True)
    smoothed = root / "mediapipe_landmarks_smoothed.csv"
    knee = root / "mediapipe_knee_angles.csv"
    biomechanical = root / "mediapipe_biomechanical_angles.csv"
    lab_knee = root / "lab_knee_angles.csv"
    lab_mot = root / "lab_mot_biomechanical.csv"
    synchronized = root / "synchronized_scoring_angles.csv"

    smooth_landmarks(raw_landmarks, smoothed)
    calculate_knee_angles(smoothed, knee)
    calculate_biomechanical_angles(smoothed, biomechanical)
    extract_lab_knee_angles(baseline_paths["trc"], lab_knee)
    extract_lab_biomechanical_data(baseline_paths["mot"], baseline_paths["trc"], lab_mot)
    _, synchronization = synchronize_knee_angles(knee, lab_knee, synchronized, fit_fraction=fit_fraction)
    return compare_validation_metrics(
        synchronized, biomechanical, lab_knee, lab_mot, root, subject, camera, movement, synchronization
    )


def audit_camera_sequence(cameras, baseline_loader, recompute, tolerance):
    """Audit cameras in order and stop immediately after the first mismatch.

    Compare registered fields camera by camera and stop at the first difference.

    Args:
        cameras (Iterable[str]): Ordered cameras to inspect.
        baseline_loader (Callable): Receives a camera and returns stored metrics.
        recompute (Callable): Receives a camera and returns recomputed metrics.
        tolerance (float): Absolute tolerance passed to recursive comparison.

    Returns:
        list[dict]: Audited camera records with per-field discrepancy lists.
    """
    records = []
    for camera in cameras:
        baseline = baseline_loader(camera)
        recomputed = recompute(camera)
        differences = []
        for field in COMPARISON_FIELDS:
            differences.extend(compare_metric_values(baseline.get(field), recomputed.get(field), tolerance, field))
        records.append({"camera": camera, "differences": differences})
        # Fail early so downstream cameras cannot obscure the first
        # reproducibility discrepancy that needs investigation.
        if differences:
            break
    return records


def audit_subject_metrics(
    subject="subject5",
    movement="squats1",
    cameras=DEFAULT_CAMERAS,
    tolerance=1e-6,
    scratch_dir=None,
    output_root=None,
):
    """Return a complete non-destructive reproducibility audit report.

    Build a scratch audit report and verify stored metric files stayed unchanged.

    Args:
        subject (str): Laboratory subject identifier; default subject5.
        movement (str): Trial stem; default squats1.
        cameras (Iterable[str]): Ordered camera subset; default Cam0-Cam4.
        tolerance (float): Allowed absolute metric delta; default 1e-6.
        scratch_dir (str or pathlib.Path or None): Isolated scratch destination; None
            creates a temporary directory.
        output_root (str or pathlib.Path or None): Versioned baseline metrics root; None
            uses v4.

    Returns:
        dict: Status, audited cameras, tolerance, hash-preservation result, scratch
            path, and discrepancies; audit_report.json is written in scratch.

    Raises:
        FileNotFoundError: Baseline metrics or required cached/source inputs are absent.
    """
    cameras = tuple(cameras)
    resolved_output_root = resolve_output_root(output_root)
    baseline_paths = {camera: resolved_output_root / movement / subject / camera / "metrics.json" for camera in cameras}
    missing = [str(path) for path in baseline_paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing baseline metrics file(s): {missing}")
    hashes_before = {camera: sha256_file(path) for camera, path in baseline_paths.items()}
    scratch_root = Path(scratch_dir) if scratch_dir else Path(tempfile.mkdtemp(prefix="metric_reproducibility_"))
    scratch_root.mkdir(parents=True, exist_ok=True)

    def load_baseline(camera):
        """Read one camera report from the enclosing baseline-path mapping.

        Args:
            camera (str): Camera key in the captured baseline_paths dictionary.

        Returns:
            dict: Parsed saved metrics document.
        """
        return json.loads(baseline_paths[camera].read_text(encoding="utf-8"))

    records = audit_camera_sequence(
        cameras,
        load_baseline,
        lambda camera: recompute_camera(subject, camera, movement, scratch_root, output_root=resolved_output_root),
        tolerance,
    )
    # Numerical agreement alone does not prove source preservation; rehash
    # the baseline metric files to detect unintended writes.
    hashes_after = {camera: sha256_file(path) for camera, path in baseline_paths.items()}
    changed_baselines = [camera for camera in cameras if hashes_before[camera] != hashes_after[camera]]
    differences = [
        {"camera": record["camera"], **difference}
        for record in records for difference in record["differences"]
    ]
    if changed_baselines:
        differences.extend({"camera": camera, "metric": "metrics.json.sha256", "baseline": hashes_before[camera],
                            "recomputed": hashes_after[camera], "absolute_delta": None} for camera in changed_baselines)
    passed = not differences and len(records) == len(cameras)
    report = {
        "status": "PASSED (Verified Identical)" if passed else "FAILED (Execution Halted)",
        "subject": subject,
        "movement": movement,
        "audited_cameras": [record["camera"] for record in records],
        "tolerance": tolerance,
        "baseline_hashes_verified": not changed_baselines,
        "scratch_directory": str(scratch_root),
        "differences": differences,
    }
    (scratch_root / "audit_report.json").write_text(json.dumps(report, indent=2, allow_nan=True), encoding="utf-8")
    return report


def _print_report(report):
    """Present existing audit outcomes without changing the report.

    Args:
        report (dict): Result from audit_subject_metrics.

    Returns:
        None. Prints status, differences, and the existing follow-up guidance.
    """
    print(f"Status: {report['status']}")
    print(f"Audit Summary: {report['subject']} {', '.join(report['audited_cameras'])}")
    print(f"Tolerance: {report['tolerance']:.1e}")
    print(f"Baseline hashes unchanged: {report['baseline_hashes_verified']}")
    print(f"Scratch directory: {report['scratch_directory']}")
    if report["differences"]:
        print("\nDiscrepancy Details:")
        print("Camera | Metric | Baseline | Recomputed | Absolute Delta")
        print("--- | --- | --- | --- | ---")
        for difference in report["differences"]:
            print("{camera} | {metric} | {baseline} | {recomputed} | {absolute_delta}".format(**difference))
        print("\nNext Steps: Execution halted. Do not run downstream processing until the discrepancy is resolved.")
    else:
        print("\nNext Steps: subject metrics are 100% reproducible; data integrity is verified.")


def main():
    """Run the separately requested scratch audit and exit with its pass/fail status.

    Returns:
        None. Always exits after printing the completed report.

    Raises:
        SystemExit: Zero on audit pass, one on reported mismatch, or CLI parsing status.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", default="subject5")
    parser.add_argument("--movement", default="squats1")
    parser.add_argument("--cameras", nargs="+", default=DEFAULT_CAMERAS)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--scratch-dir", type=Path)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()
    report = audit_subject_metrics(
        args.subject, args.movement, args.cameras, args.tolerance, args.scratch_dir, args.output_root
    )
    _print_report(report)
    raise SystemExit(0 if report["status"].startswith("PASSED") else 1)


if __name__ == "__main__":
    main()
