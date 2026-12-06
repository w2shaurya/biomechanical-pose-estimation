"""Versioned frozen-cohort coordinate and orthographic trunk sensitivity.

The four exclusive-creation stages prepare, pilot, run and finalize use sealed
Session A windows without refitting offsets. The primary agreement cohort is
42 pairs; all 45 videos receive heavy-model extraction/parity verification.

OpenCap source-defined rotations are cross-checked using raw laboratory and
calibration geometry alone. Their qualified orthographic vector reference is
translation invariant, not position-registered pinhole projection. MediaPipe-
world trunk agreement remains withheld without independent axis registration.
Public numerical replay never requires local diagnostics or acquisition files.
"""
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sys.path.insert(0, str(_PublicPath(__file__).resolve().parents[2]))
from tools.secondary_analysis import assemble_publication_figures as PUBLIC_RELEASE

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import pickle
import re
import statistics
import sys

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "outputs/validation_extensions/coordinates/v2"
DIAGNOSTIC_ROOT = ROOT / "diagnostics/validation_extensions_coordinates"
TIMING_ROOT = ROOT / "outputs/validation_extensions/timing/v3"
QC_ROOT = ROOT / "outputs/secondary_analyses/lab_validation_sync_qc"
SUBJECTS = tuple(f"subject{n}" for n in (2, 3, 4, 5, 7, 8, 9, 10, 11))
CAMERAS = dict(Cam0=-70, Cam1=-45, Cam2=0, Cam3=45, Cam4=70)
REQUIRED = ("LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_HIP", "RIGHT_HIP",
            "LEFT_KNEE", "RIGHT_KNEE", "LEFT_ANKLE", "RIGHT_ANKLE")
MARKERS = ("L_Shoulder", "R_Shoulder", "L_HJC", "R_HJC", "L_knee",
           "r_knee", "L_ankle", "r_ankle")
MEASURES = ("right_knee", "left_knee", "right_hip", "left_hip", "trunk_inclination")
FIELDS = ("MAE", "RMSE", "nRMSE_percent", "correlation", "ICC", "mean_bias",
          "lower_loa_95", "upper_loa_95")
DEGREE_KEYS = {"MAE": "MAE_degrees", "RMSE": "RMSE_degrees",
               "mean_bias": "mean_bias_degrees", "lower_loa_95": "lower_loa_95_degrees",
               "upper_loa_95": "upper_loa_95_degrees"}
# This is the inverse of OpenCap's back-wall Ry(90) then Rz(180) export.
# This qualified source-convention sensitivity does not prove the archive's
# complete historical registration. No unknown origin is used in this analysis.
BACKWALL_TO_OPENSIM = np.array([[0., 0., -1.], [0., -1., 0.], [-1., 0., 0.]])
SOURCE_COMMIT = "e5d29f12e725a2e14e6e4e85617834685f738753"
PELVIS_MARKERS = ("r.ASIS", "L.ASIS", "r.PSIS", "L.PSIS")
PROJECTION_BLOCKERS = (
    "processed_TRC_to_checkerboard_frame_not_authoritatively_established",
    "mocapToVideoTransform_rotation_and_origin_application_to_processed_TRC_unresolved",
    "syncdWithMocap_AVI_distorted_or_rectified_pixel_state_not_documented",
)


def read_json(path):
    """Read strict JSON without creating caches.

    Args:
        path (Path): Existing document.

    Returns:
        object: Decoded strict JSON.
    """
    def reject(value):
        """Reject nonstandard JSON constants."""
        raise ValueError(f"Nonstandard JSON constant: {value}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject)


def clean(value):
    """Convert numerical objects to strict JSON while preserving unavailable data.

    Args:
        value (object): Nested payload.

    Returns:
        object: Serializable copy; non-finite numbers become null.
    """
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    return None if isinstance(value, float) and not math.isfinite(value) else value


def encoded(value):
    """Encode reproducible unrounded JSON bytes.

    Args:
        value (object): Numerical document.

    Returns:
        bytes: UTF-8 JSON and final newline.
    """
    return (json.dumps(clean(value), indent=2, allow_nan=False) + "\n").encode()


def digest(path):
    """Hash a file read-only.

    Args:
        path (Path): Existing file.

    Returns:
        str: SHA-256 hexadecimal digest.
    """
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def relative(path):
    """Resolve a portable path inside the main workspace.

    Args:
        path (Path): Source or destination.

    Returns:
        str: Repository-relative POSIX path.
    """
    return Path(path).resolve().relative_to(ROOT).as_posix()


def resolve_output_dir(value):
    """Reject traversal and symlink escapes from the coordinate output subtree.

    Args:
        value (str or Path): Repository-relative or absolute destination.

    Returns:
        Path: Resolved authorized destination.
    """
    path = Path(value)
    path = (path if path.is_absolute() else ROOT / path).resolve()
    if not path.is_relative_to(OUTPUT_ROOT.resolve()) or not path.is_relative_to(ROOT):
        raise ValueError("Output destination must remain inside outputs/validation_extensions/coordinates")
    return path


def write_new(path, payload):
    """Exclusively create one new coordinate artifact, never replacing bytes.

    Args:
        path (Path): New numerical or coordinate-diagnostic destination.
        payload (bytes): Exact payload.

    Returns:
        None: Creates the file or raises on collision/escape.
    """
    path = Path(path)
    resolved = path.resolve()
    if (not resolved.is_relative_to(ROOT) or not any(
            resolved.is_relative_to(p.resolve()) for p in (OUTPUT_ROOT, DIAGNOSTIC_ROOT))):
        raise ValueError("Unauthorized coordinate write")
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)


def write_json(path, value):
    """Exclusively create a strict JSON artifact.

    Args:
        path (Path): New destination.
        value (object): Numerical payload.

    Returns:
        None: Writes one document.
    """
    write_new(path, encoded(value))


def csv_bytes(rows):
    """Encode scalar or nested records without losing numerical precision.

    Args:
        rows (list[dict]): Nonempty tabular records.

    Returns:
        bytes: CSV with JSON-encoded nested columns.
    """
    stream = io.StringIO(newline="")
    rows = clean(rows)
    writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v, allow_nan=False) if isinstance(v, (dict, list)) else v
                         for k, v in row.items()})
    return stream.getvalue().encode()


def load_numeric(path):
    """Load a new numerical CSV with binary-float round-trip parsing.

    Args:
        path (Path): Coordinate artifact CSV.

    Returns:
        pandas.DataFrame: Same stored floating-point values.
    """
    path = Path(path)
    if not path.exists() and path.is_relative_to(OUTPUT_ROOT):
        relative_name = path.relative_to(OUTPUT_ROOT).as_posix()
        if relative_name.startswith('method1_scoring/'):
            return public_method1()[relative_name].copy()
        if path.name == 'pose_world_landmarks_smoothed.csv':
            return smooth_world(load_numeric(path.with_name('pose_world_landmarks.csv')))
        if relative_name == 'phase_repetition_errors.csv':
            return public_phase_rows().copy()
    return pd.read_csv(path, float_precision="round_trip")


def configure_runtime(directory):
    """Confine temporary/cache writes to a new coordinate diagnostic run.

    Args:
        directory (Path): Owned diagnostic run, including on public clones.

    Returns:
        Path: Resolved runtime directory.
    """
    directory = Path(os.environ.get("COORDINATE_DIAGNOSTIC_DIR", str(directory))).resolve()
    if not directory.is_relative_to(DIAGNOSTIC_ROOT.resolve()) or not directory.is_relative_to(ROOT):
        raise ValueError("Diagnostic runtime escapes coordinate subtree")
    runtime = directory / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg",
                      MPLCONFIGDIR=str(runtime / "matplotlib"), TEMP=str(runtime),
                      TMP=str(runtime), TMPDIR=str(runtime))
    import tempfile
    tempfile.tempdir = str(runtime)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    return runtime


def install_write_guard(output, owner):
    """Reject Python filesystem mutations outside the two new owned destinations.

    Args:
        output (Path): Authorized numerical destination.
        owner (Path): Fresh diagnostic run directory.

    Returns:
        None: Installs a guard only in the short-lived CLI process.
    """
    roots = (Path(output).resolve(), Path(owner).resolve())
    def permitted(value):
        """Validate a filesystem mutation path before the operation executes."""
        if value is None or isinstance(value, int):
            return
        path = Path(os.fsdecode(value)).resolve()
        if not path.is_relative_to(ROOT) or not any(path.is_relative_to(r) for r in roots):
            raise PermissionError(f"Coordinate process attempted an unowned write: {path}")
    def audit(event, args):
        """Inspect filesystem writes while leaving arbitrary read-only inputs usable."""
        if event == "open":
            path, mode, flags = args
            if ((mode and any(c in mode for c in "wax+"))
                    or (flags and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))):
                permitted(path)
        elif event in {"os.mkdir", "os.remove", "os.rmdir", "os.chmod", "os.utime"}:
            permitted(args[0])
        elif event in {"os.rename", "os.link", "os.symlink"}:
            permitted(args[0]); permitted(args[1])
    sys.addaudithook(audit)


def implementation_hashes():
    """Bind receipts to both new Session B modules.

    Returns:
        dict: Relative implementation paths and current hashes.
    """
    return {relative(ROOT / "tools/secondary_analysis" / name):
            digest(ROOT / "tools/secondary_analysis" / name)
            for name in ("analyze_lab_coordinates.py", "test_lab_coordinates.py")}


def seal(output, stage, files):
    """Seal public numerical files, excluding all optional local images.

    Args:
        output (Path): Numerical run destination.
        stage (str): Unique stage name.
        files (list[Path]): Existing numerical artifacts to bind.

    Returns:
        None: Creates a new checkpoint receipt.
    """
    names = [relative(p) for p in files]
    if any(not n.startswith("outputs/") for n in names):
        raise ValueError("Public receipts cannot require diagnostic or raw data files")
    write_json(output / f"{stage}_receipt.json", dict(schema_version=1, stage=stage,
        files={relative(p): digest(p) for p in files}, implementation_sha256=implementation_hashes()))


def verify_receipt(output, stage):
    """Validate numerical bytes and implementation before resuming a stage.

    Args:
        output (Path): Numerical run destination.
        stage (str): Completed checkpoint name.

    Returns:
        None: Raises on altered or missing required files.
    """
    receipt = read_json(output / f"{stage}_receipt.json")
    if any(not name.startswith("outputs/") for name in receipt["files"]):
        raise ValueError("Numerical receipts cannot require optional local files")
    for name, expected in {**receipt["files"], **receipt["implementation_sha256"]}.items():
        path = ROOT / name
        relative(path)
        if PUBLIC_RELEASE.verify_binding(relative(path), expected) != expected:
            raise ValueError(f"Checkpoint changed: {name}")


def verify_public_dependencies(spec):
    """Verify public inputs without statting or opening optional local evidence.

    Args:
        spec (dict): Sealed coordinate protocol.

    Returns:
        None: Raises for corrupted public inputs or invalid dependency classes.
    """
    if spec["provenance_policy"]["diagnostics_required_for_numerical_replay"] is not False:
        raise ValueError("Historical diagnostics cannot be required numerical dependencies")
    for name, expected in spec["public_dependencies"].items():
        if not name.startswith("outputs/") or not (ROOT / name).resolve().is_relative_to(ROOT / "outputs"):
            raise ValueError("Required public numerical inputs must remain under outputs")
        if PUBLIC_RELEASE.verify_binding(name, expected) != expected:
            raise ValueError(f"Public source changed: {name}")
    for name, value in spec["optional_local_provenance"].items():
        if not name.startswith("diagnostics/") or value["required"] or value["scope"] != "local_only":
            raise ValueError("Diagnostic provenance must be optional local-only metadata")


def validated_handoff():
    """Load and verify the sealed timing handoff without importing Session A code.

    Returns:
        tuple[dict, str]: Complete handoff and its verified hash.
    """
    path = TIMING_ROOT / "timing_handoff.json"
    checksum = digest(path)
    if (TIMING_ROOT / "timing_handoff.sha256").read_text().split() != [checksum, path.name]:
        raise ValueError("Session A handoff checksum mismatch")
    document = read_json(path)
    frozen = document["frozen_42_manifest"]
    if len(frozen) != 42 or len({(r["subject"], r["camera"]) for r in frozen}) != 42:
        raise ValueError("Frozen cohort must contain exactly 42 distinct pairs")
    expected = {(s, c) for s in SUBJECTS for c in CAMERAS} - {
        ("subject2", c) for c in ("Cam1", "Cam3", "Cam4")}
    if {(r["subject"], r["camera"]) for r in frozen} != expected:
        raise ValueError("Frozen cohort differs from the approved exclusions")
    return document, checksum


def corrected_eligible(handoff):
    """Keep the corrected cohort conditional on both sealed eligibility fields.

    Args:
        handoff (dict): Verified timing handoff.

    Returns:
        bool: Whether a separate corrected-45 comparison is authorized by data.
    """
    records = handoff.get("corrected_45_manifest")
    return (handoff.get("all_45_pairs_cycle_identity_verified") is True
            and isinstance(records, list) and len(records) == 45
            and {(r.get("subject"), r.get("camera")) for r in records}
            == {(s, c) for s in SUBJECTS for c in CAMERAS})


def parse_numeric_transform(path):
    """Read the dataset's two-key numerical YAML without adding PyYAML.

    Args:
        path (Path): mocapToVideoTransform.yaml with rotation and position lists.

    Returns:
        dict: Exact supplied rotation and origin vector; no frame interpretation.
    """
    sections = {}
    current = None
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        if line.endswith(":") and not line.startswith(" "):
            current = line[:-1]
            sections[current] = []
        else:
            value = line.strip()
            if current is None or not value.startswith("- "):
                raise ValueError("Unexpected numerical transform YAML structure")
            value = value[2:]
            if value.startswith("- "):
                value = value[2:]
            sections[current].append(float(value))
    rotation = np.asarray(sections["R_fromMocap_toVideo"], float).reshape(3, 3)
    position = np.asarray(sections["position_fromMocapOrigin_toVideoOrigin"], float).reshape(3)
    if not np.isfinite(rotation).all() or not np.isfinite(position).all():
        raise ValueError("Non-finite transform metadata")
    return dict(rotation_supplied=rotation.tolist(), origin_position_supplied=position.tolist(),
                origin_position_assumed_units_for_candidates="m; historical processed-TRC application unverified")


class CalibrationReader(pickle.Unpickler):
    """Restrict calibration decoding to numerical NumPy arrays and primitives.

    Args:
        file (binary file): Read-only in-memory calibration bytes.
    """

    def find_class(self, module, name):
        """Allow only the NumPy constructors used by the local calibration files.

        Args:
            module (str): Pickled module name.
            name (str): Pickled global name.

        Returns:
            object: Allowed constructor; other globals raise ValueError.
        """
        if (module, name) not in {("numpy.core.multiarray", "_reconstruct"),
                ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "scalar")}:
            raise ValueError(f"Unexpected calibration pickle global: {module}.{name}")
        return super().find_class(module, name)


def load_calibration(path):
    """Read and validate the local pinhole calibration without changing it.

    Args:
        path (Path): Camera numerical pickle.

    Returns:
        dict: JSON-compatible K, R, t, distortion, size and numerical checks.
    """
    data = CalibrationReader(io.BytesIO(Path(path).read_bytes())).load()
    return validate_calibration(data)


def validate_calibration(data):
    """Validate camera arrays independently of raw-file or pickle access.

    Args:
        data (dict): Decoded calibration or saved numerical JSON arrays.

    Returns:
        dict: Standardized numerical calibration snapshot and geometry checks.
    """
    shapes = {"intrinsicMat": (3, 3), "rotation": (3, 3), "translation": (3, 1),
              "distortion": (1, 5), "imageSize": (2, 1)}
    for key, shape in shapes.items():
        if np.asarray(data[key]).shape != shape or not np.isfinite(data[key]).all():
            raise ValueError(f"Invalid calibration {key}")
    rotation = np.asarray(data["rotation"], float)
    error = float(np.max(np.abs(rotation.T @ rotation - np.eye(3))))
    determinant = float(np.linalg.det(rotation))
    if error > 1e-9 or abs(determinant - 1) > 1e-9:
        raise ValueError("Calibration rotation is not proper orthonormal")
    return {**{k: np.asarray(data[k]).tolist() for k in shapes},
            "rotation_orthogonality_error": error, "rotation_determinant": determinant,
            "translation_units": "mm", "intrinsic_units": "pixels",
            "distortion_order": ["k1", "k2", "p1", "p2", "k3"],
            "image_size_order": ["height", "width"]}


def project_points(points, calibration):
    """Project checkerboard-frame millimetres into distorted camera pixels.

    Args:
        points (array-like): N-by-3 points, including possible NaNs.
        calibration (dict): K, world-to-camera R/t and five distortion values.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: N-by-2 pixels and camera depths.
            Non-finite or nonpositive-depth projections remain NaN.
    """
    points = np.asarray(points, float)
    camera = points @ np.asarray(calibration["rotation"], float).T + np.asarray(calibration["translation"], float).ravel()
    pixels = np.full((len(points), 2), np.nan)
    valid = np.isfinite(camera).all(axis=1) & (camera[:, 2] > 0)
    x, y = (camera[valid, :2] / camera[valid, 2:3]).T
    k1, k2, p1, p2, k3 = np.asarray(calibration["distortion"], float).ravel()
    radius = x*x + y*y
    radial = 1 + k1*radius + k2*radius**2 + k3*radius**3
    xd = x*radial + 2*p1*x*y + p2*(radius + 2*x*x)
    yd = y*radial + p1*(radius + 2*y*y) + 2*p2*x*y
    intrinsic = np.asarray(calibration["intrinsicMat"], float)
    pixels[valid, 0] = intrinsic[0, 0]*xd + intrinsic[0, 2]
    pixels[valid, 1] = intrinsic[1, 1]*yd + intrinsic[1, 2]
    return pixels, camera[:, 2]


def bounded_interpolate(target, times, values):
    """Interpolate only within contiguous finite support, without extrapolation.

    Args:
        target (array-like): Desired timestamps.
        times (array-like): Finite, strictly increasing source times.
        values (array-like): Scalar source channel, including missing rows.

    Returns:
        numpy.ndarray: Same target shape, NaN outside uninterrupted support.
    """
    target, times, values = (np.asarray(x, float) for x in (target, times, values))
    if len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Interpolation needs increasing finite source times")
    result = np.full(target.shape, np.nan)
    ids = np.flatnonzero(np.isfinite(values))
    cuts = np.flatnonzero((np.diff(ids) != 1) | (np.diff(times[ids]) > 1.5*np.median(np.diff(times)))) + 1
    for run in np.split(ids, cuts):
        if len(run) >= 2:
            mask = (target >= times[run[0]]) & (target <= times[run[-1]])
            result[mask] = np.interp(target[mask], times[run], values[run])
    return result


def smooth_world(raw):
    """Apply the locked SG(11,2) rule only within complete world/image runs.

    Args:
        raw (pandas.DataFrame): Full frame timeline and world coordinates.

    Returns:
        pandas.DataFrame: Copy with the eight required XYZ landmarks smoothed.
    """
    columns = [f"{name}_{axis}" for name in REQUIRED for axis in "xyz"]
    valid = raw[columns].notna().all(axis=1).to_numpy()
    valid &= raw.pose_detected.to_numpy(bool) & raw.world_pose_detected.to_numpy(bool)
    ids = np.flatnonzero(valid)
    cuts = np.flatnonzero(np.diff(ids) != 1) + 1
    result = raw.copy()
    for run in np.split(ids, cuts):
        # Short segments stay measured; do not adapt the window or join gaps.
        if len(run) >= 11:
            result.loc[result.index[run], columns] = savgol_filter(
                raw.iloc[run][columns].to_numpy(float), 11, 2, axis=0)
    return result


def maximum_difference(actual, expected):
    """Compare finite scalars and preserve matching undefined statistics.

    Args:
        actual (float or None): Reconstructed statistic.
        expected (float or None): Saved reference.

    Returns:
        float: Absolute difference, zero for matching nulls.
    """
    if actual is None or expected is None:
        if actual is not None or expected is not None:
            raise ValueError("A reconstructed statistic changed definedness")
        return 0.0
    return abs(float(actual) - float(expected))


def describe(values):
    """Summarize finite participant values with the locked quartile convention.

    Args:
        values (list[float]): Participant-level values, possibly null.

    Returns:
        dict: Mean, median, linear quartiles, spread and count.
    """
    x = np.array([v for v in values if v is not None and math.isfinite(v)], float)
    if not len(x):
        return dict(n=0, mean=None, median=None, q25=None, q75=None,
                    min=None, max=None, sd=None, iqr=None)
    q25, q75 = np.percentile(x, [25, 75])
    return dict(n=len(x), mean=statistics.fmean(x), median=float(np.median(x)),
                q25=float(q25), q75=float(q75), min=float(min(x)), max=float(max(x)),
                sd=float(np.std(x, ddof=1)) if len(x) > 1 else None, iqr=float(q75-q25))


def reconstruct_method1(frozen):
    """Rebuild five locked image-space outcomes on the exact frozen scored rows.

    Args:
        frozen (list[dict]): Original offsets, scored frame IDs and source paths.

    Returns:
        tuple[dict, dict]: Baseline parity document and CSV tables keyed by path.
            Every joint reference remains the original saved scored lab value.
    """
    from src.shared.calculate_knee_angle import calculate_angle, _point
    from src.shared.calculate_biomechanical_angles import trunk_inclination_from_points
    from src.lab_validation.compare_validation_metrics import _metrics
    trials, tables = [], {}
    largest_angle_delta = 0.0
    largest_metric_delta = 0.0
    for manifest in frozen:
        subject, camera = manifest["subject"], manifest["camera"]
        source = manifest["sources"]
        # Keep the production CSV parser for original files: changing its float
        # parsing would change the very inputs whose historical parity is tested.
        landmarks = pd.read_csv(ROOT / source["mediapipe_landmarks_smoothed.csv"]).set_index("frame")
        scored = pd.read_csv(ROOT / source["synchronized_biomechanical_scoring.csv"])
        ids = manifest["scored_frame_ids"]
        if scored.frame.astype(int).tolist() != ids:
            raise ValueError(f"Frozen scoring frame mismatch: {subject}/{camera}")
        np.testing.assert_allclose(scored.lab_time, scored.time + manifest["applied_offset_seconds"], atol=1e-12, rtol=0)
        predicted = []
        for _, row in landmarks.loc[ids].iterrows():
            points = {n: _point(row, n) for n in REQUIRED}
            rk = calculate_angle(points["RIGHT_HIP"], points["RIGHT_KNEE"], points["RIGHT_ANKLE"])
            lk = calculate_angle(points["LEFT_HIP"], points["LEFT_KNEE"], points["LEFT_ANKLE"])
            rh = 180.0 - calculate_angle(points["RIGHT_SHOULDER"], points["RIGHT_HIP"], points["RIGHT_KNEE"])
            lh = 180.0 - calculate_angle(points["LEFT_SHOULDER"], points["LEFT_HIP"], points["LEFT_KNEE"])
            trunk = trunk_inclination_from_points((points["LEFT_SHOULDER"] + points["RIGHT_SHOULDER"])/2,
                                                  (points["LEFT_HIP"] + points["RIGHT_HIP"])/2)
            predicted.append([rk, lk, rh, lh, trunk])
        predicted = np.asarray(predicted, float)
        saved = read_json(ROOT / source["metrics.json"])["primary_raw_mediapipe_vs_lab"]
        table = scored[["frame", "time", "lab_time"]].copy()
        for col, measure in enumerate(MEASURES):
            prefix = measure + ("_angle" if measure in MEASURES[:4] else "")
            reference = scored[prefix + "_lab"].to_numpy(float)
            old_prediction = scored[prefix + "_mediapipe"].to_numpy(float)
            np.testing.assert_array_equal(np.isfinite(predicted[:, col]), np.isfinite(old_prediction))
            finite = np.isfinite(old_prediction)
            angle_delta = float(np.max(np.abs(predicted[finite, col]-old_prediction[finite])))
            metrics = _metrics(predicted[:, col], reference)
            differences = {k: maximum_difference(value, saved[measure][k]) for k, value in metrics.items()}
            metric_delta = max(differences.values())
            if metrics["frame_count"] != len(ids) or metric_delta > 1e-12:
                raise ValueError(f"Method 1 baseline metric parity failed: {subject}/{camera}/{measure}: {metric_delta}")
            largest_angle_delta = max(largest_angle_delta, angle_delta)
            largest_metric_delta = max(largest_metric_delta, metric_delta)
            trials.append(dict(subject=subject, camera=camera, view_angle_degrees=CAMERAS[camera],
                measurement=measure, display_name=(measure.replace("_hip", " geometric hip proxy").replace("_", " ")),
                method="image_3d_scaled", **metrics,
                scoring_repetition_count=len(manifest["scoring_event_windows"]),
                maximum_saved_angle_difference=angle_delta, maximum_saved_metric_difference=metric_delta))
            table[measure + "_predicted"] = predicted[:, col]
            table[measure + "_lab"] = reference
        tables[f"method1_scoring/{subject}/{camera}.csv"] = table
    camera_rows, overall_rows, view_max, pooled_max = [], [], 0.0, 0.0
    old_views = read_json(QC_ROOT / "lab_camera_summary_qc.json")["rows"]
    old_overall = read_json(QC_ROOT / "lab_agreement_pooled_qc.json")["rows"]
    for measure in MEASURES:
        for field in FIELDS:
            key = DEGREE_KEYS.get(field, field)
            means = []
            for camera in CAMERAS:
                selected = [r for r in trials if r["measurement"] == measure and r["camera"] == camera]
                stats = describe([r[key] for r in selected])
                means.append(stats["mean"])
                camera_rows.append(dict(camera=camera, measurement=measure, metric=field, **stats))
                if field in FIELDS[:6]:
                    expected = next(r for r in old_views if r["cohort"] == "camera_balanced_42" and
                                    (r["camera"], r["measurement"], r["metric"]) == (camera, measure, field))
                    for name in stats:
                        view_max = max(view_max, maximum_difference(stats[name], expected[name]))
            value = statistics.fmean(means)
            expected = next(r for r in old_overall if r["cohort"] == "camera_balanced_42" and r["measurement"] == measure)[field]
            pooled_max = max(pooled_max, maximum_difference(value, expected))
            overall_rows.append(dict(measurement=measure, metric=field, value=value))
    if view_max > 1e-12 or pooled_max > 1e-12:
        raise ValueError(f"Table 2/S1 source summary parity failed: view={view_max}, overall={pooled_max}")
    counts = [dict(camera=c, view_angle_degrees=CAMERAS[c],
                   pairs=sum(r["camera"] == c for r in frozen),
                   frames=sum(len(r["scored_frame_ids"]) for r in frozen if r["camera"] == c),
                   repetition_view_pairs=sum(len(r["scoring_event_windows"]) for r in frozen if r["camera"] == c)) for c in CAMERAS]
    return dict(schema_version=1, method="image_3d_scaled", passed=True,
        absolute_tolerance=1e-12, relative_tolerance=0,
        maximum_angle_difference=largest_angle_delta,
        maximum_trial_metric_difference=largest_metric_delta,
        maximum_view_summary_difference=view_max, maximum_camera_balanced_difference=pooled_max,
        table_source_mapping="Table 2: camera_balanced_42 rows of lab_agreement_pooled_qc.json; Table S1: camera_balanced_42 rows of lab_camera_summary_qc.json",
        scope="five continuous knee/geometric-hip-proxy/trunk outcomes; no coordinate manipulation of squat depth",
        trials=trials, camera_summaries=camera_rows, camera_balanced=overall_rows,
        frozen_support=counts, total_frames=sum(r["frames"] for r in counts),
        repetition_view_pairs=sum(r["repetition_view_pairs"] for r in counts)), tables


def model_inventory():
    """Verify exact installed dependencies and required models without inference.

    Returns:
        dict: Versions, existing model hashes and local-only SDK provenance.
    """
    versions = {p: importlib.metadata.version(p) for p in
                ("mediapipe", "opencv-python", "numpy", "pandas", "scipy", "matplotlib")}
    if versions["mediapipe"] != "0.10.18":
        raise ValueError("This protocol requires the existing mediapipe==0.10.18")
    site = ROOT / ".venv/Lib/site-packages/mediapipe"
    models = [site / "modules/pose_landmark/pose_landmark_heavy.tflite",
              site / "modules/pose_detection/pose_detection.tflite"]
    if not all(p.is_file() for p in models):
        raise FileNotFoundError("Required packaged models absent; downloading is prohibited")
    return dict(versions=versions, models={relative(p): digest(p) for p in models},
                model_downloads_permitted=False)


def input_inventory(handoff):
    """Inventory all candidate inputs and export only de-identified geometry.

    Args:
        handoff (dict): Sealed Session A handoff.

    Returns:
        tuple[dict, dict, dict]: Inventory, numerical calibration snapshots and
            eight-marker laboratory tables. Raw videos are not decoded here.
    """
    from src.lab_validation.trc_angle_extraction import load_trc
    rows, calibrations, lab_tables = [], {}, {}
    originals = read_json(TIMING_ROOT / "original_45_manifest.json")["records"]
    for subject in SUBJECTS:
        session = ROOT / "LabValidation_withVideos" / subject / "VideoData/Session0"
        transform_path = session / "mocapToVideoTransform.yaml"
        transform = parse_numeric_transform(transform_path)
        metadata_path = ROOT / "LabValidation_withVideos" / subject / "sessionMetadata.yaml"
        metadata = metadata_path.read_text()
        placement = re.search(r"(?m)^\s+placement:\s*(\w+)\s*$", metadata)
        square = re.search(r"(?m)^\s+squareSideLength_mm:\s*([\d.]+)\s*$", metadata)
        if placement is None or square is None:
            raise ValueError("Missing checkerboard metadata")
        trc_path = ROOT / "LabValidation_withVideos" / subject / "MarkerData/Mocap/squats1.trc"
        header = trc_path.read_text().splitlines()
        if header[2].split("\t")[4].strip() != "mm":
            raise ValueError("Unexpected laboratory TRC units")
        trc = load_trc(trc_path)
        lab_tables[subject] = trc[["Time"] + [f"{m}_{a}" for m in MARKERS+PELVIS_MARKERS for a in "XYZ"]].rename(columns={"Time": "time"})
        calibrations[subject] = dict(transform_metadata=transform,
            checkerboard_placement=placement.group(1), checkerboard_square_mm=float(square.group(1)),
            laboratory_units="mm", processed_trc_to_calibration_frame_verified=False,
            avi_pixel_distortion_state="unresolved", views={})
        for camera in CAMERAS:
            camera_path = session / camera
            calibration_path = camera_path / "cameraIntrinsicsExtrinsics.pickle"
            video = camera_path / "squats1/squats1_syncdWithMocap.avi"
            original = next(r for r in originals if (r["subject"], r["camera"]) == (subject, camera))
            if not video.is_file():
                raise FileNotFoundError(video)
            calibration = load_calibration(calibration_path)
            if calibration["imageSize"] != [[1280.0], [720.0]]:
                raise ValueError("Calibration is not the expected portrait image size")
            calibrations[subject]["views"][camera] = calibration
            local = {relative(p): dict(sha256=digest(p), required_for=["prepare", "pilot", "run"],
                     required_for_numerical_replay=False) for p in (calibration_path, transform_path, metadata_path, trc_path)}
            stat = video.stat()
            local[relative(video)] = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                required_for=["pilot", "run"], required_for_numerical_replay=False,
                hash_policy="content hash recorded during pilot for processed videos; otherwise metadata inventory")
            rows.append(dict(subject=subject, camera=camera, view_angle_degrees=CAMERAS[camera],
                video=relative(video), image_landmarks=original["sources"]["mediapipe_landmarks.csv"],
                image_landmarks_smoothed=original["sources"]["mediapipe_landmarks_smoothed.csv"],
                local_extraction_inputs=local, retained_frozen_pair=any((r["subject"], r["camera"]) == (subject, camera)
                      for r in handoff["frozen_42_manifest"])))
    return dict(schema_version=1, candidates=rows, candidate_count=45,
                laboratory_sample_counts={s: len(t) for s, t in lab_tables.items()}), calibrations, lab_tables


def base_protocol(run_id, handoff, handoff_sha, inventory, environment):
    """Freeze extraction, numerical gates and unresolved geometric provenance.

    Args:
        run_id (str): Unique diagnostic identifier.
        handoff (dict): Verified timing handoff.
        handoff_sha (str): Exact sealed handoff hash.
        inventory (dict): Local/public input inventory.
        environment (dict): Existing dependency versions and model hashes.

    Returns:
        dict: Strict protocol separating public dependencies and local inputs.
    """
    dependencies = {TIMING_ROOT / "timing_handoff.json", TIMING_ROOT / "timing_handoff.sha256",
                    TIMING_ROOT / "original_45_manifest.json", QC_ROOT / "lab_agreement_pooled_qc.json",
                    QC_ROOT / "lab_camera_summary_qc.json"}
    for record in handoff["frozen_42_manifest"]:
        dependencies.update(ROOT / p for p in record["sources"].values() if p.startswith("outputs/"))
    dependencies.update(ROOT / r["image_landmarks"] for r in inventory["candidates"] if r["subject"] == "subject2")
    diagnostic = relative(DIAGNOSTIC_ROOT / run_id)
    return dict(schema_version=1, protocol_id="coordinate_representation_v1", run_id=run_id,
        diagnostic_directory=diagnostic,
        public_dependencies={relative(p): digest(p) for p in sorted(dependencies)},
        optional_local_provenance={diagnostic: dict(scope="local_only", required=False,
            kind="directory", purpose="Overlays, extracted-frame evidence, test logs, caches and integrity records")},
        provenance_policy=dict(diagnostics_required_for_numerical_replay=False,
            videos_required_for_numerical_replay=False, raw_trajectories_required_for_numerical_replay=False,
            required_numerical_mapping="public_dependencies", optional_local_mapping="optional_local_provenance",
            local_extraction_inputs="inventory only; required to extract, never required to replay saved numerical checks"),
        timing_handoff_sha256=handoff_sha,
        timing_flags={k: handoff[k] for k in ("all_three_subject2_views_verified", "all_45_pairs_cycle_identity_verified")},
        corrected_45_eligible=corrected_eligible(handoff), primary_cohort="frozen_42_manifest",
        timing_rule="Original saved offsets, scored frames, anchors and repetitions; never v3 refitting",
        extraction=dict(api="mp.solutions.pose.Pose", static_image_mode=False, model_complexity=2,
            smooth_landmarks=True, enable_segmentation=False, min_detection_confidence=0.5,
            min_tracking_confidence=0.5, frame_time="zero-based decoded frame/fps",
            preprocessing="Original OpenCV orientation handling and BGR-to-RGB only; no resizing, mirroring, rectification or enhancement",
            all_landmarks=33, required_landmark_ids=[11, 12, 23, 24, 25, 26, 27, 28]),
        smoothing=dict(window=11, polyorder=2, level="eight required XYZ landmarks only",
            missing_rule="contiguous complete image/world runs; short runs unchanged; no angle/lab smoothing"),
        parity=dict(maximum_absolute_difference=1e-6, relative_tolerance=0,
            exact=["frame_count", "frame_ids", "image_dimensions", "pose_detected", "NaN_masks"],
            timestamp_absolute_roundoff_tolerance=1e-12, fields="all 33 image-landmark XYZ and visibility values"),
        baseline=dict(absolute_tolerance=1e-12, relative_tolerance=0,
            methods=["image_3d_scaled", "image_2d_plane", "world_3d_metric"],
            hip_label="geometric hip proxy", scored_missingness="block; never shrink frozen support"),
        projection=dict(accepted_transform=None, provenance_verified=False, blocking_reasons=list(PROJECTION_BLOCKERS),
            residual_role="diagnostic anatomical landmark discrepancy, not isolated calibration error",
            acceptance="authoritative frame/origin/pixel-state provenance plus five-view review; no empirical transform fitting/selection",
            candidate_variants=["inverse_backwall_only", "origin_adjusted_inverse_backwall"],
            candidate_rotation=BACKWALL_TO_OPENSIM.tolist(),
            candidate_origin_rule="second hypothesis subtracts 1000*supplied origin vector in processed TRC coordinates; rotational applicability unverified",
            source_convention_urls=["https://github.com/opencap-org/opencap-core/blob/main/main.py",
                                    "https://github.com/opencap-org/opencap-core/blob/main/utilsChecker.py"],
            source_limitation="Contemporary source explains back-wall rotation and mm scale, not the historical processed TRC origin or synchronized AVI rectification",
            gravity_rule="quantify calibrated tilt only after frame registration; no standing-angle correction or assumed shared vertical"),
        figure=dict(filename="lab_coordinate_comparison_publication.png", inches=[6.11, 7.60],
            pixels=[1833, 2280], dpi=300, bbox_inches=None, layout=[3, 2], font_family="DejaVu Sans",
            tick_points=9, legend_points=9, axis_points=10, panel_title_points=10,
            maximum_height_inches=7.60, export_during_pilot=False),
        environment=environment, authorized_execution_stages=["prepare", "pilot"],
        subsequent_stages="run/finalize require a separately approved continuation; disabled in this pilot release")


def prepare(output, run_id):
    """Freeze source numerics and verify baseline parity without decoding videos.

    Args:
        output (Path): New numerical output directory.
        run_id (str): Owned coordinate diagnostic run identifier.

    Returns:
        dict: Preparation summary; no video extraction or coordinate sensitivity.
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("Unsafe diagnostic run identifier")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Prepare requires an empty/fresh output directory")
    owner = DIAGNOSTIC_ROOT / run_id
    capture_integrity(owner)
    configure_runtime(owner)
    if not (owner / "integrity_before.json").is_file():
        raise ValueError("Capture the workspace integrity baseline in the fresh diagnostic run before preparation")
    handoff, handoff_sha = validated_handoff()
    environment = model_inventory()
    inventory, calibrations, lab_tables = input_inventory(handoff)
    geometry = rotation_evidence(calibrations, lab_tables)
    if not geometry["passed"]:
        raise ValueError("Source-convention rotation checks failed; inference is prohibited")
    baseline, tables = reconstruct_method1(handoff["frozen_42_manifest"])
    spec = build_protocol(run_id, handoff, handoff_sha, inventory, environment)
    verify_public_dependencies(spec)
    # Compute and validate everything before exclusive writes. The protocol is
    # sealed before inference; later results cannot change any threshold.
    payloads = {"protocol.json": spec, "input_inventory.json": inventory,
                "calibration_inputs.json": calibrations,
                "rotation_verification.json": geometry,
                "frozen_42_manifest.json": dict(records=handoff["frozen_42_manifest"], timing_handoff_sha256=handoff_sha),
                "method1_baseline_parity.json": baseline}
    payloads["data_dictionary.json"] = dict(
        protocol_id=spec["protocol_id"], coordinate_units=dict(image="xW,yH,zW pixels; 2D omits z", world="metres", laboratory="millimetres"),
        angular_units="degrees", knee="same-side HJC/hip-knee-ankle included angle; straight knee 180 degrees",
        geometric_hip_proxy="180 minus shoulder-hip-knee included angle; not anatomical hip joint rotation",
        trunk="unsigned shoulder-minus-hip inclination from camera up; orthographic vector reference is not pinhole projection",
        error_sign="MediaPipe minus laboratory reference", weighting="mean of five camera-specific participant means",
        missingness="NaN rows preserved; missing frozen scoring evidence blocks rather than shrinking windows",
        world_trunk="withheld without independently established axis registration",
        nominal_view_exception="subject8 physical optical order reversed; original nominal labels retained",
        public_replay="required outputs dependencies only; diagnostic provenance and raw extraction inputs optional for numerical replay")
    files = []
    for name, value in payloads.items():
        write_json(output / name, value)
        files.append(output / name)
    for name, table in {**tables, **{f"laboratory_inputs/{s}.csv": t for s, t in lab_tables.items()}}.items():
        write_new(output / name, table.to_csv(index=False).encode())
        files.append(output / name)
    for name, rows in (("method1_baseline_trials.csv", baseline["trials"]),
                       ("method1_baseline_camera_summary.csv", baseline["camera_summaries"]),
                       ("method1_baseline_camera_balanced.csv", baseline["camera_balanced"])):
        write_new(output / name, csv_bytes(rows))
        files.append(output / name)
    seal(output, "prepare", files)
    return dict(stage="prepare", frozen_pairs=42, frames=baseline["total_frames"],
                baseline_parity_passed=baseline["passed"], corrected_45_eligible=spec["corrected_45_eligible"],
                diagnostic_directory=spec["diagnostic_directory"])


def capture_integrity(owner):
    """Create a baseline before numerical artifacts, or validate an owned baseline.

    Args:
        owner (Path): Fresh coordinate diagnostic run directory.

    Returns:
        Path: Exclusive integrity record. Large unrelated acquisition files use
            size/mtime; source/output text, code and all Session A bytes are hashed.
    """
    owner = Path(owner).resolve()
    if not owner.is_relative_to(DIAGNOSTIC_ROOT.resolve()):
        raise ValueError("Invalid integrity destination")
    target = owner / "integrity_before.json"
    if target.exists():
        if read_json(target)["run_id"] != owner.name:
            raise ValueError("Integrity run identifier mismatch")
        return target
    files = {}
    for parent, directories, names in os.walk(ROOT):
        directories[:] = [n for n in directories if n not in
            {".git", ".venv", "original_dataset_videos", "__pycache__"}
            and (Path(parent)/n).resolve() != owner]
        for name in names:
            path = Path(parent)/name
            rel = relative(path)
            stat = path.stat()
            record = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
            if (path.suffix.lower() in {".py", ".json", ".md", ".csv", ".sha256", ".png"}
                    or rel.startswith(("outputs/validation_extensions/timing/", "diagnostics/validation_extensions_timing/"))):
                record["sha256"] = digest(path)
            files[rel] = record
    write_json(target, dict(run_id=owner.name, files=files,
        scope="Main workspace only; excludes environment, encrypted vault, git internals and bytecode caches"))
    return target


def projection_gate(provenance, numerical_checks, review):
    """Require source-established geometry and explicit review, not small errors.

    Args:
        provenance (dict): Explicit frame/origin/pixel-state verification booleans.
        numerical_checks (dict): Depth, portrait and projection-math checks.
        review (dict): Explicit status, reviewer and evidence binding.

    Returns:
        dict: Gate status and exact missing conditions. Pixel discrepancies are
            intentionally absent from the acceptance conditions.
    """
    conditions = {**{k: provenance.get(k) is True for k in
        ("processed_frame_verified", "origin_convention_verified", "pixel_distortion_state_verified")},
        **{k: numerical_checks.get(k) is True for k in
        ("positive_depth", "portrait_orientation", "projection_math_verified")},
        "explicit_visual_review": review.get("status") == "pass" and bool(review.get("reviewer"))
            and bool(review.get("evidence_sha256"))}
    return dict(passed=all(conditions.values()), reasons=[k for k, v in conditions.items() if not v])


def extract_video(video, selected_frames):
    """Extract image/world landmarks in one original-settings video pass.

    Args:
        video (Path): One synchronized acquisition AVI.
        selected_frames (dict): Evidence labels and zero-based frame IDs to retain.

    Returns:
        tuple[pandas.DataFrame, pandas.DataFrame, dict, dict]: Image landmarks,
            world landmarks, selected decoded images, and decoder provenance.
            Arrays are uncalibrated Pose outputs; world XYZ is already metric.
    """
    import cv2
    import mediapipe as mp
    model_inventory()  # Refuse missing models before Pose can try a download.
    names = [landmark.name for landmark in mp.solutions.pose.PoseLandmark]
    columns = [f"{n}_{field}" for n in names for field in ("x", "y", "z", "visibility")]
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open acquisition video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError("Invalid video FPS")
    reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orientation_key = getattr(cv2, "CAP_PROP_ORIENTATION_META", None)
    auto_key = getattr(cv2, "CAP_PROP_ORIENTATION_AUTO", None)
    value = cap.get(orientation_key) if orientation_key is not None else 0
    orientation = int(value) if np.isfinite(value) else 0
    manual_rotation = orientation in (90, 180, 270)
    if manual_rotation and auto_key is not None:
        manual_rotation = cap.get(auto_key) < 0.5 and not cap.set(auto_key, 1)
    codes = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
             270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    images, worlds, evidence = [], [], {}
    start_stat = Path(video).stat()
    try:
        with mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2,
                smooth_landmarks=True, enable_segmentation=False,
                min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
            frame_id = 0
            while True:
                success, frame = cap.read()
                if not success:
                    break
                if manual_rotation:
                    frame = cv2.rotate(frame, codes[orientation])
                height, width = frame.shape[:2]
                if width <= 0 or height <= 0:
                    raise ValueError("Invalid decoded dimensions")
                common = dict(frame=frame_id, time=frame_id/fps,
                              image_width=width, image_height=height, pose_detected=False)
                image_row = {**common, **dict.fromkeys(columns, np.nan)}
                world_row = {**common, "world_pose_detected": False, **dict.fromkeys(columns, np.nan)}
                result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if result.pose_landmarks:
                    image_row["pose_detected"] = world_row["pose_detected"] = True
                    for landmark, name in zip(result.pose_landmarks.landmark, names):
                        for field in ("x", "y", "z", "visibility"):
                            image_row[f"{name}_{field}"] = getattr(landmark, field)
                if result.pose_world_landmarks:
                    world_row["world_pose_detected"] = True
                    for landmark, name in zip(result.pose_world_landmarks.landmark, names):
                        for field in ("x", "y", "z", "visibility"):
                            world_row[f"{name}_{field}"] = getattr(landmark, field)
                for label, wanted in selected_frames.items():
                    if frame_id == wanted:
                        evidence[label] = frame.copy()
                images.append(image_row)
                worlds.append(world_row)
                frame_id += 1
    finally:
        cap.release()
    final_stat = Path(video).stat()
    if (start_stat.st_size, start_stat.st_mtime_ns) != (final_stat.st_size, final_stat.st_mtime_ns):
        raise ValueError("Video changed during extraction")
    if not images or set(evidence) != set(selected_frames):
        raise ValueError("Video empty or selected evidence frames unavailable")
    return pd.DataFrame(images), pd.DataFrame(worlds), evidence, dict(
        decoded_frame_count=len(images), reported_frame_count=reported_frames, fps=fps,
        orientation_metadata_degrees=orientation, manual_rotation=manual_rotation,
        decoded_dimensions=sorted({(r["image_width"], r["image_height"]) for r in images}),
        video_sha256=digest(video), one_uninterrupted_pass=True,
        selected_frame_ids=selected_frames)


def extraction_parity(fresh, saved, tolerance=1e-6):
    """Compare all 33 image landmarks and missingness against saved extraction.

    Args:
        fresh (pandas.DataFrame): Newly extracted image coordinates.
        saved (pandas.DataFrame): Original image-landmark CSV.
        tolerance (float): Prespecified maximum absolute coordinate difference.

    Returns:
        dict: Complete numerical gate evidence, including failed criteria.
    """
    same_count = len(fresh) == len(saved)
    result = dict(saved_frames=len(saved), fresh_frames=len(fresh), frame_count_agreement=same_count)
    if not same_count:
        return dict(result, passed=False, reasons=["decoded_frame_count_differs"],
                    NaN_mask_agreement=False, coordinates_xyz=None, visibility=None)
    coordinate_columns = [c for c in saved if c.endswith(("_x", "_y", "_z"))]
    visibility_columns = [c for c in saved if c.endswith("_visibility")]
    result.update(frame_ids_equal=np.array_equal(fresh.frame, saved.frame),
        timestamp_maximum_difference=float(np.max(np.abs(fresh.time-saved.time))),
        dimensions_equal=np.array_equal(fresh[["image_width", "image_height"]], saved[["image_width", "image_height"]]),
        pose_detected_equal=np.array_equal(fresh.pose_detected, saved.pose_detected))
    all_fields = coordinate_columns + visibility_columns
    fresh_values, saved_values = fresh[all_fields].to_numpy(float), saved[all_fields].to_numpy(float)
    nan_equal = np.isnan(fresh_values) == np.isnan(saved_values)
    result.update(NaN_mask_agreement=bool(nan_equal.all()),
                  NaN_mask_agreement_fraction=float(nan_equal.mean()), compared_NaN_mask_cells=int(nan_equal.size))
    for key, columns in (("coordinates_xyz", coordinate_columns), ("visibility", visibility_columns)):
        x, y = fresh[columns].to_numpy(float), saved[columns].to_numpy(float)
        finite = np.isfinite(x) & np.isfinite(y)
        errors = np.abs(x[finite]-y[finite])
        result[key] = dict(count=int(finite.sum()), maximum_absolute_difference=float(max(errors)) if len(errors) else None,
                           median_absolute_difference=float(np.median(errors)) if len(errors) else None)
    checks = dict(frame_ids_equal=result["frame_ids_equal"], dimensions_equal=result["dimensions_equal"],
                  pose_detected_equal=result["pose_detected_equal"], NaN_masks_equal=result["NaN_mask_agreement"],
                  time_roundoff_within_1e_12=result["timestamp_maximum_difference"] <= 1e-12)
    for key in ("coordinates_xyz", "visibility"):
        value = result[key]["maximum_absolute_difference"]
        checks[key + "_within_tolerance"] = value is not None and value <= tolerance
    result.update(passed=all(checks.values()), reasons=[k for k, v in checks.items() if not v],
                  absolute_tolerance=tolerance, compared_landmarks=len(coordinate_columns)//3)
    return clean(result)


def evidence_frame_ids(audit_row, fps=60.0):
    """Choose four prespecified Cycle 3 phases without looking at image errors.

    Args:
        audit_row (dict): Existing sealed Subject 2 video event catalogue.
        fps (float): Saved video rate, checked against actual decode.

    Returns:
        dict: Standing/descent/bottom/recovery frame IDs inside observed video.
    """
    event = next(e for e in audit_row["video_events"] if e["cycle_id"] == 3)
    before, after = event["upright_interval"], event["following_upright_interval"]
    if before is None or after is None:
        raise ValueError("Pilot Cycle 3 evidence is incomplete")
    times = dict(standing=statistics.fmean(before), descent=(before[1]+event["bottom_time"])/2,
                 bottom=event["bottom_time"], recovery=statistics.fmean(after))
    return {k: int(round(v*fps)) for k, v in times.items()}


def build_protocol(run_id, handoff, handoff_sha, inventory, environment):
    """Seal the approved orthographic sensitivity before new inference.

    Args:
        run_id (str): Fresh diagnostic owner identifier.
        handoff (dict): Verified Session A handoff.
        handoff_sha (str): Handoff SHA-256.
        inventory (dict): All 45 original extraction sources.
        environment (dict): Unmodified installed versions/model hashes.

    Returns:
        dict: Public protocol with optional local evidence explicitly separated.
    """
    spec = base_protocol(run_id,handoff,handoff_sha,inventory,environment)
    spec.update(schema_version=2,protocol_id="coordinate_representation_v2",
        authorized_execution_stages=["prepare","pilot","run","finalize"],
        subsequent_stages="All four stages approved; run requires extraction and qualified rotation gates")
    for row in inventory["candidates"]:
        for key in ("image_landmarks","image_landmarks_smoothed"):
            spec["public_dependencies"][row[key]]=digest(ROOT/row[key])
    previous = ROOT/"outputs/validation_extensions/coordinates"
    for name in ("protocol.json","pilot_report.json","pilot_pause_verification_receipt.json",
                 "verification_amendment.json","verification_amendment.sha256"):
        spec["public_dependencies"][relative(previous/name)] = digest(previous/name)
    owner = DIAGNOSTIC_ROOT/run_id
    spec["optional_local_provenance"][relative(owner/"provenance")] = dict(
        scope="local_only",required=False,kind="directory",
        purpose="Archived v1 source bytes verified against immutable pilot-pause receipt")
    spec["projection"] = dict(
        reference_name="Orthographic camera-plane trunk inclination",
        type="translation_invariant_vector_rotation",rotation_lab_to_checker=BACKWALL_TO_OPENSIM,
        source_commit=SOURCE_COMMIT,
        composition="inverse(Rz(180 degrees) @ Ry(90 degrees)); source applies y then z",
        branch="backWall, non-upside-down; all stored camera rotation[1,1] values positive",
        source_files={
            "main.py":"ab6ae442ea656f9f51c0e9b52ee54678a15496e444de32e5e9cc15d58cad02f7",
            "utilsChecker.py":"8a38b380d2f46f55707ad14cc4666cc75176da3f5796ebaa964dac4b5fc5118d",
            "utilsDataman.py":"a01b6039610c10f0f00540d281c8868a7d29f63d8f25d4de8888e16aff6b521c"},
        equation="v_cam = R_c @ R_lab_to_checker @ (shoulder_mid - HJC_mid); degrees(atan2(abs(v_cam_x), -v_cam_y))",
        units="raw TRC millimetres; camera-plane inclination is unit invariant",
        interpolation="bounded finite endpoints at exact frozen lab_time; no smoothing/extrapolation",
        verification="source-convention plus raw-TRC gravity/chirality and calibration optical-axis order; ZERO MediaPipe involvement",
        historical_registration_proved=False,
        limitation="Qualified sensitivity: archive omits origin and full historical processing chain. Orthographic vector reference is not pinhole endpoint projection; perspective and lens distortion differences remain.",
        nominal_label_exception="subject8: optical order reversed; retain original camera labels/contrasts and use each camera's calibration",
        optical_axis_yaw="atan2(-h_z,h_x), h=-Q.T @ R_c.T @ optical_z; not participant-centred camera bearing",
        gravity_components="g=R_c@Q@[0,1,0]; pitch=atan2(g_z,-g_y); roll=atan2(g_x,-g_y); tilt=acos(-g_y)",
        world_trunk_agreement="withheld: no independent MediaPipe-world-to-laboratory gravity registration",
        no_fitted_corrections=True, origin_used=False)
    spec["phase"] = dict(points=101,method="uniform time within unchanged frozen repetition windows",
        aggregation="mean repetitions within participant, then participant median/quartiles by nominal camera",
        missingness="bounded contiguous interpolation only; never bridge gaps",
        standing="saved frozen upright anchor",bottom="frozen laboratory-derived trough_index",
        figure_side="right knee and right geometric hip proxy",
        bilateral_view_results=True)
    spec["figure"]["style_mapping"] = dict(
        method_colors=["#0072B2","#D55E00","#009E73"],
        side_styles=dict(left="-",right="--"),
        phase_view_styles=dict(Cam2="-",Cam0="--"))
    return clean(spec)


def marker_matrix(laboratory, name):
    """Read a marker in its saved laboratory millimetre coordinates.

    Args:
        laboratory (pandas.DataFrame): Public raw-marker replay table.
        name (str): Exact TRC marker name.

    Returns:
        numpy.ndarray: N by 3 raw XYZ coordinates, retaining missing rows.
    """
    return laboratory[[f"{name}_{a}" for a in "XYZ"]].to_numpy(float)


def camera_plane_reference(laboratory, calibration, target):
    """Rotate a raw laboratory trunk vector into the orthographic image plane.

    Translation cancels in a vector. This is not pinhole endpoint projection:
    perspective and lens distortion remain differences from the video reference.
    Each raw endpoint is interpolated before vector formation, without smoothing.

    Args:
        laboratory (pandas.DataFrame): Raw millimetre marker replay inputs.
        calibration (dict): Public camera rotation and other calibration arrays.
        target (array-like): Exact frozen laboratory timestamps.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: Unsigned 0--180 degree inclination
            and N by 3 camera-frame shoulder-minus-HJC vectors.
    """
    endpoints = {}
    for name in ("R_Shoulder", "L_Shoulder", "R_HJC", "L_HJC"):
        endpoints[name] = np.column_stack([
            bounded_interpolate(target, laboratory.time, marker_matrix(laboratory, name)[:, a])
            for a in range(3)])
    lab = (endpoints["R_Shoulder"] + endpoints["L_Shoulder"]
           - endpoints["R_HJC"] - endpoints["L_HJC"]) / 2
    camera = lab @ (np.asarray(calibration["rotation"]) @ BACKWALL_TO_OPENSIM).T
    return unsigned_inclination(camera), camera


def unsigned_inclination(vectors):
    """Measure camera-up inclination without assuming a shared world vertical.

    Args:
        vectors (array-like): N by 2 or 3 upward trunk vectors.

    Returns:
        numpy.ndarray: atan2(abs(x), -y) in degrees; invalid/zero XY stays NaN.
    """
    values = np.asarray(vectors, float)
    angle = np.degrees(np.arctan2(np.abs(values[:, 0]), -values[:, 1]))
    valid = np.isfinite(values[:, :2]).all(axis=1) & (np.linalg.norm(values[:, :2], axis=1) > 0)
    return np.where(valid, angle, np.nan)


def rotation_evidence(calibrations, laboratory_tables):
    """Verify the source-convention rotation using calibration and TRC alone.

    The standing mask is defined by raw HJC height, never MediaPipe. Optical-axis
    yaw is distinct from camera location around the participant: the latter
    requires the unavailable checkerboard-to-mocap origin.

    Args:
        calibrations (dict): Nine public camera-array snapshots.
        laboratory_tables (dict): Raw-marker numerical replay tables by subject.

    Returns:
        dict: All 45 gravity/azimuth checks, nine chirality checks, and limitations.
    """
    q = BACKWALL_TO_OPENSIM
    rows, subjects = [], []
    for subject in SUBJECTS:
        lab = laboratory_tables[subject]
        shoulder = (marker_matrix(lab, "R_Shoulder") + marker_matrix(lab, "L_Shoulder"))/2
        hip = (marker_matrix(lab, "R_HJC") + marker_matrix(lab, "L_HJC"))/2
        low, high = np.nanpercentile(hip[:, 1], [5, 95])
        standing = hip[:, 1] >= high - .05*(high-low)
        right_left = np.nanmedian((marker_matrix(lab, "R_Shoulder")
                                  - marker_matrix(lab, "L_Shoulder"))[standing], axis=0)
        right_left /= np.linalg.norm(right_left)
        trunk = np.nanmedian((shoulder-hip)[standing], axis=0)
        trunk /= np.linalg.norm(trunk)
        anterior = np.nanmedian(((marker_matrix(lab, "r.ASIS")+marker_matrix(lab, "L.ASIS")
                                  - marker_matrix(lab, "r.PSIS")-marker_matrix(lab, "L.PSIS"))/2)[standing], axis=0)
        anterior[1] = 0
        anterior /= np.linalg.norm(anterior)
        yaws = []
        for camera in CAMERAS:
            cal = calibrations[subject]["views"][camera]
            r = np.asarray(cal["rotation"])
            g = r @ q @ [0., 1., 0.]
            optical = -q.T @ r.T @ [0., 0., 1.]
            yaw = float(np.degrees(np.arctan2(-optical[2], optical[0])))
            chirality = r @ q @ right_left
            transformed_trunk = r @ q @ trunk
            rows.append(dict(subject=subject, camera=camera, nominal_view_degrees=CAMERAS[camera],
                gravity_vector_camera=g, upward_cosine=-g[1],
                pitch_component_degrees=np.degrees(np.arctan2(g[2], -g[1])),
                roll_component_degrees=np.degrees(np.arctan2(g[0], -g[1])),
                total_gravity_tilt_degrees=np.degrees(np.arccos(np.clip(-g[1], -1, 1))),
                optical_axis_yaw_degrees=yaw, right_minus_left_shoulder_camera_x=chirality[0],
                standing_trunk_upward_cosine=-transformed_trunk[1],
                checkerboard_rotation_yy=r[1, 1], exact_gravity_passed=bool(-g[1] > .98),
                chirality_applicable=camera=="Cam2", chirality_passed=bool(chirality[0] < 0) if camera=="Cam2" else None))
            yaws.append(yaw)
        reversed_order = bool(np.all(np.diff(yaws) < 0))
        subjects.append(dict(subject=subject, optical_yaws_degrees=yaws,
            monotonically_increasing=bool(np.all(np.diff(yaws)>0)),
            approved_reversed_nominal_order=reversed_order and subject=="subject8",
            standing_lab_anterior_unit_vector=anterior, standing_right_minus_left_unit_vector=right_left,
            standing_trunk_unit_vector=trunk, standing_sample_count=int(standing.sum())))
    passed = (all(r["exact_gravity_passed"] and r["checkerboard_rotation_yy"]>0 for r in rows)
              and all(r["chirality_passed"] for r in rows if r["chirality_applicable"])
              and all(r["monotonically_increasing"] or r["approved_reversed_nominal_order"] for r in subjects)
              and np.isclose(np.linalg.det(q), 1, atol=1e-12))
    return clean(dict(protocol_id="coordinate_representation_v2", passed=passed,
        rotation_lab_to_checker=q, determinant=np.linalg.det(q),
        source_commit=SOURCE_COMMIT, rows=rows, subjects=subjects,
        verified_scope="Documented source convention with independent exact-gravity, chirality and optical-order cross-checks",
        historical_registration_proved=False,
        origin_required=False, mediapipe_used=False,
        subject8_policy="Preserve nominal camera groups; physical optical-axis order is reversed",
        world_trunk_agreement=dict(status="withheld",
            reason="MediaPipe-world axes are not independently registered to laboratory gravity"),
        optical_yaw_limitation="Not a participant-centred camera-location bearing; missing origin prevents that claim"))


def coordinate_angles(landmarks, method):
    """Compute included knees and shoulder--hip--knee geometric hip proxies.

    Args:
        landmarks (pandas.DataFrame): Full once-smoothed image or world landmarks.
        method (str): image_3d_scaled, image_2d_plane, or world_3d_metric.

    Returns:
        dict: Four frame-aligned angular arrays, without angle-level smoothing.
    """
    from src.shared.calculate_knee_angle import calculate_angle
    if method not in ("image_3d_scaled", "image_2d_plane", "world_3d_metric"):
        raise ValueError("Unknown coordinate representation")
    dimensions = "xy" if method=="image_2d_plane" else "xyz"
    points = {}
    for name in REQUIRED:
        p = landmarks[[name+"_"+a for a in dimensions]].to_numpy(float)
        if method != "world_3d_metric":
            scales = np.column_stack([landmarks.image_width if a in "xz" else landmarks.image_height
                                      for a in dimensions])
            p = p*scales
        points[name] = p
    result = {}
    for side in ("RIGHT", "LEFT"):
        hip, knee, ankle, shoulder = (points[side+"_"+name] for name in ("HIP","KNEE","ANKLE","SHOULDER"))
        result[side.lower()+"_knee"] = np.array([calculate_angle(a,b,c) for a,b,c in zip(hip,knee,ankle)])
        result[side.lower()+"_hip"] = np.array([180-calculate_angle(a,b,c) for a,b,c in zip(shoulder,hip,knee)])
    return result


def agreement(predicted, reference):
    """Summarize raw paired agreement without calibration or support reduction.

    Args:
        predicted (array-like): MediaPipe angles on every frozen scored frame.
        reference (array-like): Matching laboratory angles.

    Returns:
        dict: MAE, RMSE, signed bias and Pearson r, or explicit blocked evidence.
    """
    p, r = np.asarray(predicted, float), np.asarray(reference, float)
    if p.shape != r.shape:
        raise ValueError("Scoring arrays must share the exact frame support")
    valid = np.isfinite(p) & np.isfinite(r)
    if not valid.all():
        return dict(status="blocked", frame_count=len(p), finite_pair_count=int(valid.sum()),
                    reason="nonfinite_on_frozen_scoring_support", MAE=None, RMSE=None, signed_bias=None, r=None)
    error = p-r
    correlation = (float(np.corrcoef(p,r)[0,1]) if len(p)>=3
                   and not np.isclose(np.std(p,ddof=1),0) and not np.isclose(np.std(r,ddof=1),0) else None)
    return dict(status="complete", frame_count=len(p), finite_pair_count=len(p),
        MAE=float(np.mean(np.abs(error))), RMSE=float(np.sqrt(np.mean(error**2))),
        signed_bias=float(np.mean(error)), r=correlation)


def summarize_trials(trials):
    """Preserve equal-camera weighting and subject-paired camera contrasts.

    Args:
        trials (list[dict]): One raw-metric record per pair and outcome definition.

    Returns:
        tuple[list, list, list, list]: View statistics, camera-balanced statistics,
            paired contrast summaries and individual paired differences.
    """
    views, overall, contrasts, pairs = [], [], [], []
    definitions = sorted({(r["measurement"],r["method"]) for r in trials})
    for measure, method in definitions:
        selected = [r for r in trials if (r["measurement"],r["method"])==(measure,method)]
        for metric in ("MAE","RMSE","signed_bias","r"):
            means = []
            for camera in CAMERAS:
                group = [r for r in selected if r["camera"]==camera]
                values = [r[metric] for r in group]
                stats = describe(values)
                complete = all(r["status"]=="complete" for r in group)
                means.append(stats["mean"] if complete else None)
                views.append(dict(measurement=measure,method=method,camera=camera,
                    view_angle_degrees=CAMERAS[camera],metric=metric,status="complete" if complete else "blocked",
                    frame_count=sum(r["frame_count"] for r in group),
                    repetition_view_windows=sum(r["repetitions"] for r in group),**stats))
            value = statistics.fmean(means) if all(v is not None for v in means) else None
            overall.append(dict(measurement=measure,method=method,metric=metric,value=value,
                weighting="equal mean of five camera-specific participant means",
                frame_count=sum(r["frame_count"] for r in selected),
                repetition_view_windows=sum(r["repetitions"] for r in selected),pairs=len(selected)))
        for camera in ("Cam0","Cam1","Cam3","Cam4"):
            front = {r["subject"]:r for r in selected if r["camera"]=="Cam2"}
            comparison = {r["subject"]:r for r in selected if r["camera"]==camera}
            differences = []
            for subject in SUBJECTS:
                if subject in front and subject in comparison:
                    a,b=front[subject],comparison[subject]
                    if a["MAE"] is None or b["MAE"] is None:
                        continue
                    delta = a["MAE"]-b["MAE"]
                    differences.append(delta)
                    pairs.append(dict(subject=subject,measurement=measure,method=method,
                        contrast=f"0 minus {CAMERAS[camera]:+d}",comparison_camera=camera,
                        front_MAE=a["MAE"],comparison_MAE=b["MAE"],difference=delta))
            contrasts.append(dict(measurement=measure,method=method,comparison_camera=camera,
                comparison_view_degrees=CAMERAS[camera],contrast="0 degrees minus comparison",
                positive_count=sum(v>0 for v in differences),**describe(differences)))
    return views,overall,contrasts,pairs


def phase_table(scoring, manifest):
    """Normalize unchanged laboratory-selected repetition windows to 101 points.

    Args:
        scoring (pandas.DataFrame): Long numerical pair table with definitions.
        manifest (dict): Frozen event indices and raw scoring frame identities.

    Returns:
        tuple[list, list]: Individual full-cycle signed errors and anchor/bottom
            biases. Missing intervals remain NaN and are never bridged.
    """
    waves, biases = [], []
    ids = manifest["scored_frame_ids"]
    for rep, window in enumerate(manifest["scoring_event_windows"],1):
        first,last,bottom = (int(window[k]) for k in ("baseline_index","end_index","trough_index"))
        start_frame,end_frame,bottom_frame = ids[first],ids[last],ids[bottom]
        for (measure,method),group in scoring.groupby(["measurement","method"],sort=False):
            group = group.sort_values("frame")
            sample = group[(group.frame>=start_frame)&(group.frame<=end_frame)]
            target = np.linspace(float(sample.time.iloc[0]),float(sample.time.iloc[-1]),101)
            error = sample.predicted.to_numpy(float)-sample.reference.to_numpy(float)
            curve = bounded_interpolate(target,sample.time,error)
            common = dict(subject=manifest["subject"],camera=manifest["camera"],
                view_angle_degrees=CAMERAS[manifest["camera"]],rep=rep,measurement=measure,method=method)
            waves.extend(dict(common,phase=int(i),time=float(t),signed_error=float(v))
                         for i,(t,v) in enumerate(zip(target,curve)))
            by_frame = group.set_index("frame")
            biases.append(dict(common,standing_frame=start_frame,bottom_frame=bottom_frame,
                standing_bias=float(by_frame.loc[start_frame,"predicted"]-by_frame.loc[start_frame,"reference"]),
                bottom_bias=float(by_frame.loc[bottom_frame,"predicted"]-by_frame.loc[bottom_frame,"reference"]),
                bottom_provenance="frozen laboratory-derived trough_index; no MediaPipe event selection"))
    return waves,biases


def phase_summary(waves):
    """Balance repetitions within participant before participant phase quantiles.

    Args:
        waves (pandas.DataFrame): Individual repetition signed-error samples.

    Returns:
        list[dict]: View-specific participant median and IQR at each phase.
    """
    participant = waves.groupby(["subject","camera","measurement","method","phase"]).signed_error.mean().reset_index()
    rows = []
    for keys,group in participant.groupby(["camera","measurement","method","phase"],sort=False):
        camera,measure,method,phase=keys
        rows.append(dict(camera=camera,view_angle_degrees=CAMERAS[camera],measurement=measure,
                         method=method,phase=int(phase),**describe(group.signed_error.tolist())))
    return rows


def pair_paths(output, subject, camera):
    """Define exclusive numerical bundle destinations for one extracted video.

    Args:
        output (Path): Prepared v2 destination.
        subject (str): De-identified participant identifier.
        camera (str): Frozen camera identifier.

    Returns:
        list[Path]: Fresh image, raw world, smoothed world and completion record.
    """
    return [output/f"fresh_image_landmarks/{subject}/{camera}.csv",
        output/f"world_landmarks/{subject}/{camera}/pose_world_landmarks.csv",
        output/f"world_landmarks/{subject}/{camera}/pose_world_landmarks_smoothed.csv",
        output/f"extraction_pairs/{subject}_{camera}.json"]


def render_angular_diagnostic(path, frames, ids, angular, gravity):
    """Show decoded phases and separate laboratory-vector orientation glyphs.

    No laboratory point is drawn on the person: the unknown origin precludes
    position-registered overlays. The angle discrepancy is descriptive only.

    Args:
        path (Path): New diagnostic PNG, never a public output.
        frames (dict): Selected decoded BGR images.
        ids (dict): Phase labels to original frame IDs.
        angular (pandas.DataFrame): Numerical angles at those original frames.
        gravity (dict): Calibration/TRC-only tilt evidence.

    Returns:
        dict: Optional local evidence binding with exact frame IDs and hash.
    """
    from PIL import Image,ImageDraw,ImageFont
    from matplotlib.font_manager import findfont
    if not path.resolve().is_relative_to(DIAGNOSTIC_ROOT):
        raise ValueError("Raw video pixels cannot be exported in outputs")
    fontpath=findfont("DejaVu Sans")
    font,small=ImageFont.truetype(fontpath,17),ImageFont.truetype(fontpath,13)
    canvas=Image.new("RGB",(720,1540),"white");draw=ImageDraw.Draw(canvas)
    draw.text((10,8),"ORTHOGRAPHIC ANGULAR DIAGNOSTIC",font=font,fill="black")
    draw.text((10,34),"Glyphs show direction only; no position-registered laboratory points.",font=small,fill="black")
    for pos,(label,frame_id) in enumerate(ids.items()):
        x0,y0=(pos%2)*360,62+(pos//2)*718
        draw.text((x0+6,y0),f"{label} | frame {frame_id}",font=font,fill="black")
        canvas.paste(Image.fromarray(frames[label][:,:,::-1]).resize((360,640)),(x0,y0+25))
        row=angular.loc[angular.frame==frame_id].iloc[0]
        draw.text((x0+5,y0+668),f"MP {row.image_trunk_degrees:.1f}° | lab vector {row.orthographic_trunk_degrees:.1f}°",font=small,fill="black")
        draw.text((x0+5,y0+690),f"Signed angular difference {row.signed_difference_degrees:+.1f}°",font=small,fill="black")
    draw.text((10,1505),f"Gravity tilt {gravity['total_gravity_tilt_degrees']:.3f}°; no origin, fitted offset or pixel registration.",font=small,fill="black")
    stream=io.BytesIO();canvas.save(stream,format="PNG",dpi=(150,150));write_new(path,stream.getvalue())
    return dict(path=relative(path),sha256=digest(path),required=False,scope="local_only",
        frame_ids=ids,lab_cycle_id=3,role="angular_sanity_only_not_pixel_registration")


def extract_pair(output, source, spec, handoff):
    """Extract or resume one checksum-valid uninterrupted heavy-model bundle.

    Args:
        output (Path): Prepared numerical destination.
        source (dict): One inventoried acquisition and original image CSV.
        spec (dict): Immutable coordinate protocol.
        handoff (dict): Sealed timing evidence.

    Returns:
        dict: Exact extraction parity, decoder metadata and optional pilot evidence.
    """
    subject,camera=source["subject"],source["camera"]
    stage=f"{subject}_{camera}"
    paths=pair_paths(output,subject,camera)
    receipt=output/f"{stage}_receipt.json"
    if receipt.exists():
        verify_receipt(output,stage)
        return read_json(paths[3])
    if any(p.exists() for p in paths):
        raise FileExistsError("Unsealed partial extraction bundle; use a fresh reproduction destination")
    owner=ROOT/spec["diagnostic_directory"]
    is_pilot=subject=="subject2"
    audit=next(r for r in handoff["audit_45"] if (r["subject"],r["camera"])==(subject,camera))
    ids=evidence_frame_ids(audit) if is_pilot else {}
    print(f"START {subject}/{camera}: uninterrupted heavy-model extraction",flush=True)
    fresh,world,frames,decoder=extract_video(ROOT/source["video"],ids)
    saved=pd.read_csv(ROOT/source["image_landmarks"])
    parity=extraction_parity(fresh,saved,spec["parity"]["maximum_absolute_difference"])
    smoothed=smooth_world(world)
    optional={}
    files=paths[:3]
    for path,table in zip(paths[:3],(fresh,world,smoothed)):
        write_new(path,table.to_csv(index=False).encode())
    record=dict(subject=subject,camera=camera,view_angle_degrees=CAMERAS[camera],
        extraction_parity=parity,decoder=decoder,retained_frozen_pair=source["retained_frozen_pair"],
        numerical_files={relative(p):digest(p) for p in files},optional_local_provenance=optional)
    if is_pilot:
        frozen=next((r for r in handoff["frozen_42_manifest"] if (r["subject"],r["camera"])==(subject,camera)),None)
        offset=frozen["applied_offset_seconds"] if frozen else audit["independent_offset_seconds"]
        old=pd.read_csv(ROOT/source["image_landmarks_smoothed"]).set_index("frame")
        selected=old.loc[list(ids.values())].copy()
        laboratory=load_numeric(output/f"laboratory_inputs/{subject}.csv")
        calibration=read_json(output/"calibration_inputs.json")[subject]["views"][camera]
        reference,vectors=camera_plane_reference(laboratory,calibration,selected.time.to_numpy()+offset)
        # Keep the locked MediaPipe image-trunk convention; no standing correction.
        from src.shared.calculate_biomechanical_angles import trunk_inclination_from_points
        predictions=[]
        for _,row in selected.iterrows():
            s=np.array([(row.LEFT_SHOULDER_x+row.RIGHT_SHOULDER_x)*row.image_width/2,
                        (row.LEFT_SHOULDER_y+row.RIGHT_SHOULDER_y)*row.image_height/2])
            h=np.array([(row.LEFT_HIP_x+row.RIGHT_HIP_x)*row.image_width/2,
                        (row.LEFT_HIP_y+row.RIGHT_HIP_y)*row.image_height/2])
            predictions.append(trunk_inclination_from_points(s,h))
        angular=pd.DataFrame(dict(frame=selected.index,time=selected.time.to_numpy(),
            lab_time=selected.time.to_numpy()+offset,image_trunk_degrees=predictions,
            orthographic_trunk_degrees=reference,signed_difference_degrees=np.asarray(predictions)-reference,
            camera_vector_x_mm=vectors[:,0],camera_vector_y_mm=vectors[:,1],camera_vector_z_mm=vectors[:,2]))
        angular_path=output/f"pilot_angular_inputs/{subject}/{camera}.csv"
        write_new(angular_path,angular.to_csv(index=False).encode());files.append(angular_path)
        gravity=next(r for r in read_json(output/"rotation_verification.json")["rows"]
                     if (r["subject"],r["camera"])==(subject,camera))
        evidence=render_angular_diagnostic(owner/f"subject2/{camera}_angular_diagnostic.png",frames,ids,angular,gravity)
        record.update(diagnostic_offset_seconds=offset,
            diagnostic_offset_role="frozen42_saved_offset" if frozen else "v3_audited_offset_for_excluded_view_diagnostics_only")
        optional[evidence["path"]]=evidence
        record["numerical_files"][relative(angular_path)]=digest(angular_path)
    write_json(paths[3],record);files.append(paths[3]);seal(output,stage,files)
    print(f"DONE {subject}/{camera}: {len(fresh)} decoded; parity={parity['passed']}; xyz_max={parity.get('coordinates_xyz')}",flush=True)
    return clean(record)


def require_preflight(output):
    """Require sealed preparation and passing tests before any new inference.

    Args:
        output (Path): Prepared v2 directory.

    Returns:
        tuple[dict, dict]: Immutable protocol and verified timing handoff.
    """
    verify_receipt(output,"prepare")
    spec=read_json(output/"protocol.json")
    configure_runtime(ROOT/spec["diagnostic_directory"])
    verify_public_dependencies(spec)
    tests=read_json(output/"preflight_test_receipt.json")
    if (not tests["passed"] or tests["component_tests"]["tests_run"]!=62
            or tests["implementation_sha256"]!=implementation_hashes()
            or tests["prepare_receipt_sha256"]!=digest(output/"prepare_receipt.json")):
        raise ValueError("Passing 62 component tests and v2 preflight tests required before inference")
    handoff,checksum=validated_handoff()
    if checksum!=spec["timing_handoff_sha256"]:
        raise ValueError("Timing handoff changed after preparation")
    return spec,handoff


def validate_pilot_review(review, records):
    """Reject implicit visual passes or reviews not bound to exact evidence.

    Args:
        review (dict): Explicit reviewer decisions from inspected diagnostic sheets.
        records (list[dict]): Completed Subject 2 extraction bundles.

    Returns:
        bool: All five explicit, evidence-bound reviews passed.
    """
    if not review.get("reviewer") or not isinstance(review.get("views"),dict):
        raise ValueError("Explicit named reviewer and five camera decisions required")
    if set(review["views"])!=set(CAMERAS):
        raise ValueError("Visual review must include every Subject 2 camera")
    for record in records:
        decision=review["views"][record["camera"]]
        expected={n:e["sha256"] for n,e in record["optional_local_provenance"].items()}
        if (decision.get("evidence_sha256")!=expected or not decision.get("notes")
                or decision.get("status") not in {"pass","fail","uncertain"}):
            raise ValueError("Incomplete or unbound visual review")
    return all(r["status"]=="pass" for r in review["views"].values())


def pilot(output, review_path=None):
    """Complete Subject 2 extraction, then accept an explicit visual review.

    Args:
        output (Path): Prepared v2 destination.
        review_path (Path or None): Optional new local review after image inspection.

    Returns:
        dict: Pilot status and batch gate; no automatic visual decisions.
    """
    spec,handoff=require_preflight(output)
    if (output/"pilot_receipt.json").exists():
        raise FileExistsError("Pilot already sealed")
    inventory=read_json(output/"input_inventory.json")["candidates"]
    rows=[extract_pair(output,r,spec,handoff) for r in inventory if r["subject"]=="subject2"]
    extracted=all(r["extraction_parity"]["passed"] for r in rows)
    rotation=read_json(output/"rotation_verification.json")
    if review_path is None:
        return dict(stage="pilot",status="awaiting_explicit_visual_review",
            all_five_extraction_parity_passed=extracted,rotation_checks_passed=rotation["passed"],
            views=rows,downstream_batch_authorized=False)
    review_path=Path(review_path).resolve()
    if not review_path.is_relative_to(ROOT/spec["diagnostic_directory"]):
        raise ValueError("Pilot review must be in the fresh owned diagnostic directory")
    review=read_json(review_path)
    visual=validate_pilot_review(review,rows)
    report=dict(schema_version=2,protocol_id=spec["protocol_id"],stage="pilot",
        timing_flags=spec["timing_flags"],corrected_45_manifest=None,
        all_five_extraction_parity_passed=extracted,qualified_rotation_checks_passed=rotation["passed"],
        explicit_visual_review=review,visual_review_passed=visual,
        downstream_batch_authorized=extracted and rotation["passed"] and visual,
        reference="Orthographic camera-plane trunk inclination; not pinhole endpoint projection",
        world_trunk_agreement="withheld_unverified_axis_registration",views=rows,
        optional_local_provenance={relative(review_path):dict(scope="local_only",required=False,
                                                            sha256=digest(review_path))})
    write_json(output/"pilot_report.json",report)
    write_new(output/"pilot_summary.csv",csv_bytes([dict(subject=r["subject"],camera=r["camera"],
        **r["extraction_parity"]) for r in rows]))
    seal(output,"pilot",[output/"pilot_report.json",output/"pilot_summary.csv"]+
         [output/f"subject2_{c}_receipt.json" for c in CAMERAS])
    return report


def run_batch(output):
    """Extract the remaining forty videos only after all mandatory pilot gates.

    Args:
        output (Path): Prepared and pilot-verified numerical destination.

    Returns:
        dict: All 45 parity records and explicit failures, sealed before analysis.
    """
    spec,handoff=require_preflight(output)
    verify_receipt(output,"pilot")
    if not read_json(output/"pilot_report.json")["downstream_batch_authorized"]:
        raise ValueError("Pilot gates failed; remaining videos are not authorized")
    if (output/"run_receipt.json").exists():
        raise FileExistsError("Completed batch already sealed")
    inventory=read_json(output/"input_inventory.json")["candidates"]
    rows=[extract_pair(output,r,spec,handoff) for r in inventory]
    failures=[dict(subject=r["subject"],camera=r["camera"],reasons=r["extraction_parity"]["reasons"])
              for r in rows if not r["extraction_parity"]["passed"]]
    report=dict(schema_version=2,stage="run",candidate_count=45,views=rows,
        all_45_extraction_parity_passed=not failures,failures=failures,
        agreement_cohort="frozen_42_manifest",corrected_45_eligible=False)
    write_json(output/"extraction_45.json",report)
    write_new(output/"extraction_45.csv",csv_bytes([dict(subject=r["subject"],camera=r["camera"],
        **r["extraction_parity"]) for r in rows]))
    seal(output,"run",[output/"extraction_45.json",output/"extraction_45.csv"]+
         [output/f"{r['subject']}_{r['camera']}_receipt.json" for r in rows])
    return report


def build_scoring_table(output, manifest, calibration, laboratory):
    """Build all eligible coordinate definitions on identical frozen rows.

    Args:
        output (Path): Prepared coordinate destination with extracted world CSVs.
        manifest (dict): One exact frozen pair record.
        calibration (dict): Camera-specific rotation snapshot.
        laboratory (pandas.DataFrame): Raw laboratory numerical endpoints.

    Returns:
        pandas.DataFrame: Long paired angles, retaining all original scored IDs.
    """
    subject,camera=manifest["subject"],manifest["camera"]
    baseline=load_numeric(output/f"method1_scoring/{subject}/{camera}.csv")
    ids=manifest["scored_frame_ids"]
    if baseline.frame.astype(int).tolist()!=ids:
        raise ValueError("Frozen scored IDs changed")
    image=pd.read_csv(ROOT/manifest["sources"]["mediapipe_landmarks_smoothed.csv"]).set_index("frame").loc[ids].reset_index()
    world=load_numeric(output/f"world_landmarks/{subject}/{camera}/pose_world_landmarks_smoothed.csv").set_index("frame").loc[ids].reset_index()
    if image.frame.astype(int).tolist()!=ids or world.frame.astype(int).tolist()!=ids:
        raise ValueError("A coordinate method changed scoring support")
    arrays={}
    arrays["image_3d_scaled"]={m:baseline[m+"_predicted"].to_numpy(float) for m in MEASURES[:4]}
    arrays["image_2d_plane"]=coordinate_angles(image,"image_2d_plane")
    arrays["world_3d_metric"]=coordinate_angles(world,"world_3d_metric")
    records=[]
    common=dict(subject=subject,camera=camera,view_angle_degrees=CAMERAS[camera])
    for method,outcomes in arrays.items():
        for measure,prediction in outcomes.items():
            for i,p in enumerate(prediction):
                records.append(dict(common,frame=ids[i],time=baseline.time.iloc[i],lab_time=baseline.lab_time.iloc[i],
                    measurement=measure,method=method,
                    display_name=measure.replace("_hip"," geometric hip proxy").replace("_"," "),
                    predicted=p,reference=baseline[measure+"_lab"].iloc[i]))
    orthographic,_=camera_plane_reference(laboratory,calibration,baseline.lab_time)
    trunk=baseline.trunk_inclination_predicted.to_numpy(float)
    for method,reference in (("original_2d_vs_3d",baseline.trunk_inclination_lab.to_numpy(float)),
                             ("orthographic_camera_plane",orthographic)):
        records.extend(dict(common,frame=ids[i],time=baseline.time.iloc[i],lab_time=baseline.lab_time.iloc[i],
            measurement="trunk_inclination",method=method,
            display_name="Original 2D-video versus 3D-lab trunk" if method=="original_2d_vs_3d"
                         else "Orthographic camera-plane trunk inclination",
            predicted=trunk[i],reference=reference[i]) for i in range(len(ids)))
    return pd.DataFrame(records)


def figure_text_geometry(fig):
    """Measure visible artwork text in final-canvas display coordinates.

    Args:
        fig (matplotlib.figure.Figure): Fully rendered 300-DPI fixed canvas.

    Returns:
        dict: Font minimum, edge clipping and actual text overlap evidence.
    """
    from matplotlib.text import Text
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    seen=set();items=[]
    # Locators can retain off-axis tick Text objects that Matplotlib never
    # draws. Exclude those virtual labels rather than treating them as artwork.
    hidden_ticks=set()
    for axis in fig.axes:
        for coordinate,limits in ((axis.xaxis,axis.get_xlim()),(axis.yaxis,axis.get_ylim())):
            lo,hi=sorted(limits)
            for tick in coordinate.get_major_ticks()+coordinate.get_minor_ticks():
                if not lo-1e-12 <= tick.get_loc() <= hi+1e-12:
                    hidden_ticks.update((id(tick.label1),id(tick.label2)))
    for artist in fig.findobj(Text):
        if id(artist) in seen or id(artist) in hidden_ticks or not artist.get_visible() or not artist.get_text().strip():
            continue
        seen.add(id(artist))
        bbox=artist.get_window_extent(renderer)
        if bbox.width<=0 or bbox.height<=0:
            continue
        items.append(dict(text=artist.get_text(),fontsize=float(artist.get_fontsize()),
            bounds=[float(bbox.x0),float(bbox.y0),float(bbox.x1),float(bbox.y1)]))
    width,height=fig.canvas.get_width_height()
    clipped=[r for r in items if r["bounds"][0]<0 or r["bounds"][1]<0
             or r["bounds"][2]>width or r["bounds"][3]>height]
    overlaps=[]
    for i,a in enumerate(items):
        x0,y0,x1,y1=a["bounds"]
        for b in items[i+1:]:
            u0,v0,u1,v1=b["bounds"]
            # Require positive overlap in both dimensions; touching edges are safe.
            if min(x1,u1)-max(x0,u0)>.15 and min(y1,v1)-max(y0,v0)>.15:
                overlaps.append(dict(first=a["text"],second=b["text"]))
    return dict(minimum_font_points=min(r["fontsize"] for r in items),
        clipped_text=clipped,text_overlaps=overlaps,text_artists=items,
        zero_clipping=not clipped,zero_text_overlap=not overlaps)


def publication_figure(output,views,phases,save=True):
    """Render the prespecified three-by-two fixed-size publication comparison.

    Args:
        output (Path): New numerical/artwork destination.
        views (list[dict]): View-level trial statistics.
        phases (list[dict]): Participant phase medians/quartiles.
        save (bool): Exclusively write PNG and geometry/data evidence if True.

    Returns:
        tuple: Figure object, geometry verification and exact plotted data.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from PIL import Image
    styles={"image_3d_scaled":("#0072B2","Image 3D"),"image_2d_plane":("#D55E00","Image 2D"),
            "world_3d_metric":("#009E73","World 3D")}
    trunkstyles={"original_2d_vs_3d":("#0072B2","Original trunk"),
                 "orthographic_camera_plane":("#D55E00","Camera-plane trunk")}
    plotted=[]
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":9,"axes.labelsize":10,
                         "axes.titlesize":10,"xtick.labelsize":9,"ytick.labelsize":9,
                         "legend.fontsize":9,"savefig.bbox":None,"axes.unicode_minus":True}):
        fig=plt.figure(figsize=(6.11,7.60),dpi=300,layout=None)
        axes=[]
        for row,bottom in enumerate((.715,.425,.135)):
            axes.append([fig.add_axes([.105,bottom,.335,.195]),fig.add_axes([.615,bottom,.36,.195])])
        for row,base in enumerate(("knee","hip","trunk_inclination")):
            ax,phaseax=axes[row]
            methods=styles if row<2 else trunkstyles
            measures=["left_"+base,"right_"+base] if row<2 else [base]
            for method,(color,_) in methods.items():
                for measure in measures:
                    chosen=[next(v for v in views if (v["camera"],v["measurement"],v["method"],v["metric"])==
                            (camera,measure,method,"MAE")) for camera in CAMERAS]
                    x=np.arange(5);y=np.array([r["mean"] for r in chosen])
                    side_style="-" if measure.startswith("left") or row==2 else "--"
                    ax.plot(x,y,color=color,ls=side_style,marker="o",markersize=3,lw=1.1)
                    plotted.append(dict(panel=[row,0],method=method,measurement=measure,x=x,y=y,
                                        statistic="mean participant MAE"))
                measure="right_"+base if row<2 else base
                for camera,linestyle in (("Cam2","-"),("Cam0","--")):
                    selected=sorted([r for r in phases if (r["camera"],r["measurement"],r["method"])==
                                     (camera,measure,method)],key=lambda r:r["phase"])
                    x=np.array([r["phase"] for r in selected]);y=np.array([r["median"] for r in selected])
                    phaseax.plot(x,y,color=color,ls=linestyle,lw=1.05)
                    plotted.append(dict(panel=[row,1],method=method,measurement=measure,camera=camera,
                                        x=x,y=y,statistic="participant median of repetition-mean signed errors"))
            ax.set_xticks(range(5),["−70","−45","0","+45","+70"])
            ax.set_xlabel("Nominal view (°)",labelpad=3)
            ax.set_ylabel("MAE (°)",labelpad=3)
            ax.set_ylim(bottom=0)
            ax.grid(axis="y",alpha=.2,lw=.5)
            phaseax.axhline(0,color=".45",lw=.6,zorder=0)
            phaseax.set_xlim(0,100);phaseax.set_xticks([0,50,100])
            phaseax.set_xlabel("Cycle (%)",labelpad=3)
            phaseax.set_ylabel("Signed error (°)",labelpad=2)
            phaseax.grid(axis="y",alpha=.2,lw=.5)
            titles=(("a  Knee error","b  Right knee: full cycle"),
                    ("c  Geometric hip proxies","d  Right hip proxy: full cycle"),
                    ("e  Trunk reference error","f  Trunk: full cycle"))
            ax.set_title(titles[row][0],pad=7,loc="left")
            phaseax.set_title(titles[row][1],pad=7,loc="left")
            for panel in (ax,phaseax):
                panel.spines[["top","right"]].set_visible(False)
                panel.tick_params(length=3,pad=3)
        fig.legend([Line2D([],[],color=c,lw=1.5) for c,_ in styles.values()],
            [label for _,label in styles.values()],loc="upper center",bbox_to_anchor=(.5,.998),
            ncol=3,frameon=False,columnspacing=1.4,handlelength=1.8)
        fig.legend([Line2D([],[],color=".2",ls="-"),Line2D([],[],color=".2",ls="--")],
            ["Left","Right"],loc="center",bbox_to_anchor=(.27,.065),ncol=2,frameon=False,
            columnspacing=1.1,handlelength=1.6)
        fig.legend([Line2D([],[],color=".2",ls="-"),Line2D([],[],color=".2",ls="--")],
            ["0°","−70°"],loc="center",bbox_to_anchor=(.79,.065),ncol=2,frameon=False,
            columnspacing=1.1,handlelength=1.6)
        fig.text(.5,.039,"Trunk: blue = original; orange = orthographic camera plane",
                 ha="center",va="center",fontsize=9)
        fig.text(.5,.014,"Nominal groups retained; Subject 8 has reversed physical camera order.",
                 ha="center",va="center",fontsize=9)
        geometry=figure_text_geometry(fig)
        if geometry["minimum_font_points"]<9 or not geometry["zero_clipping"] or not geometry["zero_text_overlap"]:
            raise ValueError("Publication text geometry failed: "+json.dumps(clean(geometry))[:5000])
        stream=io.BytesIO()
        fig.savefig(stream,format="png",dpi=300,bbox_inches=None)
        png=stream.getvalue()
        with Image.open(io.BytesIO(png)) as im:
            geometry.update(pixels=list(im.size),dpi=list(im.info.get("dpi",[])),inches=[6.11,7.60],
                axis_title_points=10,panel_title_points=10,tick_points=9,legend_points=9,
                font_family="DejaVu Sans",bbox_inches=None)
        if geometry["pixels"]!=[1833,2280] or any(abs(v-300)>.01 for v in geometry["dpi"]):
            raise ValueError("Publication PNG geometry mismatch")
        if save:
            write_new(output/"lab_coordinate_comparison_publication.png",png)
            write_json(output/"figure_verification.json",geometry)
            write_json(output/"figure_data.json",plotted)
        return fig,geometry,clean(plotted)


def finalize(output):
    """Seal frozen-cohort coordinate results without creating a corrected cohort.

    Args:
        output (Path): Prepared, reviewed, checksum-complete extraction destination.

    Returns:
        dict: Frozen agreement results, limitations, mandatory gates and receipts.
    """
    if (output/"finalize_receipt.json").exists():
        raise FileExistsError("Finalization already sealed")
    spec,handoff=require_preflight(output)
    verify_receipt(output,"pilot");verify_receipt(output,"run")
    extraction=read_json(output/"extraction_45.json")
    blocked=[]
    if not extraction["all_45_extraction_parity_passed"]:
        blocked.append("one_or_more_extraction_parity_failures")
    frozen=read_json(output/"frozen_42_manifest.json")["records"]
    calibrations=read_json(output/"calibration_inputs.json")
    labs={s:load_numeric(output/f"laboratory_inputs/{s}.csv") for s in SUBJECTS}
    trials,waves,biases,support=[],[],[],[]
    files=[]
    for manifest in frozen:
        subject,camera=manifest["subject"],manifest["camera"]
        scoring=build_scoring_table(output,manifest,calibrations[subject]["views"][camera],labs[subject])
        path=output/f"coordinate_scoring/{subject}/{camera}.csv"
        if path.exists():
            raise FileExistsError("Unsealed partial finalization; use fresh reproduction destination")
        write_new(path,scoring.to_csv(index=False).encode());files.append(path)
        for (measure,method),group in scoring.groupby(["measurement","method"],sort=False):
            metric=agreement(group.predicted,group.reference)
            row=dict(subject=subject,camera=camera,view_angle_degrees=CAMERAS[camera],
                measurement=measure,method=method,display_name=group.display_name.iloc[0],
                repetitions=len(manifest["scoring_event_windows"]),**metric)
            trials.append(row)
            if metric["status"]!="complete":
                blocked.append(f"{subject}/{camera}/{measure}/{method}: {metric['reason']}")
            support.append(dict(subject=subject,camera=camera,measurement=measure,method=method,
                frame_ids=group.frame.astype(int).tolist(),frame_count=len(group),
                start_video_time=float(group.time.iloc[0]),end_video_time=float(group.time.iloc[-1]),
                offset_seconds=manifest["applied_offset_seconds"],repetition_windows=len(manifest["scoring_event_windows"])))
        wave,bias=phase_table(scoring,manifest);waves.extend(wave);biases.extend(bias)
    views,overall,contrasts,paired=summarize_trials(trials)
    phases=phase_summary(pd.DataFrame(waves))
    for name,rows in (("coordinate_trial_metrics",trials),("coordinate_view_summary",views),
                      ("coordinate_camera_balanced",overall),("coordinate_paired_contrasts",contrasts),
                      ("coordinate_paired_values",paired),("phase_summary",phases),
                      ("scoring_support",support)):
        for suffix,payload in (("json",encoded(dict(rows=rows))),("csv",csv_bytes(rows))):
            path=output/f"{name}.{suffix}";write_new(path,payload);files.append(path)
    for name,rows in (("phase_repetition_errors",waves),("anchor_bottom_bias",biases)):
        path=output/f"{name}.csv";write_new(path,csv_bytes(rows));files.append(path)
    bias_summary=[]
    for keys,group in pd.DataFrame(biases).groupby(["measurement","method","camera"],sort=False):
        measure,method,camera=keys
        participants=group.groupby("subject")[["standing_bias","bottom_bias"]].mean()
        bias_summary.append(dict(measurement=measure,method=method,camera=camera,
            participant_n=len(participants),repetition_view_windows=len(group),
            standing_bias=describe(participants.standing_bias.tolist()),
            bottom_bias=describe(participants.bottom_bias.tolist()),
            bottom_minus_standing=describe((participants.bottom_bias-participants.standing_bias).tolist())))
    write_json(output/"standing_bottom_summary.json",dict(rows=bias_summary));files.append(output/"standing_bottom_summary.json")
    figure=None
    if not blocked:
        import matplotlib.pyplot as plt
        fig,figure,_=publication_figure(output,views,phases)
        plt.close(fig)
        files.extend(output/name for name in ("lab_coordinate_comparison_publication.png","figure_verification.json","figure_data.json"))
    result=dict(schema_version=2,protocol_id=spec["protocol_id"],stage="finalize",
        status="complete" if not blocked else "blocked",blocking_reasons=blocked,
        frozen_pairs=42,scored_frames_per_definition=22860,repetition_view_windows_per_definition=131,
        coordinate_methods=["image_3d_scaled","image_2d_plane","world_3d_metric"],
        trunk_definitions=["original_2d_vs_3d","orthographic_camera_plane"],
        timing_flags=spec["timing_flags"],corrected_45_eligible=False,corrected_45_manifest=None,
        all_45_extraction_parity_passed=extraction["all_45_extraction_parity_passed"],
        method1_baseline_parity=read_json(output/"method1_baseline_parity.json")["passed"],
        camera_balanced=overall,paired_contrasts=contrasts,standing_bottom=bias_summary,figure=figure,
        world_trunk_agreement=dict(status="withheld",reason="No independent MediaPipe-world axis registration to laboratory gravity"),
        limitations=[spec["projection"]["limitation"],spec["projection"]["nominal_label_exception"],
            "Frozen saved timing is retained, including known imperfect offsets; coordinate sensitivity does not correct synchronization.",
            "Nominal view rankings are not participant-centred calibrated camera bearings.",
            "Geometric hip proxies are shoulder-hip-knee angles, not anatomical hip joint rotations."],
        public_dependencies={relative(output/"protocol.json"):digest(output/"protocol.json"),
            relative(TIMING_ROOT/"timing_handoff.json"):spec["timing_handoff_sha256"]},
        optional_local_provenance=spec["optional_local_provenance"])
    write_json(output/"results_summary.json",result);files.append(output/"results_summary.json")
    handoff_result=dict(protocol_id=spec["protocol_id"],status=result["status"],primary_cohort="frozen_42_manifest",
        frozen_42_manifest=frozen,corrected_45_manifest=None,world_trunk_agreement=result["world_trunk_agreement"],
        public_dependencies={relative(p):digest(p) for p in files+[output/"protocol.json"]},
        optional_local_provenance=spec["optional_local_provenance"],blocking_reasons=blocked)
    write_json(output/"coordinate_handoff.json",handoff_result);files.append(output/"coordinate_handoff.json")
    write_new(output/"coordinate_handoff.sha256",(digest(output/"coordinate_handoff.json")+"  coordinate_handoff.json\n").encode())
    files.append(output/"coordinate_handoff.sha256")
    seal(output,"finalize",files)
    return result


def main(argv=None):
    """Dispatch the four approved stages with strict owned-write boundaries.

    Args:
        argv (list[str] or None): Explicit CLI arguments or the process command.

    Returns:
        int: Zero for completed stages; failed scientific gates remain explicit.
    """
    if '--verify' in (sys.argv[1:] if argv is None else argv):
        return PUBLIC_RELEASE.public_verify('test_lab_coordinates.py')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("prepare","pilot","run","finalize"),required=True)
    parser.add_argument("--output-dir",default="outputs/validation_extensions/coordinates/v2")
    parser.add_argument("--run-id",help="Fresh v2_ diagnostic identifier for prepare")
    parser.add_argument("--pilot-review",help="Explicit evidence-bound local pilot review")
    args=parser.parse_args(argv)
    output=resolve_output_dir(args.output_dir)
    run_id=args.run_id or "v2_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    owner=DIAGNOSTIC_ROOT/run_id if args.stage=="prepare" else ROOT/read_json(output/"protocol.json")["diagnostic_directory"]
    install_write_guard(output,owner)
    if args.stage=="prepare": result=prepare(output,run_id)
    elif args.stage=="pilot": result=pilot(output,args.pilot_review)
    elif args.stage=="run": result=run_batch(output)
    else: result=finalize(output)
    print(json.dumps(clean({k:v for k,v in result.items() if k not in
        {"views","camera_balanced","paired_contrasts","standing_bottom","figure"}}),indent=2),flush=True)
    return 0


_PUBLIC_METHOD1 = None
_PUBLIC_PHASE = None


def public_method1():
    """Reconstruct frozen Method 1 tables from bundled image numerical inputs.

    Returns:
        dict: Forty-two unrounded scoring DataFrames keyed by historical path.
    """
    global _PUBLIC_METHOD1
    if _PUBLIC_METHOD1 is None:
        frozen = read_json(OUTPUT_ROOT / 'frozen_42_manifest.json')['records']
        _, _PUBLIC_METHOD1 = reconstruct_method1(frozen)
    return _PUBLIC_METHOD1


def public_phase_rows():
    """Rebuild omitted repetition-phase rows using retained scoring and windows.

    Returns:
        pandas.DataFrame: All 131 by 14 by 101 numerical phase observations.
    """
    global _PUBLIC_PHASE
    if _PUBLIC_PHASE is None:
        waves = []
        for row in read_json(OUTPUT_ROOT / 'frozen_42_manifest.json')['records']:
            table = load_numeric(OUTPUT_ROOT / f"coordinate_scoring/{row['subject']}/{row['camera']}.csv")
            wave, _ = phase_table(table, row)
            waves.extend(wave)
        _PUBLIC_PHASE = pd.DataFrame(waves)
    return _PUBLIC_PHASE


if __name__=="__main__":
    raise SystemExit(main())
