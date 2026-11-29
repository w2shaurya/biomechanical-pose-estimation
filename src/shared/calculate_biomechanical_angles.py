"""MediaPipe hip flexion, trunk inclination, and fixed-anchor depth inputs.

All geometric calculations rescale MediaPipe x/z by image width and y by image
height before forming vectors.  ``trunk_inclination`` is the angle of the
shoulder-to-hip vector relative to downward image vertical.  It is
camera-tilt-sensitive because camera roll was not logged, and is most useful
for sagittal forward lean from Cam0/Cam4; Cam2 is geometrically least
informative for this measurement.


Pipeline role:
    Reads the shared smoothed landmark table and writes frame-aligned hip
    flexion, trunk inclination, and bilateral hip/ankle image-height inputs.
    Laboratory and smartphone callers subsequently establish their own valid
    repetition-specific upright depth anchors; this stage does not segment.

Notes:
    Hip flexion is 180 minus the included angle. Depth inputs are pixel
    positions, not calibrated physical lengths. Missing geometry stays NaN;
    no angle-level smoothing or camera-pose correction is applied.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.shared.calculate_knee_angle import calculate_angle


LANDMARKS = (
    "LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_HIP", "RIGHT_HIP",
    "LEFT_KNEE", "RIGHT_KNEE", "LEFT_ANKLE", "RIGHT_ANKLE",
)
COORDINATES = ("x", "y", "z")


def scaled_point(row, landmark):
    """Return a MediaPipe landmark in pixel-scaled x/y/z coordinates.

    Put all axes into a common pixel-scaled construction before geometry.

    Args:
        row (pandas.Series or mapping): Landmark fields and decoded image dimensions.
        landmark (str): Landmark prefix, for example LEFT_HIP.

    Returns:
        numpy.ndarray: x*width, y*height, z*width coordinates.
    """
    return np.asarray([
        row[f"{landmark}_x"] * row["image_width"],
        row[f"{landmark}_y"] * row["image_height"],
        row[f"{landmark}_z"] * row["image_width"],
    ], dtype=float)


def flexion_from_included_angle(included_angle):
    """Convert an included joint angle to flexion-positive degrees.

    Express straight-joint extension as approximately zero flexion.

    Args:
        included_angle (float): Included joint angle in degrees.

    Returns:
        float: Flexion-positive degrees, or NaN for a non-finite input.
    """
    return np.nan if not np.isfinite(included_angle) else float(180.0 - included_angle)


def trunk_inclination_from_points(shoulder_midpoint, hip_midpoint):
    """Return shoulder-to-hip inclination relative to downward image vertical.

    Measure image-plane posture relative to downward image vertical.

    Args:
        shoulder_midpoint (array-like): Bilateral shoulder midpoint in scaled
            coordinates.
        hip_midpoint (array-like): Bilateral hip midpoint in the same scale.

    Returns:
        float: Inclination in degrees, or NaN for invalid/zero-length xy geometry.
    """
    shoulder_midpoint = np.asarray(shoulder_midpoint, dtype=float)
    hip_midpoint = np.asarray(hip_midpoint, dtype=float)
    # This construct is image-plane inclination; inferred z is deliberately
    # excluded, so camera roll and out-of-plane motion remain limitations.
    vector = (hip_midpoint - shoulder_midpoint)[:2]
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm == 0:
        return np.nan
    cosine = np.clip(np.dot(vector, np.array([0.0, 1.0])) / norm, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def calculate_biomechanical_angles(input_csv, output_csv):
    """Write frame-aligned hip-flexion, trunk, and fixed-anchor depth inputs.

    Derive source trajectories while leaving depth anchoring downstream.

    Args:
        input_csv (str or pathlib.Path): Smoothed landmark table with dimensions.
        output_csv (str or pathlib.Path): Destination frame-aligned biomechanics CSV.

    Returns:
        pathlib.Path: Written hip/trunk/depth-input table.

    Raises:
        ValueError: Required timing, dimensions, or landmark columns are missing.
    """
    df = pd.read_csv(input_csv)
    required = {"frame", "time", "image_width", "image_height"}
    required |= {f"{landmark}_{axis}" for landmark in LANDMARKS for axis in COORDINATES}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Landmark file is missing required columns: {sorted(missing)}")

    rows = []
    for _, row in df.iterrows():
        output = {"frame": row["frame"], "time": row["time"], "pose_detected": bool(row.get("pose_detected", True))}
        try:
            left_shoulder, right_shoulder = scaled_point(row, "LEFT_SHOULDER"), scaled_point(row, "RIGHT_SHOULDER")
            left_hip, right_hip = scaled_point(row, "LEFT_HIP"), scaled_point(row, "RIGHT_HIP")
            left_knee, right_knee = scaled_point(row, "LEFT_KNEE"), scaled_point(row, "RIGHT_KNEE")
            left_ankle, right_ankle = scaled_point(row, "LEFT_ANKLE"), scaled_point(row, "RIGHT_ANKLE")
            shoulder_midpoint = (left_shoulder + right_shoulder) / 2.0
            hip_midpoint = (left_hip + right_hip) / 2.0
            ankle_midpoint = (left_ankle + right_ankle) / 2.0
            output.update({
                "right_hip_angle": flexion_from_included_angle(calculate_angle(right_shoulder, right_hip, right_knee)),
                "left_hip_angle": flexion_from_included_angle(calculate_angle(left_shoulder, left_hip, left_knee)),
                "trunk_inclination": trunk_inclination_from_points(shoulder_midpoint, hip_midpoint),
                # These image-space coordinates are intentionally retained as
                # separate positions.  Depth uses the baseline ankle position
                # as a fixed anchor; it never mixes this image trajectory with
                # a 3-D Euclidean length.
                "midpoint_hip_y_px": float(hip_midpoint[1]),
                "midpoint_ankle_y_px": float(ankle_midpoint[1]),
            })
        except (KeyError, TypeError, ValueError):
            output.update({key: np.nan for key in (
                "right_hip_angle", "left_hip_angle", "trunk_inclination", "midpoint_hip_y_px",
                "midpoint_ankle_y_px",
            )})
        rows.append(output)

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    return output_path
