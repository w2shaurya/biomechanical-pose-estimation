"""Knee-angle computation from correctly scaled MediaPipe coordinates.

Pipeline role:
    Converts smoothed MediaPipe landmarks into bilateral included knee angles
    for both study arms. Input rows contain frame/time, image dimensions, and
    hip/knee/ankle coordinates; output CSV preserves every frame. A straight
    knee is approximately 180 degrees, not zero flexion.

Notes:
    Width scales x/z and height scales y before vector geometry. Same-side hip
    points match the laboratory HJC-knee-ankle construction. No calibration,
    angle smoothing, or missing-frame removal is performed.
"""

from pathlib import Path

import numpy as np
import pandas as pd


def calculate_angle(a, b, c):
    """Return angle ABC in degrees, or NaN for an invalid/zero-length vector.

    Evaluate the included joint angle with finite-vector safeguards.

    Args:
        a (array-like): Proximal point in the same coordinate scale as b and c.
        b (array-like): Joint vertex at which the included angle is measured.
        c (array-like): Distal point in the same coordinate scale as a and b.

    Returns:
        float: Included angle in degrees, or NaN for invalid segment geometry.
    """
    a, b, c = np.asarray(a, dtype=float), np.asarray(b, dtype=float), np.asarray(c, dtype=float)
    ba, bc = a - b, c - b
    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)
    if not np.isfinite(denominator) or denominator == 0:
        return np.nan
    # Clip roundoff at the arccos domain boundary without calibrating the angle.
    cosine = np.clip(np.dot(ba, bc) / denominator, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def _point(row, landmark):
    """Rescale a normalized landmark before constructing joint vectors.

    Args:
        row (pandas.Series or mapping): Landmark fields plus image_width and
            image_height.
        landmark (str): MediaPipe landmark prefix such as RIGHT_KNEE.

    Returns:
        numpy.ndarray: Three coordinates scaled as x*width, y*height, z*width.
    """
    # MediaPipe uses width units for x/z and height units for y; comparing
    # normalized axes directly would distort angles in non-square frames.
    width, height = row["image_width"], row["image_height"]
    return np.array(
        [row[f"{landmark}_x"] * width, row[f"{landmark}_y"] * height,
         row[f"{landmark}_z"] * width],
        dtype=float,
    )


def calculate_knee_angles(input_csv, output_csv):
    """Calculate side-specific straight-knee-is-180-degree angles for every frame.

    Each MediaPipe knee uses the corresponding hip landmark.  This matches the
    laboratory reference geometry (R_HJC/L_HJC -> knee -> ankle) and avoids
    coupling the two legs through an artificial midpoint-hip proximal point.
    

    Read scaled same-side geometry and write a frame-aligned angle table.

    Args:
        input_csv (str or pathlib.Path): Smoothed landmark CSV with per-row dimensions.
        output_csv (str or pathlib.Path): Destination bilateral included-angle CSV.

    Returns:
        pathlib.Path: Written table; failed frame calculations retain NaN angles.

    Raises:
        ValueError: Required timing, dimension, or landmark columns are missing.
    """
    df = pd.read_csv(input_csv)
    required = {"frame", "time", "image_width", "image_height"}
    landmarks = ("LEFT_HIP", "RIGHT_HIP", "LEFT_KNEE", "RIGHT_KNEE", "LEFT_ANKLE", "RIGHT_ANKLE")
    required |= {f"{landmark}_{axis}" for landmark in landmarks for axis in ("x", "y", "z")}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Landmark file is missing required columns: {sorted(missing)}")

    results = []
    for _, row in df.iterrows():
        output = {"frame": row["frame"], "time": row["time"], "pose_detected": bool(row.get("pose_detected", True))}
        try:
            output["right_knee_angle"] = calculate_angle(
                _point(row, "RIGHT_HIP"), _point(row, "RIGHT_KNEE"), _point(row, "RIGHT_ANKLE")
            )
            output["left_knee_angle"] = calculate_angle(
                _point(row, "LEFT_HIP"), _point(row, "LEFT_KNEE"), _point(row, "LEFT_ANKLE")
            )
        except (KeyError, TypeError, ValueError):
            output["right_knee_angle"] = np.nan
            output["left_knee_angle"] = np.nan
        results.append(output)

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output_path, index=False)
    print(f"Calculated knee angles for {len(results)} timeline frames -> {output_path}")
    return output_path
