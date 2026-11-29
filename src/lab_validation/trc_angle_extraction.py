"""Validated extraction of laboratory knee angles from OpenCap TRC files.

Pipeline role:
    Laboratory parser/geometry stage: locates Frame/Time and marker headers in
    TRC text, validates XYZ triplets and required markers, and writes same-side
    HJC-knee-ankle included angles and shoulder-HJC-knee hip flexion by lab time.
    These measurements provide the raw reference for primary schema-v4 scoring.

Notes:
    No laboratory smoothing or angle calibration is applied. Marker order and
    header-line counts are discovered rather than assumed. Invalid coordinate
    geometry propagates NaN while malformed file structure raises an error.
"""

from pathlib import Path

import numpy as np
import pandas as pd


KNEE_REQUIRED_MARKERS = ("R_HJC", "r_knee", "r_ankle", "L_HJC", "L_knee", "L_ankle")
HIP_REQUIRED_MARKERS = ("R_Shoulder", "L_Shoulder")


def calculate_angle(a, b, c):
    """Return angle ABC in degrees, or NaN if either segment is invalid.

    Compute an included reference angle in consistent source coordinates.

    Args:
        a (array-like): Proximal laboratory point.
        b (array-like): Joint vertex in the same coordinate system.
        c (array-like): Distal laboratory point.

    Returns:
        float: Included degrees, or NaN for non-finite/zero-length geometry.
    """
    a, b, c = np.asarray(a, dtype=float), np.asarray(b, dtype=float), np.asarray(c, dtype=float)
    ba, bc = a - b, c - b
    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)
    if not np.isfinite(denominator) or denominator == 0:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(ba, bc) / denominator, -1.0, 1.0))))


def _header_index(lines):
    """Locate the marker header without relying on export-specific line counts.

    Args:
        lines (list[str]): Complete TRC text lines.

    Returns:
        int: Zero-based index of the Frame/Time marker-name header.

    Raises:
        ValueError: No Frame/Time marker header is present.
    """
    for index, line in enumerate(lines):
        fields = [field.strip() for field in line.rstrip("\r\n").split("\t")]
        if len(fields) >= 2 and fields[0].lower().startswith("frame") and fields[1].lower() == "time":
            return index
    raise ValueError("TRC file has no Frame/Time marker header.")


def load_trc(filepath):
    """Read a TRC without assuming fixed line numbers or marker positions.

    Validate TRC marker layout and parse numeric rows with their original times.

    Args:
        filepath (str or pathlib.Path): Laboratory TRC source file.

    Returns:
        pandas.DataFrame: Frame, Time, and marker_X/Y/Z columns in source units.

    Raises:
        ValueError: Headers, marker triplets, row widths, required knees, or frame/time
            values are invalid.
        OSError: Source file cannot be read.
    """
    filepath = Path(filepath)
    with filepath.open("r", encoding="utf-8", errors="ignore") as handle:
        lines = handle.readlines()

    marker_index = _header_index(lines)
    if marker_index + 2 >= len(lines):
        raise ValueError("TRC marker header is incomplete.")
    marker_fields = [field.strip() for field in lines[marker_index].rstrip("\r\n").split("\t")]
    coordinate_fields = [field.strip() for field in lines[marker_index + 1].rstrip("\r\n").split("\t")]
    # OpenCap exports a terminal delimiter on both header rows; it is not a marker.
    while marker_fields and coordinate_fields and not marker_fields[-1] and not coordinate_fields[-1]:
        marker_fields.pop()
        coordinate_fields.pop()
    if len(marker_fields) != len(coordinate_fields):
        raise ValueError("TRC marker and coordinate headers have different widths.")

    columns = ["Frame", "Time"]
    markers = []
    for index in range(2, len(coordinate_fields), 3):
        if index + 2 >= len(coordinate_fields):
            raise ValueError("TRC coordinate header does not contain complete XYZ triplets.")
        marker = marker_fields[index]
        if not marker:
            raise ValueError(f"TRC marker name is missing for coordinate triplet {index}.")
        markers.append(marker)
        columns.extend([f"{marker}_X", f"{marker}_Y", f"{marker}_Z"])

    missing = set(KNEE_REQUIRED_MARKERS) - set(markers)
    if missing:
        raise ValueError(f"TRC file is missing knee-angle markers: {sorted(missing)}")

    records = []
    for line_number, line in enumerate(lines[marker_index + 2 :], start=marker_index + 3):
        if not line.strip():
            continue
        values = line.rstrip("\r\n").split("\t")
        while len(values) > len(columns) and not values[-1]:
            values.pop()
        if len(values) != len(columns):
            raise ValueError(f"TRC data row {line_number} has {len(values)} fields; expected {len(columns)}.")
        records.append(values)

    data = pd.DataFrame(records, columns=columns).apply(pd.to_numeric, errors="coerce")
    if data.empty or data[["Frame", "Time"]].isna().any().any():
        raise ValueError("TRC contains no valid frame/time rows.")
    return data


def extract_lab_knee_angles(trc_file, output_csv):
    """Calculate lab knee and flexion-positive hip angles from a laboratory TRC.

    Write reference knee included angles and flexion-positive hip trajectories.

    Args:
        trc_file (str or pathlib.Path): Laboratory TRC containing knee and shoulder
            markers.
        output_csv (str or pathlib.Path): Destination frame/time-aligned reference angle
            CSV.

    Returns:
        pathlib.Path: Written laboratory knee/hip angle table.

    Raises:
        ValueError: TRC structure or required knee/shoulder markers are invalid.
    """
    df = load_trc(trc_file)
    required_columns = {
        f"{marker}_{axis}" for marker in HIP_REQUIRED_MARKERS for axis in ("X", "Y", "Z")
    }
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"TRC file is missing hip-angle markers: {sorted(missing)}")
    rows = []
    for _, row in df.iterrows():
        # Use the same-side HJC as the proximal knee point, matching the
        # MediaPipe same-side hip geometry rather than a bilateral midpoint.
        right = calculate_angle(
            [row["R_HJC_X"], row["R_HJC_Y"], row["R_HJC_Z"]],
            [row["r_knee_X"], row["r_knee_Y"], row["r_knee_Z"]],
            [row["r_ankle_X"], row["r_ankle_Y"], row["r_ankle_Z"]],
        )
        left = calculate_angle(
            [row["L_HJC_X"], row["L_HJC_Y"], row["L_HJC_Z"]],
            [row["L_knee_X"], row["L_knee_Y"], row["L_knee_Z"]],
            [row["L_ankle_X"], row["L_ankle_Y"], row["L_ankle_Z"]],
        )
        right_hip = 180.0 - calculate_angle(
            [row["R_Shoulder_X"], row["R_Shoulder_Y"], row["R_Shoulder_Z"]],
            [row["R_HJC_X"], row["R_HJC_Y"], row["R_HJC_Z"]],
            [row["r_knee_X"], row["r_knee_Y"], row["r_knee_Z"]],
        )
        left_hip = 180.0 - calculate_angle(
            [row["L_Shoulder_X"], row["L_Shoulder_Y"], row["L_Shoulder_Z"]],
            [row["L_HJC_X"], row["L_HJC_Y"], row["L_HJC_Z"]],
            [row["L_knee_X"], row["L_knee_Y"], row["L_knee_Z"]],
        )
        rows.append({
            "frame": row["Frame"], "time": row["Time"],
            "right_knee_angle": right, "left_knee_angle": left,
            "right_hip_angle": right_hip, "left_hip_angle": left_hip,
        })

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(f"Extracted {len(rows)} laboratory knee-angle frames -> {output_path}")
    return output_path
