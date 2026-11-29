"""Read OpenCap OpenSim motion files without changing their angle convention.

OpenCap's ``knee_angle_r`` and ``knee_angle_l`` coordinates are stored in
degrees when ``inDegrees=yes`` and use OpenSim's flexion-positive convention:
approximately 0 degrees is full knee extension.  This module deliberately
preserves that convention.  Consumers comparing these values with the
lab/MediaPipe included-angle convention (approximately 180 degrees at full
extension) must make that conversion explicitly.


Pipeline role:
    Parses OpenSim MOT inputs with explicit header, dimensions, and degree-unit
    checks. Provides validated motion data to laboratory biomechanical parsing
    and exports flexion-positive OpenCap knees for isolated supplementary
    comparisons. It does not replace matched-geometry primary TRC references.

Notes:
    Input values are neither smoothed nor calibrated. Explicit convention
    conversion occurs only at consumers needing included knee angles.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = ("time", "knee_angle_r", "knee_angle_l")


def _parse_header(lines: list[str]) -> tuple[dict[str, str], int]:
    """Read key/value metadata and locate the column header after endheader.

    Args:
        lines (list[str]): MOT text split into lines.

    Returns:
        tuple[dict[str, str], int]: Lower-case metadata keys and zero-based
            column-header index.

    Raises:
        ValueError: The endheader marker is absent.
    """
    metadata: dict[str, str] = {}
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.lower() == "endheader":
            return metadata, index + 1
        if "=" in stripped:
            key, value = stripped.split("=", 1)
            metadata[key.strip().lower()] = value.strip()
    raise ValueError("OpenSim .mot file has no endheader marker.")


def load_opensim_mot(mot_file):
    """Return validated OpenSim motion data and parsed header metadata.

    Reject malformed dimensions or unsupported angle units before using motion data.

    Args:
        mot_file (str or pathlib.Path): OpenSim MOT source file.

    Returns:
        tuple[pandas.DataFrame, dict]: Numeric motion table and parsed header metadata.

    Raises:
        ValueError: Units, headers, time/knee values, row widths, or declared dimensions
            are invalid.
        OSError: Source file cannot be read.
    """
    mot_file = Path(mot_file)
    lines = mot_file.read_text(encoding="utf-8", errors="ignore").splitlines()
    metadata, column_index = _parse_header(lines)
    # Do not silently treat radians as degrees: unit ambiguity would produce
    # plausible-looking but invalid knee comparisons.
    if metadata.get("indegrees", "").lower() != "yes":
        raise ValueError("OpenSim .mot knee angles must declare inDegrees=yes; radians are unsupported.")
    if column_index >= len(lines):
        raise ValueError("OpenSim .mot file has no column-name row after endheader.")
    columns = lines[column_index].split()
    missing = set(REQUIRED_COLUMNS) - set(columns)
    if missing:
        raise ValueError(f"OpenSim .mot file is missing required knee columns: {sorted(missing)}")
    rows = [line.split() for line in lines[column_index + 1 :] if line.strip()]
    if not rows:
        raise ValueError("OpenSim .mot file contains no motion rows.")
    if any(len(row) != len(columns) for row in rows):
        raise ValueError("OpenSim .mot data rows do not match the declared column count.")
    data = pd.DataFrame(rows, columns=columns).apply(pd.to_numeric, errors="coerce")
    if data[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("OpenSim .mot has non-numeric or missing time/knee-angle values.")
    for key in ("nrows", "ncolumns"):
        if key not in metadata:
            raise ValueError(f"OpenSim .mot header is missing {key}.")
    try:
        expected_rows, expected_columns = int(metadata["nrows"]), int(metadata["ncolumns"])
    except ValueError as error:
        raise ValueError("OpenSim .mot nRows/nColumns header values must be integers.") from error
    if expected_rows != len(data) or expected_columns != len(columns):
        raise ValueError(
            f"OpenSim .mot header/data mismatch: declared {expected_rows}x{expected_columns}, "
            f"found {len(data)}x{len(columns)}."
        )
    return data, metadata


def extract_opencap_knee_angles(mot_file, output_csv):
    """Write flexion-positive OpenCap knee angles and return ``output_csv``.

    Export validated OpenCap knees in their original flexion-positive convention.

    Args:
        mot_file (str or pathlib.Path): MOT file declaring inDegrees=yes.
        output_csv (str or pathlib.Path): Destination supplementary OpenCap angle CSV.

    Returns:
        pathlib.Path: Written frame/time and bilateral OpenCap-flexion table.

    Raises:
        ValueError: MOT validation fails.
    """
    data, _ = load_opensim_mot(mot_file)
    output = pd.DataFrame({
        "frame": range(len(data)),
        "time": data["time"],
        "right_knee_flexion_opencap": data["knee_angle_r"],
        "left_knee_flexion_opencap": data["knee_angle_l"],
    })
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_csv, index=False)
    return output_csv
