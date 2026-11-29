"""Laboratory trunk and fixed-anchor squat-depth inputs from MOT and TRC data.

Pipeline role:
    Supplies primary matched-TRC trunk inclination and bilateral hip/ankle
    vertical trajectories, interpolated onto MOT times within measured bounds.
    Also retains pelvis_ty and a labelled -lumbar_extension supplementary
    proxy. Writes the laboratory biomechanical CSV and returns provenance.

Notes:
    Dataset TRC positions are treated as millimetres and vertical outputs are
    converted to metres. Source-specific upright depth anchors are established
    downstream. Global trunk inclination and lumbar flexion are different
    constructs; no laboratory signal is smoothed or extrapolated.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.lab_validation.mot_angle_extraction import load_opensim_mot
from src.lab_validation.trc_angle_extraction import load_trc


MOT_REQUIRED_COLUMNS = ("time", "lumbar_extension", "pelvis_ty")
TRC_BIOMECHANICAL_MARKERS = ("R_HJC", "L_HJC", "r_ankle", "L_ankle", "R_Shoulder", "L_Shoulder")


def lab_biomechanical_trajectories_from_trc(trc_file):
    """Return matched laboratory trunk and depth trajectories by TRC time.

    TRC coordinates are millimetres in this dataset.  The laboratory vertical
    axis is +Y, so HJC height above ankle is positive in an upright pose.
    

    Derive matched global posture and depth inputs from laboratory markers.

    Args:
        trc_file (str or pathlib.Path): Laboratory TRC with HJC, ankle, and shoulder
            markers.

    Returns:
        pandas.DataFrame: Lab time, trunk degrees, hip/ankle midpoint heights in metres,
            and hip-to-ankle length.

    Raises:
        ValueError: TRC structure or required trunk/depth markers are invalid.
    """
    data = load_trc(trc_file)
    required = {
        f"{marker}_{axis}" for marker in TRC_BIOMECHANICAL_MARKERS for axis in ("X", "Y", "Z")
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"TRC file is missing trunk/depth markers: {sorted(missing)}")

    def point(marker):
        """Read one marker XYZ trajectory from the enclosing validated TRC table.

        Args:
            marker (str): Exact marker prefix in the enclosing data columns.

        Returns:
            numpy.ndarray: N-by-3 marker coordinates in TRC source units.
        """
        return data[[f"{marker}_X", f"{marker}_Y", f"{marker}_Z"]].to_numpy(dtype=float)

    right_hip, left_hip = point("R_HJC"), point("L_HJC")
    right_ankle, left_ankle = point("r_ankle"), point("L_ankle")
    right_shoulder, left_shoulder = point("R_Shoulder"), point("L_Shoulder")
    hip_midpoint = (right_hip + left_hip) / 2.0
    ankle_midpoint = (right_ankle + left_ankle) / 2.0
    shoulder_midpoint = (right_shoulder + left_shoulder) / 2.0
    trunk_vector = hip_midpoint - shoulder_midpoint
    trunk_norm = np.linalg.norm(trunk_vector, axis=1)
    trunk_inclination = np.full(len(data), np.nan, dtype=float)
    valid_trunk = np.isfinite(trunk_norm) & (trunk_norm > 0)
    # Laboratory +Y is upward; hip-minus-shoulder therefore aligns with -Y
    # in an upright participant, matching the downward image vertical used by
    # the MediaPipe definition.
    trunk_inclination[valid_trunk] = np.degrees(np.arccos(np.clip(
        -trunk_vector[valid_trunk, 1] / trunk_norm[valid_trunk], -1.0, 1.0
    )))

    right = np.linalg.norm(
        right_hip - right_ankle, axis=1
    )
    left = np.linalg.norm(
        left_hip - left_ankle, axis=1
    )
    return pd.DataFrame({
        "time": data["Time"],
        "lab_trunk_inclination_degrees": trunk_inclination,
        "lab_hip_midpoint_y_m": hip_midpoint[:, 1] / 1000.0,
        "lab_ankle_midpoint_y_m": ankle_midpoint[:, 1] / 1000.0,
        "lab_hip_to_ankle_length_m": np.mean(np.column_stack((right, left)), axis=1) / 1000.0,
    })


def _interpolate_without_extrapolation(target_times, source, column):
    """Resample a laboratory column only within its observed finite endpoint range.

    Args:
        target_times (array-like): Desired laboratory timestamps.
        source (pandas.DataFrame): Source time and measurement columns.
        column (str): Measurement column to interpolate.

    Returns:
        numpy.ndarray: Bounded linear values; outside support or fewer than two source
            rows yields NaN.
    """
    valid = source[["time", column]].dropna().sort_values("time")
    result = np.full(len(target_times), np.nan, dtype=float)
    if len(valid) < 2:
        return result
    target = np.asarray(target_times, dtype=float)
    # Initialize out-of-range samples as NaN; extrapolation would fabricate
    # a laboratory reference beyond the measured signal.
    within = (target >= valid["time"].iloc[0]) & (target <= valid["time"].iloc[-1])
    result[within] = np.interp(target[within], valid["time"], valid[column])
    return result


def extract_lab_biomechanical_data(mot_file, trc_file, output_csv):
    """Extract matched trunk, fixed-anchor depth, and supplementary lumbar data.

    Write primary laboratory trajectories and separately labelled lumbar proxy.

    Args:
        mot_file (str or pathlib.Path): MOT with time, lumbar_extension, and pelvis_ty.
        trc_file (str or pathlib.Path): Matched TRC supplying primary trunk/depth
            geometry.
        output_csv (str or pathlib.Path): Destination laboratory biomechanical CSV.

    Returns:
        tuple[pathlib.Path, dict]: Written CSV and source/construct provenance.

    Raises:
        ValueError: MOT/TRC validation or required biomechanical columns fail.
    """
    data, _ = load_opensim_mot(mot_file)
    missing = set(MOT_REQUIRED_COLUMNS) - set(data.columns)
    if missing:
        raise ValueError(f"OpenSim .mot is missing biomechanical columns: {sorted(missing)}")
    trc_trajectories = lab_biomechanical_trajectories_from_trc(trc_file)
    output = pd.DataFrame({
        "frame": range(len(data)), "time": data["time"],
        "trunk_inclination": _interpolate_without_extrapolation(
            data["time"], trc_trajectories, "lab_trunk_inclination_degrees"
        ),
        # This sign-converted OpenSim coordinate is supplementary lumbar flexion,
        # not the matched global trunk inclination used for primary validity.
        "lumbar_flexion": -data["lumbar_extension"],
        "pelvis_ty": data["pelvis_ty"],
        "lab_hip_midpoint_y_m": _interpolate_without_extrapolation(
            data["time"], trc_trajectories, "lab_hip_midpoint_y_m"
        ),
        "lab_ankle_midpoint_y_m": _interpolate_without_extrapolation(
            data["time"], trc_trajectories, "lab_ankle_midpoint_y_m"
        ),
        "lab_hip_to_ankle_length_m": _interpolate_without_extrapolation(
            data["time"], trc_trajectories, "lab_hip_to_ankle_length_m"
        ),
    })
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    return output_path, {
        "lab_trunk_source": "TRC shoulder-midpoint to bilateral-HJC-midpoint inclination relative to global vertical",
        "lab_lumbar_source": "OpenSim -lumbar_extension; supplementary only, not primary trunk inclination",
        "laboratory_depth_reference": "TRC bilateral HJC displacement from a fixed bilateral-ankle upright anchor",
    }
