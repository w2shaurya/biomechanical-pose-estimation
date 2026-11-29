"""Extract smartphone squat kinematics without laboratory-validation inputs.

Run from the repository root, for example::

    python -m src.smartphone_experiments.run_smartphone_extraction \
        --input-dir '<video-root>' --participants participant1 participant2

The full frame timeline is retained. Repetition filtering affects only the
separate analysis-ready CSV, never the source video or raw landmark CSV.


Pipeline role:
    Original-smartphone entry point: condition-named MOV recordings pass through
    the shared extraction, one landmark-smoothing stage, and scaled geometry.
    Full-frame kinematics, accepted-repetition rows, candidate decisions, and
    metadata are written per trial; batch manifests retain failures and skips.
    No mocap files or laboratory scoring windows enter this workflow.

Notes:
    Segmentation v3 and all settings are locked for the final N=21 study.
    The 30-degree minimum is an operational excursion screen, not a clinical
    squat-depth criterion or an empirically optimal cutoff. Standard upright
    plateaus last 0.20 seconds; only the first candidate can use the stricter,
    review-flagged short pre-descent anchor. No later baseline is borrowed.
    Researcher-reviewed out-of-plane motion, baggy clothing, and low-contrast
    landmark jitter can produce false rejections; the decisions remain intact.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from src.shared.calculate_biomechanical_angles import calculate_biomechanical_angles
from src.shared.calculate_knee_angle import calculate_knee_angles
from src.shared.media_pipe_extraction import extract_mediapipe_landmarks
from src.shared.smooth_landmarks import smooth_landmarks


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = REPOSITORY_ROOT / "outputs" / "raw_smartphone_kinematics"
SEGMENTATION_VERSION = 3
PARTICIPANT_RE = re.compile(r"participant[1-9][0-9]*", re.IGNORECASE)
OUTPUT_FILES = (
    "mediapipe_landmarks.csv",
    "mediapipe_landmarks_smoothed.csv",
    "mediapipe_knee_angles.csv",
    "mediapipe_biomechanical_angles.csv",
    "kinematics.csv",
    "repetition_kinematics.csv",
    "repetitions.json",
    "metadata.json",
)

# Candidate thresholds are recorded in metadata and should be reviewed against
# the pilot videos before any repeatability or robustness statistics are made.
# Lock note (supersedes the historical pilot-review comment above): these
# operational settings are frozen for the final N=21 analysis.
SEGMENTATION = {
    "peak_prominence_degrees": 20.0,
    "peak_separation_seconds": 0.75,
    # Require sustained upright support rather than a single apparently
    # extended frame, because depth needs an observed pre-descent reference.
    "upright_plateau_seconds": 0.20,
    "short_pre_plateau_seconds": 0.10,
    "short_pre_plateau_max_knee_range_degrees": 5.0,
    "short_pre_plateau_max_hip_range_body_heights": 0.005,
    "short_pre_plateau_max_ankle_range_body_heights": 0.01,
    "pre_plateau_extension_tolerance_degrees": 5.0,
    "return_extension_tolerance_degrees": 7.0,
    # Screen out small flexion events under the locked protocol; this is not
    # a clinical cutoff. Foreshortening or landmark error can reject real squats.
    "minimum_knee_excursion_degrees": 30.0,
    "minimum_normalized_hip_descent": 0.10,
    "minimum_duration_seconds": 0.50,
    "maximum_duration_seconds": 15.0,
    "minimum_valid_fraction": 0.80,
    "maximum_missing_gap_seconds": 0.25,
    "maximum_ankle_drift_body_heights": 0.15,
    "maximum_plateau_hip_range_body_heights": 0.05,
    "maximum_plateau_ankle_range_body_heights": 0.05,
    "maximum_return_hip_difference_body_heights": 0.08,
    "maximum_hip_peak_offset_seconds": 1.0,
}


def parse_condition(stem: str) -> dict | None:
    """Return protocol metadata for a condition-named recording.

    Assign the recording to its protocol geometry and perturbation.

    Args:
        stem (str): Case-insensitive filename stem, such as Base1 or Distance2.

    Returns:
        dict or None: Condition metadata; None identifies an unsupported filename.
    """
    name = stem.lower()
    base = re.fullmatch(r"base([1-6])", name)
    if base:
        number = int(base.group(1))
        straight = number <= 3
        return {
            "condition": "baseline",
            "baseline_group": "straight_on" if straight else "45_degree",
            "camera_angle_degrees": 0 if straight else 45,
            "repeat": number if straight else number - 3,
            "camera_height_m": 1.0 if straight else 1.25,
            "camera_distance_m": 2.0,
            "lighting": "standard",
            "clothing": "fitted",
        }

    named = {
        "lighting1": ("lighting", 0, 1.0, 2.0, "dim", "fitted"),
        "lighting2": ("lighting", 0, 1.0, 2.0, "dimmer", "fitted"),
        "height1": ("height", 0, 0.65, 2.0, "standard", "fitted"),
        "height2": ("height", 0, 1.5, 2.0, "standard", "fitted"),
        "distance1": ("distance", 45, 1.25, 1.5, "standard", "fitted"),
        "distance2": ("distance", 45, 1.25, 3.5, "standard", "fitted"),
        "baggy": ("clothing", 0, 1.0, 2.0, "standard", "baggy"),
    }
    if name not in named:
        return None
    condition, angle, height, distance, lighting, clothing = named[name]
    return {
        "condition": condition,
        "baseline_group": "straight_on" if angle == 0 else "45_degree",
        "camera_angle_degrees": angle,
        "repeat": None,
        "camera_height_m": height,
        "camera_distance_m": distance,
        "lighting": lighting,
        "clothing": clothing,
    }


def discover_participants(input_dir: str | Path, selected: list[str] | None = None) -> list[Path]:
    """Resolve one participant folder or selected children of a drive root.

    Restrict discovery to explicit participant directories before processing.

    Args:
        input_dir (str or pathlib.Path): Absolute participant folder or parent/drive
            root.
        selected (list[str] or None): Requested unique participant names; None discovers
            all.

    Returns:
        list[pathlib.Path]: Selected folders in requested or numeric participant order.

    Raises:
        OSError: The directory is absent, inaccessible, or not a directory.
        ValueError: Input is relative, names are malformed/duplicated, or filters
            conflict.
    """
    raw = os.fspath(input_dir)
    if not os.path.isabs(raw):
        raise ValueError(f"Input directory must be an absolute path: {raw}")
    if not os.path.exists(raw):
        raise FileNotFoundError(f"Input directory does not exist: {raw}")
    root = Path(raw)
    if not root.is_dir():
        raise NotADirectoryError(f"Input is not a directory: {root}")

    wanted = None
    if selected is not None:
        wanted = [name.lower() for name in selected]
        if not wanted or any(PARTICIPANT_RE.fullmatch(name) is None for name in wanted):
            raise ValueError("--participants requires names such as participant1 participant2")
        if len(set(wanted)) != len(wanted):
            raise ValueError("--participants contains a duplicate name")

    if PARTICIPANT_RE.fullmatch(root.name):
        if wanted is not None and wanted != [root.name.lower()]:
            raise ValueError(f"Input folder {root.name} does not match --participants")
        return [root]

    children = {
        child.name.lower(): child
        for child in root.iterdir()
        if child.is_dir() and PARTICIPANT_RE.fullmatch(child.name)
    }
    if wanted is not None:
        missing = [name for name in wanted if name not in children]
        if missing:
            raise FileNotFoundError(f"Requested participant folders not found: {', '.join(missing)}")
        return [children[name] for name in wanted]
    if not children:
        raise FileNotFoundError(f"No participant folders found in {root}")
    return sorted(children.values(), key=lambda path: int(path.name.lower().removeprefix("participant")))


def _true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive runs of true values in a frame-aligned mask.

    Locate uninterrupted upright support without joining separate runs.

    Args:
        mask (numpy.ndarray): Boolean validity or upright mask on the full frame
            timeline.

    Returns:
        list[tuple[int, int]]: Inclusive start/end positions for each true run.
    """
    changes = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1) - 1))


def _number(value: float) -> float | None:
    """Convert a diagnostic scalar into strict-JSON-compatible form.

    Args:
        value (float): Computed diagnostic value.

    Returns:
        float or None: Finite scalar, or None for a non-finite value.
    """
    return float(value) if np.isfinite(value) else None


def _candidate_peaks(flexion: np.ndarray, valid: np.ndarray, times: np.ndarray) -> list[dict]:
    """Find peaks without filling missing measurements or smoothing angles.

    Propose flexion peaks while retaining original timestamps and indices.

    Args:
        flexion (numpy.ndarray): Mean bilateral knee flexion in degrees, with NaNs
            retained.
        valid (numpy.ndarray): Frame-aligned complete-kinematics mask.
        times (numpy.ndarray): Original strictly increasing video timestamps in seconds.

    Returns:
        list[dict]: Time-ordered candidate indices, block bounds, and prominences.
    """
    config = SEGMENTATION
    finite_positions = np.flatnonzero(valid)
    if not len(finite_positions):
        return []
    groups = np.split(
        finite_positions,
        np.flatnonzero(np.diff(times[finite_positions]) > config["maximum_missing_gap_seconds"]) + 1,
    )
    candidates = []
    for positions in groups:
        if len(positions) < 3:
            continue
        peaks, properties = find_peaks(
            flexion[positions], prominence=config["peak_prominence_degrees"]
        )
        for local_peak, prominence in zip(peaks, properties["prominences"]):
            candidates.append({
                "index": int(positions[local_peak]),
                "block_start": int(positions[0]),
                "block_end": int(positions[-1]),
                "prominence_degrees": float(prominence),
            })
    # Enforce separation in real time, not in compressed finite-sample indices.
    selected = []
    for candidate in sorted(candidates, key=lambda item: item["prominence_degrees"], reverse=True):
        if all(
            abs(times[candidate["index"]] - times[other["index"]])
            >= config["peak_separation_seconds"]
            for other in selected
        ):
            selected.append(candidate)
    return sorted(selected, key=lambda item: item["index"])


def _plateau(
    mask: np.ndarray,
    hip_y: np.ndarray,
    ankle_x: np.ndarray,
    ankle_y: np.ndarray,
    min_frames: int,
    scale: float | None = None,
    latest: bool = False,
) -> tuple[int, int] | None:
    """Select a sustained upright run with steady hips and ankles.

    Search sustained upright subwindows with bounded hip and ankle movement.

    Args:
        mask (numpy.ndarray): Valid frames meeting the local knee-extension condition.
        hip_y (numpy.ndarray): Bilateral hip midpoint image y in pixels.
        ankle_x (numpy.ndarray): Bilateral ankle midpoint image x in pixels.
        ankle_y (numpy.ndarray): Bilateral ankle midpoint image y in pixels.
        min_frames (int): Minimum contiguous frame count for the locked plateau
            duration.
        scale (float or None): Positive upright hip-to-ankle separation; None estimates
            locally.
        latest (bool): Prefer the latest qualifying window when True.

    Returns:
        tuple[int, int] or None: Inclusive plateau positions, or no supported anchor.
    """
    runs = _true_runs(mask)
    if latest:
        runs.reverse()
    for run_start, run_end in runs:
        if run_end - run_start + 1 < min_frames:
            continue
        starts = range(run_start, run_end - min_frames + 2)
        if latest:
            starts = reversed(starts)
        # A run may contain the start of descent or the end of ascent. Search
        # fixed-duration subwindows so those moving tails do not erase a real
        # stable plateau in the same run.
        for start in starts:
            end = start + min_frames - 1
            local_scale = scale
            if local_scale is None:
                local_scale = float(np.median(ankle_y[start : end + 1] - hip_y[start : end + 1]))
            if not np.isfinite(local_scale) or local_scale <= 0:
                continue
            hip_range = np.ptp(hip_y[start : end + 1])
            ankle_range = np.hypot(
                np.ptp(ankle_x[start : end + 1]), np.ptp(ankle_y[start : end + 1])
            )
            if hip_range <= SEGMENTATION["maximum_plateau_hip_range_body_heights"] * local_scale and (
                ankle_range <= SEGMENTATION["maximum_plateau_ankle_range_body_heights"] * local_scale
            ):
                return start, end
    return None


def _short_pre_descent_plateau(
    mask: np.ndarray,
    included: np.ndarray,
    hip_y: np.ndarray,
    ankle_x: np.ndarray,
    ankle_y: np.ndarray,
    fps: float,
) -> tuple[int, int] | None:
    """Find a brief, demonstrably still upright anchor for the first rep.

    Apply the stricter short upright test used only by the first candidate.

    Args:
        mask (numpy.ndarray): Valid locally extended frames before the candidate peak.
        included (numpy.ndarray): Mean included knee angle in degrees.
        hip_y (numpy.ndarray): Bilateral hip midpoint image y in pixels.
        ankle_x (numpy.ndarray): Bilateral ankle midpoint image x in pixels.
        ankle_y (numpy.ndarray): Bilateral ankle midpoint image y in pixels.
        fps (float): Frame rate inferred from the preserved video timestamps.

    Returns:
        tuple[int, int] or None: Latest qualifying inclusive anchor bounds.
    """
    config = SEGMENTATION
    # A shorter first anchor needs at least three frames and tighter joint/
    # position stability so early descent cannot masquerade as standing.
    min_frames = max(3, math.ceil(config["short_pre_plateau_seconds"] * fps - 1e-9))
    for run_start, run_end in reversed(_true_runs(mask)):
        # Prefer the latest stable window, but do not use moving descent frames.
        for start in reversed(range(run_start, run_end - min_frames + 2)):
            end = start + min_frames - 1
            window = slice(start, end + 1)
            scale = float(np.median(ankle_y[window] - hip_y[window]))
            if not np.isfinite(scale) or scale <= 0:
                continue
            knee_range = float(np.ptp(included[window]))
            hip_range = float(np.ptp(hip_y[window])) / scale
            ankle_range = float(np.hypot(
                np.ptp(ankle_x[window]), np.ptp(ankle_y[window])
            )) / scale
            if (
                knee_range <= config["short_pre_plateau_max_knee_range_degrees"]
                and hip_range <= config["short_pre_plateau_max_hip_range_body_heights"]
                and ankle_range <= config["short_pre_plateau_max_ankle_range_body_heights"]
            ):
                return start, end
    return None


def segment_repetitions(trajectory: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Identify complete squat repetitions and add fixed-anchor depth values.

Every input row is retained. Small missing stretches may lie inside a candidate
window for quality assessment, but their values are never interpolated.


    Retain all timeline rows and attach auditable repetition acceptance decisions.

    Args:
        trajectory (pandas.DataFrame): Unique increasing frames/times, detection status,
            bilateral knees, and hip/ankle positions.

    Returns:
        tuple[pandas.DataFrame, dict]: Full timeline with rep/depth fields, plus
            settings, candidates, rejection reasons, counts, and review provenance.

    Raises:
        ValueError: Required fields, timeline ordering, or a usable timestamp interval
            are absent.
    """
    required = {
        "frame", "time", "pose_detected", "right_knee_angle", "left_knee_angle",
        "midpoint_hip_y_px", "midpoint_ankle_y_px", "midpoint_ankle_x_px",
    }
    missing = required - set(trajectory.columns)
    if missing:
        raise ValueError(f"Kinematics missing columns: {sorted(missing)}")
    table = trajectory.copy().reset_index(drop=True)
    if table.empty:
        raise ValueError("Cannot segment an empty trajectory")
    if not table["frame"].is_monotonic_increasing or table["frame"].duplicated().any():
        raise ValueError("Frames must be unique and increasing")
    times = table["time"].to_numpy(dtype=float)
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("Video times must be finite and strictly increasing")
    fps = 1.0 / np.median(np.diff(times)) if len(times) > 1 else float("nan")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("At least two valid video timestamps are required")

    right = table["right_knee_angle"].to_numpy(dtype=float)
    left = table["left_knee_angle"].to_numpy(dtype=float)
    hip_y = table["midpoint_hip_y_px"].to_numpy(dtype=float)
    ankle_y = table["midpoint_ankle_y_px"].to_numpy(dtype=float)
    ankle_x = table["midpoint_ankle_x_px"].to_numpy(dtype=float)
    detected = table["pose_detected"].fillna(False).to_numpy(dtype=bool)
    valid = detected & np.isfinite(right) & np.isfinite(left) & np.isfinite(hip_y)
    valid &= np.isfinite(ankle_y) & np.isfinite(ankle_x)
    included = np.full(len(table), np.nan)
    included[valid] = (right[valid] + left[valid]) / 2.0
    flexion = 180.0 - included
    table["mean_knee_flexion_degrees"] = flexion
    table["squat_depth"] = np.nan
    table["rep_id"] = pd.Series([pd.NA] * len(table), dtype="Int64")
    table["in_repetition"] = False

    min_plateau_frames = max(2, math.ceil(SEGMENTATION["upright_plateau_seconds"] * fps - 1e-9))
    records = []
    candidates = _candidate_peaks(flexion, valid, times)
    for candidate_number, candidate in enumerate(candidates):
        peak = candidate["index"]
        record = {
            "peak_frame": int(table.at[peak, "frame"]),
            "peak_time": float(times[peak]),
            "prominence_degrees": candidate["prominence_degrees"],
            "accepted": False,
            "reasons": [],
        }
        records.append(record)
        # A return after the next peak belongs to another movement. Likewise,
        # the next repetition must anchor to the standing period after this
        # peak rather than silently reusing an earlier baseline.
        previous_peak = candidates[candidate_number - 1]["index"] if candidate_number else None
        next_peak = candidates[candidate_number + 1]["index"] if candidate_number + 1 < len(candidates) else None
        block_start = max(candidate["block_start"], previous_peak + 1) if previous_peak is not None else candidate["block_start"]
        block_end = min(candidate["block_end"], next_peak - 1) if next_peak is not None else candidate["block_end"]
        before = valid & (included >= np.nanpercentile(included[block_start:peak], 90)
                          - SEGMENTATION["pre_plateau_extension_tolerance_degrees"])
        before[:block_start] = False
        before[peak:] = False
        pre = _plateau(before, hip_y, ankle_x, ankle_y, min_plateau_frames, latest=True)
        anchor_method = "standard_pre_descent_plateau"
        # The exception is first-candidate-only; later squats must supply their
        # own standard pre-descent plateau, never a borrowed later upright state.
        if pre is None and candidate_number == 0:
            pre = _short_pre_descent_plateau(
                before, included, hip_y, ankle_x, ankle_y, fps
            )
            if pre is not None:
                anchor_method = "short_pre_descent_plateau"
        if pre is None:
            record["reasons"].append("no_pre_descent_upright_plateau")
            continue
        record["baseline_anchor_method"] = anchor_method
        pre_start, pre_end = pre
        baseline_knee = float(np.median(included[pre_start : pre_end + 1]))
        baseline_hip = float(np.median(hip_y[pre_start : pre_end + 1]))
        baseline_ankle_y = float(np.median(ankle_y[pre_start : pre_end + 1]))
        baseline_ankle_x = float(np.median(ankle_x[pre_start : pre_end + 1]))
        scale = baseline_ankle_y - baseline_hip
        if scale <= 0 or not np.isfinite(scale):
            record["reasons"].append("invalid_depth_baseline")
            continue
        # MediaPipe's estimated standing knee angle can drift between squats,
        # especially in oblique views. The local extension level after the
        # peak is used for the return check, while hip height must still agree
        # with the pre-descent upright anchor.
        return_extension = float(np.nanpercentile(included[peak + 1 : block_end + 1], 90))
        after = valid & (included >= return_extension - SEGMENTATION["return_extension_tolerance_degrees"])
        after &= np.abs(hip_y - baseline_hip) <= (
            SEGMENTATION["maximum_return_hip_difference_body_heights"] * scale
        )
        after[: peak + 1] = False
        after[block_end + 1 :] = False
        post = _plateau(after, hip_y, ankle_x, ankle_y, min_plateau_frames, scale=scale)
        if post is None:
            record["reasons"].append("no_return_to_upright_plateau")
            continue
        start, end = pre_end, post[0]
        window = slice(start, end + 1)
        valid_positions = np.flatnonzero(valid[window]) + start
        coverage = len(valid_positions) / (end - start + 1)
        frame_gaps = np.diff(table["frame"].to_numpy()[valid_positions])
        max_gap = float(max(frame_gaps, default=1) - 1) / fps
        duration = float(times[end] - times[start])
        excursion = baseline_knee - float(np.nanmin(included[window]))
        hip_drop = float(np.nanmax(hip_y[window]) - baseline_hip) / scale
        ankle_drift = float(np.nanmax(np.hypot(
            ankle_x[window] - baseline_ankle_x, ankle_y[window] - baseline_ankle_y
        ))) / scale
        hip_peak = start + int(np.nanargmax(hip_y[window]))
        record.update({
            "start_frame": int(table.at[start, "frame"]),
            "end_frame": int(table.at[end, "frame"]),
            "start_time": float(times[start]),
            "end_time": float(times[end]),
            "baseline_start_frame": int(table.at[pre_start, "frame"]),
            "baseline_end_frame": int(table.at[pre_end, "frame"]),
            "baseline_knee_angle_degrees": baseline_knee,
            "baseline_hip_y_px": baseline_hip,
            "baseline_ankle_y_px": baseline_ankle_y,
            "baseline_ankle_x_px": baseline_ankle_x,
            "baseline_vertical_separation_px": scale,
            "knee_excursion_degrees": excursion,
            "maximum_normalized_hip_descent": hip_drop,
            "duration_seconds": duration,
            "valid_fraction": coverage,
            "maximum_missing_gap_seconds": max_gap,
            "maximum_ankle_drift_body_heights": ankle_drift,
        })
        limits = (
            (excursion < SEGMENTATION["minimum_knee_excursion_degrees"], "insufficient_knee_excursion"),
            (hip_drop < SEGMENTATION["minimum_normalized_hip_descent"], "insufficient_hip_descent"),
            (duration < SEGMENTATION["minimum_duration_seconds"] or
             duration > SEGMENTATION["maximum_duration_seconds"], "duration_out_of_range"),
            (coverage < SEGMENTATION["minimum_valid_fraction"], "insufficient_valid_frames"),
            (max_gap > SEGMENTATION["maximum_missing_gap_seconds"], "missing_gap_too_long"),
            (ankle_drift > SEGMENTATION["maximum_ankle_drift_body_heights"], "ankle_motion"),
            (abs(times[hip_peak] - times[peak]) >
             SEGMENTATION["maximum_hip_peak_offset_seconds"], "hip_knee_peaks_misaligned"),
        )
        record["reasons"].extend(reason for failed, reason in limits if failed)
        record["_start_index"] = start
        record["_end_index"] = end

    # Competing peaks from one movement cannot claim overlapping frame windows.
    accepted = []
    for record in sorted(records, key=lambda item: item["prominence_degrees"], reverse=True):
        if record["reasons"]:
            continue
        start, end = record["_start_index"], record["_end_index"]
        if any(start <= other["_end_index"] and end >= other["_start_index"] for other in accepted):
            record["reasons"].append("overlaps_stronger_candidate")
        else:
            accepted.append(record)
    accepted.sort(key=lambda item: item["_start_index"])
    for rep_id, record in enumerate(accepted, start=1):
        start, end = record["_start_index"], record["_end_index"]
        window = slice(start, end + 1)
        table.loc[start:end, "rep_id"] = rep_id
        table.loc[start:end, "in_repetition"] = True
        # The denominator fixes the measured pre-descent vertical separation;
        # recomputing it as the ankles move would change the depth construct.
        table.loc[start:end, "squat_depth"] = (
            hip_y[window] - record["baseline_hip_y_px"]
        ) / record["baseline_vertical_separation_px"]
        record["rep_id"] = rep_id
        record["accepted"] = True
    for record in records:
        record.pop("_start_index", None)
        record.pop("_end_index", None)

    review_reasons = []
    if len(accepted) != 2:
        review_reasons.append(f"{len(accepted)} of 2 expected repetitions accepted")
    if any(item.get("baseline_anchor_method") == "short_pre_descent_plateau"
           for item in accepted):
        review_reasons.append("first repetition uses a short pre-descent upright anchor")
    summary = {
        "segmentation_version": SEGMENTATION_VERSION,
        "expected_repetitions": 2,
        "accepted_repetitions": len(accepted),
        "review_required": bool(review_reasons),
        "review_reasons": review_reasons,
        "candidate_count": len(records),
        "segmentation_settings": SEGMENTATION,
        "candidates": records,
    }
    return table, summary


def build_trajectory(smoothed_csv: Path, knee_csv: Path, biomechanical_csv: Path) -> pd.DataFrame:
    """Join shared outputs by their preserved frame timeline.

    Join the shared geometry outputs only when their timelines agree.

    Args:
        smoothed_csv (pathlib.Path): Smoothed landmark table supplying ankle x and image
            width.
        knee_csv (pathlib.Path): Frame-aligned bilateral included-knee-angle table.
        biomechanical_csv (pathlib.Path): Hip/trunk and image-height trajectories.

    Returns:
        pandas.DataFrame: Complete smartphone kinematic timeline before segmentation.

    Raises:
        ValueError: Source frame arrays or timestamps disagree.
    """
    landmarks = pd.read_csv(smoothed_csv)
    knees = pd.read_csv(knee_csv)
    biomechanics = pd.read_csv(biomechanical_csv)
    for other in (knees, biomechanics):
        if not np.array_equal(landmarks["frame"].to_numpy(), other["frame"].to_numpy()):
            raise ValueError("Shared extraction outputs have different frame timelines")
        if not np.allclose(landmarks["time"], other["time"], atol=1e-9, rtol=0):
            raise ValueError("Shared extraction outputs have different video times")
    trajectory = knees[[
        "frame", "time", "pose_detected", "right_knee_angle", "left_knee_angle"
    ]].copy()
    for column in (
        "right_hip_angle", "left_hip_angle", "trunk_inclination",
        "midpoint_hip_y_px", "midpoint_ankle_y_px",
    ):
        trajectory[column] = biomechanics[column].to_numpy()
    trajectory["midpoint_ankle_x_px"] = (
        (landmarks["LEFT_ANKLE_x"] + landmarks["RIGHT_ANKLE_x"])
        * landmarks["image_width"] / 2.0
    )
    return trajectory


def _write_json(path: Path, payload: dict) -> None:
    """Serialize decisions and metadata without emitting non-finite JSON numbers.

    Args:
        path (pathlib.Path): Destination JSON file.
        payload (dict): Metadata or manifest with undefined numbers represented as None.

    Returns:
        None. Writes the payload to path.

    Raises:
        ValueError: Payload contains NaN or infinity.
    """
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def process_video(video: Path, participant: str, output_root: Path) -> dict:
    """Produce one self-contained, source-preserving extraction folder.

    Create a source-preserving extraction folder or report why it is skipped.

    Args:
        video (pathlib.Path): One condition-named smartphone video.
        participant (str): Participant identifier used for output grouping.
        output_root (pathlib.Path): Root for per-participant extraction artifacts.

    Returns:
        dict: Completion/skip/failure record with accepted count and review status when
            available.

    Raises:
        OSError: Input or output operations fail.
        ValueError: Shared extraction or trajectory validation fails.
    """
    condition = parse_condition(video.stem)
    if condition is None:
        return {"video": video.name, "status": "skipped", "reason": "unknown_condition_filename"}
    output = output_root / participant / video.stem
    if output.exists():
        if all((output / name).is_file() for name in OUTPUT_FILES):
            return {"video": video.name, "status": "skipped", "reason": "completed_output_exists"}
        return {"video": video.name, "status": "failed", "reason": "incomplete_output_exists"}

    output.mkdir(parents=True, exist_ok=False)
    raw = output / "mediapipe_landmarks.csv"
    smoothed = output / "mediapipe_landmarks_smoothed.csv"
    knees = output / "mediapipe_knee_angles.csv"
    biomechanics = output / "mediapipe_biomechanical_angles.csv"
    extract_mediapipe_landmarks(video, raw)
    smooth_landmarks(raw, smoothed, window=11, polyorder=2)
    calculate_knee_angles(smoothed, knees)
    calculate_biomechanical_angles(smoothed, biomechanics)
    trajectory = build_trajectory(smoothed, knees, biomechanics)
    trajectory, repetitions = segment_repetitions(trajectory)
    trajectory.to_csv(output / "kinematics.csv", index=False)
    trajectory.loc[trajectory["in_repetition"]].to_csv(
        output / "repetition_kinematics.csv", index=False
    )
    _write_json(output / "repetitions.json", repetitions)
    raw_table = pd.read_csv(raw, usecols=["frame", "time", "image_width", "image_height", "pose_detected"])
    fps = 1.0 / float(np.median(np.diff(raw_table["time"])))
    metadata = {
        "participant": participant,
        "source_video": str(video.absolute()),
        "video_filename": video.name,
        "condition_metadata": condition,
        "frame_count": len(raw_table),
        "pose_detected_frame_count": int(raw_table["pose_detected"].sum()),
        "fps_nominal": fps,
        "decoded_image_width": int(raw_table.at[0, "image_width"]),
        "decoded_image_height": int(raw_table.at[0, "image_height"]),
        "accepted_repetitions": repetitions["accepted_repetitions"],
        "review_required": repetitions["review_required"],
        "review_reasons": repetitions["review_reasons"],
        "segmentation_version": SEGMENTATION_VERSION,
        "depth_definition": "(hip_y - pre_descent_hip_y) / (pre_descent_ankle_y - pre_descent_hip_y)",
        "segmentation_settings": SEGMENTATION,
    }
    # Written last: a complete folder is recognizable by all expected files.
    _write_json(output / "metadata.json", metadata)
    return {
        "video": video.name,
        "status": "completed",
        "output": str(output),
        "accepted_repetitions": repetitions["accepted_repetitions"],
        "review_required": repetitions["review_required"],
    }


def run_batch(input_dir: str | Path, participants: list[str] | None = None) -> dict:
    """Run named MOV files and record every skip or failure per participant.

    Process selected folders and record errors without silently losing recordings.

    Args:
        input_dir (str or pathlib.Path): Absolute participant directory or parent root.
        participants (list[str] or None): Explicit participant filter, or all discovered
            folders.

    Returns:
        dict: Participant manifests containing every recording outcome.

    Raises:
        OSError: Participant discovery or manifest writing fails.
        ValueError: Participant selection is invalid.
    """
    participant_dirs = discover_participants(input_dir, participants)
    manifest = {"input_dir": str(Path(input_dir).absolute()), "participants": {}}
    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    for directory in participant_dirs:
        name = directory.name.lower()
        videos = sorted(
            (item for item in directory.iterdir() if item.is_file() and item.suffix.lower() == ".mov"),
            key=lambda item: item.name.lower(),
        )
        entries = []
        for video in videos:
            try:
                entry = process_video(video, name, DEFAULT_OUTPUT_ROOT)
            except Exception as exc:
                entry = {
                    "video": video.name,
                    "status": "failed",
                    "reason": str(exc),
                    "traceback": traceback.format_exc(),
                }
            entries.append(entry)
            print(f"{name}/{video.name}: {entry['status']}" +
                  (f" ({entry['reason']})" if "reason" in entry else ""))
        participant_root = DEFAULT_OUTPUT_ROOT / name
        participant_root.mkdir(parents=True, exist_ok=True)
        participant_manifest = {
            "participant": name,
            "source_directory": str(directory.absolute()),
            "recordings": entries,
        }
        manifest["participants"][name] = participant_manifest
        _write_json(participant_root / f"batch_manifest_{run_stamp}.json", participant_manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    """Run the extraction CLI and report any recorded processing failure.

    Args:
        argv (list[str] or None): CLI arguments; None reads the process command line.

    Returns:
        int: Zero if no recording failed, otherwise one.

    Raises:
        SystemExit: Argument parsing or input discovery rejects the invocation.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="Absolute participant folder or drive root")
    parser.add_argument("--participants", nargs="+", metavar="PARTICIPANT",
                        help="Only process these participant folders, e.g. participant1 participant2")
    args = parser.parse_args(argv)
    try:
        manifest = run_batch(args.input_dir, args.participants)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    failures = sum(
        entry["status"] == "failed"
        for group in manifest["participants"].values()
        for entry in group["recordings"]
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
