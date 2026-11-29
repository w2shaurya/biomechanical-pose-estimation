"""Shared, source-preserving statistics for the smartphone squat experiment.

Pipeline role:
    Shared statistical layer between segmentation-v3 CSV/JSON files and the
    repeatability/robustness reports. Loads accepted repetitions with explicit
    missing/review records; normalizes within contiguous finite spans to 101
    phase points; supplies baseline distributions, errors, raw peaks, CMC,
    and cohort-ready absolute-agreement ICC. Laboratory data are not used.

Notes:
    Peak-anchored phase is primary and uniform time is sensitivity analysis.
    Baseline SD is descriptive, not a pass/fail tolerance. Null statistics
    retain undefined cases rather than manufacturing agreement. Writes reject
    differing prior JSON; final study processing and inclusion rules are locked.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from src.smartphone_experiments.run_smartphone_extraction import parse_condition


DEFAULT_STATISTICAL_ROOT = Path(__file__).resolve().parents[2] / "outputs" / "statistical_analysis"


# These geometries have different acquisition protocols; pooling them
# would conflate viewpoint with within-condition repeatability.
BASELINE_GROUPS = {
    "straight_on": ("Base1", "Base2", "Base3"),
    "45_degree": ("Base4", "Base5", "Base6"),
}
PERTURBATIONS = (
    "Lighting1", "Lighting2", "Height1", "Height2", "Baggy",
    "Distance1", "Distance2",
)
ALL_TRIALS = tuple(name for group in BASELINE_GROUPS.values() for name in group) + PERTURBATIONS
MEASUREMENTS = {
    "right_knee": ("right_knee_angle", "degrees", "knee_flexion"),
    "left_knee": ("left_knee_angle", "degrees", "knee_flexion"),
    "right_hip": ("right_hip_angle", "degrees", "maximum"),
    "left_hip": ("left_hip_angle", "degrees", "maximum"),
    "trunk_inclination": ("trunk_inclination", "degrees", "maximum"),
    "squat_depth": ("squat_depth", "normalized_length_ratio", "maximum"),
}
PHASE_GRID = np.linspace(0.0, 100.0, 101)
METHODS = ("peak_anchored", "uniform_time")
MIN_COMPARISON_POINTS = 80


def finite_number(value: float) -> float | None:
    """Keep strict JSON free of NaN and infinity.

    Represent unavailable numerical results as JSON null through None.

    Args:
        value (float): Numerical result to check.

    Returns:
        float or None: Finite scalar or None for NaN/infinity.
    """
    return float(value) if np.isfinite(value) else None


def mean_sd(values: list[float]) -> dict:
    """Describe available independent repetition summaries, including small n.

    Summarize finite repetition values with sample SD only when supported.

    Args:
        values (list[float]): Repetition-level values, possibly None or non-finite.

    Returns:
        dict: Finite count, arithmetic mean, and ddof=1 SD; unavailable fields are None.
    """
    finite = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    return {
        "count": int(len(finite)),
        "mean": finite_number(np.mean(finite)) if len(finite) else None,
        "sd": finite_number(np.std(finite, ddof=1)) if len(finite) >= 2 else None,
    }


def write_new_json(path: Path, payload: dict) -> str:
    """Never overwrite prior results; identical reruns are harmless.

    Preserve prior analytical output and enforce finite-number JSON.

    Args:
        path (pathlib.Path): Destination participant JSON file.
        payload (dict): Report with undefined scalars represented by None.

    Returns:
        str: 'written' for a new file or 'unchanged' for identical content.

    Raises:
        FileExistsError: A destination already contains differing content.
        ValueError: Serialization encounters a non-finite number.
    """
    serialized = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") == serialized:
            return "unchanged"
        raise FileExistsError(f"Existing analysis output differs: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialized, encoding="utf-8")
    return "written"


def participant_names(input_root: Path, selected: list[str] | None) -> list[str]:
    """Resolve participant folders and report requested names that are absent.

    Resolve selected participant folders without inventing missing participants.

    Args:
        input_root (pathlib.Path): Root containing participant directories.
        selected (list[str] or None): Requested names, or all available names when
            falsey.

    Returns:
        list[str]: Requested names or sorted discovered names.

    Raises:
        FileNotFoundError: Root, requested folders, or any available participants are
            absent.
    """
    if not input_root.is_dir():
        raise FileNotFoundError(f"Input root does not exist: {input_root}")
    available = {path.name for path in input_root.glob("participant*") if path.is_dir()}
    names = selected or sorted(available)
    missing = sorted(set(names) - available)
    if missing:
        raise FileNotFoundError(f"Missing participant folders: {', '.join(missing)}")
    if not names:
        raise FileNotFoundError(f"No participant folders in {input_root}")
    return names


def load_trial(participant_root: Path, stem: str) -> dict:
    """Load accepted reps and preserve an explicit failure record for missing data.

    Cross-check saved decisions, metadata, and accepted-row timelines.

    Args:
        participant_root (pathlib.Path): One participant directory under the versioned
            input root.
        stem (str): Known protocol condition name from ALL_TRIALS.

    Returns:
        dict: Trial identity, accepted repetition tables/candidates, status, and review
            provenance; missing/invalid data produce explicit flagged records.
    """
    folder = participant_root / stem
    expected_group = parse_condition(stem)["baseline_group"]
    trial = {
        "name": stem,
        "baseline_group": expected_group,
        "repetitions": [],
        "expected_repetitions": 2,
        "review_flag": False,
        "review_reason": None,
        "status": "available",
    }
    if not folder.is_dir():
        trial.update(status="missing", review_flag=True,
                     review_reason=f"{stem} condition folder is missing")
        return trial
    required_files = ("repetition_kinematics.csv", "repetitions.json", "metadata.json")
    absent = [name for name in required_files if not (folder / name).is_file()]
    if absent:
        trial.update(status="incomplete_files", review_flag=True,
                     review_reason=f"{stem} is missing {', '.join(absent)}")
        return trial
    try:
        summary = json.loads((folder / "repetitions.json").read_text(encoding="utf-8"))
        metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        table = pd.read_csv(folder / "repetition_kinematics.csv")
        required_columns = {"frame", "time", "pose_detected", "rep_id", "in_repetition"}
        required_columns.update(item[0] for item in MEASUREMENTS.values())
        missing_columns = required_columns - set(table.columns)
        if missing_columns:
            raise ValueError(f"missing columns {sorted(missing_columns)}")
        if metadata.get("participant") != participant_root.name:
            raise ValueError("metadata participant mismatch")
        if metadata.get("condition_metadata", {}).get("baseline_group") != expected_group:
            raise ValueError("baseline geometry mismatch")
        if not table.empty and (table["frame"].duplicated().any()
                                or not table["frame"].is_monotonic_increasing):
            raise ValueError("frames must be unique and increasing")
        accepted = [item for item in summary["candidates"] if item["accepted"]]
        if len(accepted) != summary["accepted_repetitions"]:
            raise ValueError("accepted candidate count mismatch")
        if int(metadata["accepted_repetitions"]) != len(accepted):
            raise ValueError("metadata repetition count mismatch")
        if bool(metadata["review_required"]) != bool(summary["review_required"]):
            raise ValueError("review flag mismatch")
        candidate_ids = {int(item["rep_id"]) for item in accepted}
        table_ids = set(table["rep_id"].dropna().astype(int))
        if candidate_ids != table_ids:
            raise ValueError("repetition IDs differ from decisions")
        for candidate in sorted(accepted, key=lambda item: item["rep_id"]):
            rows = table.loc[table["rep_id"] == candidate["rep_id"]].copy()
            times = rows["time"].to_numpy(dtype=float)
            if (rows.empty or not np.all(np.isfinite(times))
                    or np.any(np.diff(times) <= 0)
                    or int(rows.iloc[0]["frame"]) != candidate["start_frame"]
                    or int(rows.iloc[-1]["frame"]) != candidate["end_frame"]
                    or not rows["in_repetition"].all()):
                raise ValueError(f"invalid timeline for repetition {candidate['rep_id']}")
            trial["repetitions"].append({
                "id": int(candidate["rep_id"]), "candidate": candidate, "table": rows,
            })
        trial["expected_repetitions"] = int(summary.get("expected_repetitions", 2))
        reasons = list(summary.get("review_reasons", []))
        if len(accepted) != trial["expected_repetitions"] and not reasons:
            reasons.append(f"{stem}: {len(accepted)} of {trial['expected_repetitions']} reps accepted")
        if summary["review_required"] and not reasons:
            reasons.append(f"{stem} extraction requires review")
        trial["review_flag"] = bool(reasons)
        trial["review_reason"] = "; ".join(reasons) if reasons else None
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        trial.update(status="invalid", repetitions=[], review_flag=True,
                     review_reason=f"{stem} cannot be analyzed: {exc}")
    return trial


def load_participant(input_root: Path, participant: str) -> dict[str, dict]:
    """Load all expected baseline and perturbation conditions explicitly.

    Args:
        input_root (pathlib.Path): Versioned segmentation root.
        participant (str): Participant directory name.

    Returns:
        dict[str, dict]: Every protocol trial mapped to a loaded or flagged missing
            record.
    """
    return {stem: load_trial(input_root / participant, stem) for stem in ALL_TRIALS}


def _source_phase(repetition: dict, method: str) -> np.ndarray | None:
    """Map a repetition timeline onto the selected percent-cycle convention.

    Args:
        repetition (dict): Loaded repetition table and candidate peak-frame decision.
        method (str): 'peak_anchored' or 'uniform_time'.

    Returns:
        numpy.ndarray or None: Original rows in percent phase, or None if timing/peak
            support is insufficient.

    Raises:
        ValueError: Phase method is unsupported.
    """
    rows = repetition["table"]
    times = rows["time"].to_numpy(dtype=float)
    if len(times) < 2 or times[-1] <= times[0]:
        return None
    if method == "uniform_time":
        return 100.0 * (times - times[0]) / (times[-1] - times[0])
    if method != "peak_anchored":
        raise ValueError(f"Unknown phase method: {method}")
    peak_rows = np.flatnonzero(
        rows["frame"].to_numpy(dtype=int) == repetition["candidate"]["peak_frame"]
    )
    if len(peak_rows) != 1:
        return None
    peak = int(peak_rows[0])
    if peak == 0 or peak == len(times) - 1:
        return None
    phase = np.empty(len(times), dtype=float)
    phase[:peak + 1] = 50.0 * (times[:peak + 1] - times[0]) / (times[peak] - times[0])
    phase[peak:] = 50.0 + 50.0 * (times[peak:] - times[peak]) / (times[-1] - times[peak])
    return phase


def normalize_repetition(repetition: dict, measurement: str, method: str) -> np.ndarray:
    """Resample within contiguous valid runs; never bridge a missing frame.

    Interpolate only measured contiguous spans onto the fixed phase grid.

    Args:
        repetition (dict): Loaded accepted repetition with original frame/time and
            detection fields.
        measurement (str): Registered knee, hip, trunk, or depth measurement key.
        method (str): Primary 'peak_anchored' or sensitivity 'uniform_time' convention.

    Returns:
        numpy.ndarray: 101 values in source units; unsupported phase locations remain
            NaN.
    """
    rows = repetition["table"]
    phase = _source_phase(repetition, method)
    result = np.full(len(PHASE_GRID), np.nan, dtype=float)
    if phase is None:
        return result
    column = MEASUREMENTS[measurement][0]
    values = rows[column].to_numpy(dtype=float)
    frames = rows["frame"].to_numpy(dtype=int)
    detected = rows["pose_detected"].fillna(False).to_numpy(dtype=bool)
    valid = detected & np.isfinite(values)
    positions = np.flatnonzero(valid)
    if not len(positions):
        return result
    # Break at both invalid rows and missing frame IDs; either represents
    # unsupported motion that interpolation must not bridge.
    breaks = np.flatnonzero(np.diff(positions) != 1)
    breaks = np.union1d(breaks, np.flatnonzero(np.diff(frames[positions]) != 1))
    for run in np.split(positions, breaks + 1):
        if len(run) == 1:
            matching = np.isclose(PHASE_GRID, phase[run[0]], atol=1e-8, rtol=0)
            result[matching] = values[run[0]]
            continue
        x, y = phase[run], values[run]
        target = (PHASE_GRID >= x[0] - 1e-9) & (PHASE_GRID <= x[-1] + 1e-9)
        result[target] = PchipInterpolator(x, y, extrapolate=False)(
            np.clip(PHASE_GRID[target], x[0], x[-1])
        )
    return result


def baseline_repetitions(trials: dict[str, dict], group: str) -> list[tuple[str, dict]]:
    """Collect accepted repetitions from one geometry without mixing references.

    Args:
        trials (dict[str, dict]): All loaded trials for one participant.
        group (str): 'straight_on' or '45_degree'.

    Returns:
        list[tuple[str, dict]]: Baseline trial names paired with their accepted
            repetitions.
    """
    return [
        (stem, rep)
        for stem in BASELINE_GROUPS[group]
        for rep in trials[stem]["repetitions"]
    ]


def waveform_distribution(waveforms: list[np.ndarray]) -> dict:
    """Pointwise sample distribution over all available baseline repetitions.

    Calculate available-case baseline statistics independently at each phase.

    Args:
        waveforms (list[numpy.ndarray]): Normalized 101-point repetitions from one
            geometry.

    Returns:
        dict: Arrays of pointwise mean, sample SD, and finite repetition count.
    """
    matrix = np.asarray(waveforms, dtype=float).reshape(-1, len(PHASE_GRID))
    counts = np.sum(np.isfinite(matrix), axis=0)
    means = np.full(len(PHASE_GRID), np.nan)
    sds = np.full(len(PHASE_GRID), np.nan)
    for point in range(len(PHASE_GRID)):
        values = matrix[np.isfinite(matrix[:, point]), point]
        if len(values):
            means[point] = np.mean(values)
        # Sample SD requires independent repeated observations; one value
        # supports a mean but cannot justify a zero-width variability band.
        if len(values) >= 2:
            sds[point] = np.std(values, ddof=1)
    return {"mean": means, "sd": sds, "count": counts}


def waveform_error(wave: np.ndarray, reference: np.ndarray,
                   band_sd: np.ndarray | None = None) -> dict:
    """Compare one rep with a reference at matched valid cycle points.

    Quantify deviation using only matched finite phase points.

    Args:
        wave (numpy.ndarray): One normalized repetition in measurement units.
        reference (numpy.ndarray): Matched baseline mean on the same 101-point grid.
        band_sd (numpy.ndarray or None): Descriptive baseline sample SD at each point.

    Returns:
        dict: Matched counts, MAE/RMSE, and optional outside-SD fraction; statistics
            stay None below the locked 80-point support threshold.
    """
    valid = np.isfinite(wave) & np.isfinite(reference)
    count = int(np.sum(valid))
    result = {"phase_point_count": count, "MAE": None, "RMSE": None,
              "outside_baseline_sd_fraction": None, "band_point_count": 0}
    # The locked 80-point rule prevents a small surviving fragment from
    # representing agreement over an entire 101-point squat cycle.
    if count < MIN_COMPARISON_POINTS:
        return result
    differences = wave[valid] - reference[valid]
    result["MAE"] = float(np.mean(np.abs(differences)))
    result["RMSE"] = float(np.sqrt(np.mean(differences ** 2)))
    if band_sd is not None:
        band_valid = valid & np.isfinite(band_sd)
        result["band_point_count"] = int(np.sum(band_valid))
        if result["band_point_count"] >= MIN_COMPARISON_POINTS:
            result["outside_baseline_sd_fraction"] = float(np.mean(
                np.abs(wave[band_valid] - reference[band_valid]) > band_sd[band_valid]
            ))
    return result


def leave_one_out_errors(waveforms: list[np.ndarray]) -> dict:
    """Describe ordinary baseline-to-baseline error without self-comparison.

    Compare each baseline repetition with a reference that excludes itself.

    Args:
        waveforms (list[numpy.ndarray]): Baseline repetitions from one participant and
            geometry.

    Returns:
        dict: Per-repetition errors and count/mean/SD summaries of baseline MAE/RMSE.
    """
    records = []
    for index, wave in enumerate(waveforms):
        if len(waveforms) < 2:
            comparison = {"phase_point_count": 0, "MAE": None, "RMSE": None}
        else:
            reference = waveform_distribution(waveforms[:index] + waveforms[index + 1:])["mean"]
            comparison = waveform_error(wave, reference)
        records.append({"baseline_repetition_index": index + 1, **comparison})
    return {
        "by_repetition": records,
        "MAE": mean_sd([item["MAE"] for item in records]),
        "RMSE": mean_sd([item["RMSE"] for item in records]),
    }


def cmc(waveforms: list[np.ndarray]) -> dict:
    """Within-session CMC across phase-matched repetitions, retaining offsets.

    Describe waveform agreement across common finite baseline phase points.

    Args:
        waveforms (list[numpy.ndarray]): Normalized repetitions retaining absolute
            offsets.

    Returns:
        dict: CMC value, repetition/point counts, and an explicit reason when undefined.
    """
    count = len(waveforms)
    if count < 2:
        return {"value": None, "repetition_count": count, "phase_point_count": 0,
                "reason": "fewer than two baseline repetitions"}
    matrix = np.vstack(waveforms)
    common = np.all(np.isfinite(matrix), axis=0)
    points = int(np.sum(common))
    if points < MIN_COMPARISON_POINTS:
        return {"value": None, "repetition_count": count, "phase_point_count": points,
                "reason": "insufficient common valid phase points"}
    values = matrix[:, common]
    phase_means = np.mean(values, axis=0)
    grand_mean = float(np.mean(values))
    within_ms = float(np.sum((values - phase_means) ** 2)) / (points * (count - 1))
    total_ms = float(np.sum((values - grand_mean) ** 2)) / (count * points - 1)
    if not np.isfinite(total_ms) or np.isclose(total_ms, 0.0):
        return {"value": None, "repetition_count": count, "phase_point_count": points,
                "reason": "zero waveform variance"}
    radicand = 1.0 - within_ms / total_ms
    if radicand < 0 and not np.isclose(radicand, 0.0, atol=1e-12):
        return {"value": None, "repetition_count": count, "phase_point_count": points,
                "reason": "CMC radicand is negative"}
    return {"value": math.sqrt(max(0.0, radicand)), "repetition_count": count,
            "phase_point_count": points, "reason": None}


def peak_value(repetition: dict, measurement: str) -> float | None:
    """Read the raw accepted repetition; interpolation never changes peaks.

    Read a measured repetition peak without phase-interpolation effects.

    Args:
        repetition (dict): Accepted raw-row repetition with pose_detected and
            measurement fields.
        measurement (str): Registered measurement key defining peak direction and units.

    Returns:
        float or None: Knee flexion 180-min(included angle), other maxima, or no finite
            detected value.
    """
    column, _, peak_kind = MEASUREMENTS[measurement]
    rows = repetition["table"]
    values = rows[column].to_numpy(dtype=float)
    valid = rows["pose_detected"].fillna(False).to_numpy(dtype=bool) & np.isfinite(values)
    if not np.any(valid):
        return None
    if peak_kind == "knee_flexion":
        return float(180.0 - np.min(values[valid]))
    return float(np.max(values[valid]))


def icc_a1(matrix: np.ndarray) -> float | None:
    """Two-way random, absolute-agreement, single-measure ICC(A,1).

    Compute absolute agreement across complete target-by-occasion scores.

    Args:
        matrix (numpy.ndarray): Finite two-dimensional scores; rows are targets and
            columns occasions.

    Returns:
        float or None: ICC(A,1), requiring at least three targets, two occasions, and a
            finite nonzero denominator.
    """
    scores = np.asarray(matrix, dtype=float)
    if scores.ndim != 2 or scores.shape[0] < 3 or scores.shape[1] < 2:
        return None
    if not np.all(np.isfinite(scores)):
        return None
    # Targets and occasions stay distinct in the absolute-agreement model;
    # the repeatability caller supplies participants by baseline trial.
    n, k = scores.shape
    grand_mean = float(np.mean(scores))
    target_means = np.mean(scores, axis=1)
    trial_means = np.mean(scores, axis=0)
    ss_targets = k * float(np.sum((target_means - grand_mean) ** 2))
    ss_trials = n * float(np.sum((trial_means - grand_mean) ** 2))
    ss_total = float(np.sum((scores - grand_mean) ** 2))
    ss_error = ss_total - ss_targets - ss_trials
    if ss_error < 0 and np.isclose(ss_error, 0.0):
        ss_error = 0.0
    ms_targets = ss_targets / (n - 1)
    ms_trials = ss_trials / (k - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))
    denominator = ms_targets + (k - 1) * ms_error + k * (ms_trials - ms_error) / n
    if not np.isfinite(denominator) or np.isclose(denominator, 0.0):
        return None
    return finite_number((ms_targets - ms_error) / denominator)
