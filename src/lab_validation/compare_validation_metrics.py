"""Versioned raw MediaPipe-versus-laboratory validation reporting.

Pipeline role:
    Primary laboratory reporting layer. Joins the held-out synchronized knee
    rows to hip/trunk/depth trajectories, computes finite-pair raw agreement,
    derives lab-defined repetition windows for peak/depth comparisons, and
    writes scoring CSV plus six primary and one supplementary validation plots.
    Returns the schema-v4 payload for the orchestrator to serialize.

Notes:
    MAE/RMSE, laboratory-range nRMSE, Pearson r, ICC(A,1), and Bland-Altman
    statistics use uncalibrated values. Depth is a normalized length ratio.
    Lumbar-flexion proxy comparisons remain supplementary. This laboratory
    event detector is independent of smartphone segmentation-v3 thresholds.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks


METRICS_SCHEMA_VERSION = 4

TIME_SERIES_MEASUREMENTS = {
    "right_knee": ("right_knee_angle_mediapipe", "right_knee_angle_lab", "Knee angle (degrees; straight = 180)"),
    "left_knee": ("left_knee_angle_mediapipe", "left_knee_angle_lab", "Knee angle (degrees; straight = 180)"),
    "right_hip": ("right_hip_angle_mediapipe", "right_hip_angle_lab", "Hip flexion (degrees)"),
    "left_hip": ("left_hip_angle_mediapipe", "left_hip_angle_lab", "Hip flexion (degrees)"),
    "trunk_inclination": ("trunk_inclination_mediapipe", "trunk_inclination_lab", "Trunk inclination (degrees)"),
}

SUPPLEMENTARY_MEASUREMENTS = {
    "lumbar_flexion_proxy": (
        "trunk_inclination_mediapipe",
        "lumbar_flexion_lab",
        "MediaPipe global trunk inclination vs laboratory lumbar flexion (degrees)",
    ),
}

PEAK_FLEXION_MEASUREMENTS = {
    "right_knee": ("right_knee_angle_mediapipe", "right_knee_angle_lab", "included_knee_angle"),
    "left_knee": ("left_knee_angle_mediapipe", "left_knee_angle_lab", "included_knee_angle"),
    "right_hip": ("right_hip_angle_mediapipe", "right_hip_angle_lab", "flexion_positive"),
    "left_hip": ("left_hip_angle_mediapipe", "left_hip_angle_lab", "flexion_positive"),
}


def _canonical_synchronization(synchronization):
    """Return compatibility-stable synchronization metadata for metrics.json.

    Copy synchronization provenance into the active score-count naming convention.

    Args:
        synchronization (dict): Current or legacy synchronization metadata.

    Returns:
        dict: Copy using score_frame_count with legacy alternative count keys removed.
    """
    canonical = dict(synchronization)
    if "score_frame_count" not in canonical:
        canonical["score_frame_count"] = canonical.get(
            "score_timeline_frame_count", canonical.get("right_score_frame_count")
        )
    canonical.pop("score_timeline_frame_count", None)
    canonical.pop("right_score_frame_count", None)
    return canonical


def _interpolate_without_extrapolation(target_times, source, column):
    """Interpolate a laboratory column only between its available source endpoints.

    Args:
        target_times (array-like): Shifted laboratory times for held-out scoring rows.
        source (pandas.DataFrame): Laboratory time and measurement columns.
        column (str): Reference signal column to resample.

    Returns:
        numpy.ndarray: Bounded linear values with unsupported positions retained as NaN.
    """
    valid = source[["time", column]].dropna().sort_values("time")
    result = np.full(len(target_times), np.nan, dtype=float)
    if len(valid) < 2:
        return result
    times = np.asarray(target_times, dtype=float)
    within = (times >= valid["time"].iloc[0]) & (times <= valid["time"].iloc[-1])
    result[within] = np.interp(times[within], valid["time"], valid[column])
    return result


def _paired_values(predicted, reference):
    """Return finite MediaPipe/laboratory pairs without changing their timebase.

    Select finite aligned pairs without shifting or repairing missing observations.

    Args:
        predicted (array-like): Raw MediaPipe measurements on the already matched
            time/repetition support.
        reference (array-like): Corresponding laboratory measurements in the same units.

    Returns:
        pandas.DataFrame: Predicted/reference pairs with NaN and infinity removed and a
            reset index.
    """
    values = pd.DataFrame({"predicted": predicted, "reference": reference})
    values = values.replace([np.inf, -np.inf], np.nan).dropna()
    return values.reset_index(drop=True)


def calculate_nrmse_percent(predicted, reference):
    """Return RMSE normalized by the observed laboratory range, or ``None``.

    Normalize raw RMSE by the range of the same paired laboratory observations.

    Args:
        predicted (array-like): Raw MediaPipe measurements on the already matched
            time/repetition support.
        reference (array-like): Corresponding laboratory measurements in the same units.

    Returns:
        float or None: Percent nRMSE, undefined below two pairs or with effectively zero
            reference range.
    """
    values = _paired_values(predicted, reference)
    if len(values) < 2:
        return None
    # Use the scored finite-pair reference range so the denominator describes
    # the same observations as the RMSE numerator.
    laboratory_rom = float(values["reference"].max() - values["reference"].min())
    if not np.isfinite(laboratory_rom) or np.isclose(laboratory_rom, 0.0):
        return None
    error = values["predicted"].to_numpy(dtype=float) - values["reference"].to_numpy(dtype=float)
    rmse = float(np.sqrt(np.mean(error ** 2)))
    result = 100.0 * rmse / laboratory_rom
    return float(result) if np.isfinite(result) else None


def calculate_laboratory_range(predicted, reference):
    """Return the finite paired laboratory range used to normalize nRMSE.

    Expose the exact paired reference range used by the nRMSE denominator.

    Args:
        predicted (array-like): Raw MediaPipe measurements on the already matched
            time/repetition support.
        reference (array-like): Corresponding laboratory measurements in the same units.

    Returns:
        float or None: Reference max-minus-min, undefined below two finite pairs.
    """
    values = _paired_values(predicted, reference)
    if len(values) < 2:
        return None
    result = float(values["reference"].max() - values["reference"].min())
    return result if np.isfinite(result) else None


def calculate_bland_altman_metrics(predicted, reference):
    """Return MediaPipe-minus-laboratory bias and 95% limits of agreement.

    Describe signed raw differences with sample-SD 95% limits of agreement.

    Args:
        predicted (array-like): Raw MediaPipe measurements on the already matched
            time/repetition support.
        reference (array-like): Corresponding laboratory measurements in the same units.

    Returns:
        dict: mean_bias and upper/lower_loa_95 in source units; limits are None with
            fewer than two pairs.
    """
    values = _paired_values(predicted, reference)
    if values.empty:
        return {"mean_bias": None, "upper_loa_95": None, "lower_loa_95": None}
    # Keep the sign as MediaPipe minus laboratory throughout bias and limits
    # of agreement; reversing it would reverse the interpretation.
    differences = values["predicted"].to_numpy(dtype=float) - values["reference"].to_numpy(dtype=float)
    mean_bias = float(np.mean(differences))
    if len(differences) < 2:
        return {"mean_bias": mean_bias, "upper_loa_95": None, "lower_loa_95": None}
    standard_deviation = float(np.std(differences, ddof=1))
    if not np.isfinite(standard_deviation):
        return {"mean_bias": mean_bias, "upper_loa_95": None, "lower_loa_95": None}
    interval = 1.96 * standard_deviation
    return {
        "mean_bias": mean_bias,
        "upper_loa_95": float(mean_bias + interval),
        "lower_loa_95": float(mean_bias - interval),
    }


def calculate_icc_a1(predicted, reference):
    """Return ICC(A,1): two-way random, absolute-agreement, single-measure ICC.

    Compute two-method absolute agreement over finite paired scoring observations.

    Args:
        predicted (array-like): Raw MediaPipe measurements on the already matched
            time/repetition support.
        reference (array-like): Corresponding laboratory measurements in the same units.

    Returns:
        float or None: ICC(A,1); undefined below three pairs, with constant methods, or
            an invalid denominator.
    """
    values = _paired_values(predicted, reference)
    target_count, method_count = len(values), 2
    if target_count < 3:
        return None

    scores = values[["predicted", "reference"]].to_numpy(dtype=float)
    if np.isclose(np.var(scores[:, 0], ddof=1), 0.0) or np.isclose(np.var(scores[:, 1], ddof=1), 0.0):
        return None

    grand_mean = float(np.mean(scores))
    target_means = np.mean(scores, axis=1)
    method_means = np.mean(scores, axis=0)
    sum_squares_targets = method_count * float(np.sum((target_means - grand_mean) ** 2))
    sum_squares_methods = target_count * float(np.sum((method_means - grand_mean) ** 2))
    sum_squares_total = float(np.sum((scores - grand_mean) ** 2))
    sum_squares_error = sum_squares_total - sum_squares_targets - sum_squares_methods
    # Small negative values are floating-point roundoff around a theoretical zero.
    if sum_squares_error < 0 and np.isclose(sum_squares_error, 0.0):
        sum_squares_error = 0.0

    mean_square_targets = sum_squares_targets / (target_count - 1)
    mean_square_methods = sum_squares_methods / (method_count - 1)
    mean_square_error = sum_squares_error / ((target_count - 1) * (method_count - 1))
    denominator = (
        mean_square_targets
        + (method_count - 1) * mean_square_error
        + method_count * (mean_square_methods - mean_square_error) / target_count
    )
    if not np.isfinite(denominator) or np.isclose(denominator, 0.0):
        return None
    result = (mean_square_targets - mean_square_error) / denominator
    return float(result) if np.isfinite(result) else None


def _correlation(values):
    """Return Pearson r only when it is statistically defined for the paired data.

    Require enough paired observations and nonzero variation for Pearson r.

    Args:
        values (pandas.DataFrame): Finite predicted/reference columns from
            _paired_values.

    Returns:
        float or None: Pearson correlation or an explicitly undefined result.
    """
    if len(values) < 3:
        return None
    predicted = values["predicted"].to_numpy(dtype=float)
    reference = values["reference"].to_numpy(dtype=float)
    if np.isclose(np.var(predicted, ddof=1), 0.0) or np.isclose(np.var(reference, ddof=1), 0.0):
        return None
    result = float(np.corrcoef(predicted, reference)[0, 1])
    return result if np.isfinite(result) else None


def _metrics(predicted, reference, count_name="frame_count", degrees=True):
    """Calculate raw error and agreement metrics from finite paired observations.

    Assemble raw error/agreement scalars with unit-aware key names.

    Args:
        predicted (array-like): Raw MediaPipe measurements on the already matched
            time/repetition support.
        reference (array-like): Corresponding laboratory measurements in the same units.
        count_name (str): Name of observation-count field, usually frame_count or
            repetition_count.
        degrees (bool): Use degree-suffixed keys when True; False denotes unitless depth
            ratios.

    Returns:
        dict: Error, range, correlation, ICC, bias/limits, and finite-pair count with
            unavailable values as None.
    """
    values = _paired_values(predicted, reference)
    error = values["predicted"].to_numpy(dtype=float) - values["reference"].to_numpy(dtype=float)
    mae_key, rmse_key = ("MAE_degrees", "RMSE_degrees") if degrees else ("MAE", "RMSE")
    bias_key, upper_key, lower_key = (
        ("mean_bias_degrees", "upper_loa_95_degrees", "lower_loa_95_degrees")
        if degrees else ("mean_bias", "upper_loa_95", "lower_loa_95")
    )
    bland_altman = calculate_bland_altman_metrics(values["predicted"], values["reference"])
    range_key = "laboratory_range_degrees" if degrees else "laboratory_range"
    return {
        mae_key: float(np.mean(np.abs(error))) if len(error) else None,
        rmse_key: float(np.sqrt(np.mean(error ** 2))) if len(error) else None,
        "nRMSE_percent": calculate_nrmse_percent(values["predicted"], values["reference"]),
        range_key: calculate_laboratory_range(values["predicted"], values["reference"]),
        "correlation": _correlation(values),
        "ICC": calculate_icc_a1(values["predicted"], values["reference"]),
        bias_key: bland_altman["mean_bias"],
        upper_key: bland_altman["upper_loa_95"],
        lower_key: bland_altman["lower_loa_95"],
        count_name: int(len(values)),
    }


def build_biomechanical_scoring_table(synchronized_knee_csv, mediapipe_biomechanical_csv, lab_trc_csv, lab_mot_csv):
    """Join held-out knee rows with all primary MediaPipe and lab measurements.

    Retain knee scoring rows and attach other measurements on matching support.

    Args:
        synchronized_knee_csv (str or pathlib.Path): Held-out knee table with frame and
            shifted lab_time.
        mediapipe_biomechanical_csv (str or pathlib.Path): Frame-aligned MediaPipe
            hip/trunk/depth inputs.
        lab_trc_csv (str or pathlib.Path): Matched laboratory knee/hip trajectory table.
        lab_mot_csv (str or pathlib.Path): Laboratory trunk/depth/lumbar trajectory
            table.

    Returns:
        pandas.DataFrame: Held-out multi-measurement table indexed by scoring-row
            position.

    Raises:
        ValueError: Required MediaPipe columns or one-to-one frame join are invalid.
    """
    synced = pd.read_csv(synchronized_knee_csv)
    mp = pd.read_csv(mediapipe_biomechanical_csv)
    required_mp = {
        "frame", "right_hip_angle", "left_hip_angle", "trunk_inclination", "midpoint_hip_y_px",
        "midpoint_ankle_y_px",
    }
    missing = required_mp - set(mp.columns)
    if missing:
        raise ValueError(f"MediaPipe biomechanical file is missing columns: {sorted(missing)}")
    score = synced.merge(
        mp[list(required_mp)], on="frame", how="left", validate="one_to_one"
    ).rename(columns={
        "right_hip_angle": "right_hip_angle_mediapipe",
        "left_hip_angle": "left_hip_angle_mediapipe",
        "trunk_inclination": "trunk_inclination_mediapipe",
    })
    lab_trc = pd.read_csv(lab_trc_csv)
    lab_mot = pd.read_csv(lab_mot_csv)
    for side in ("right", "left"):
        score[f"{side}_hip_angle_lab"] = _interpolate_without_extrapolation(
            score["lab_time"], lab_trc, f"{side}_hip_angle"
        )
    score["trunk_inclination_lab"] = _interpolate_without_extrapolation(score["lab_time"], lab_mot, "trunk_inclination")
    score["lumbar_flexion_lab"] = _interpolate_without_extrapolation(score["lab_time"], lab_mot, "lumbar_flexion")
    score["lab_hip_midpoint_y_m"] = _interpolate_without_extrapolation(
        score["lab_time"], lab_mot, "lab_hip_midpoint_y_m"
    )
    score["lab_ankle_midpoint_y_m"] = _interpolate_without_extrapolation(
        score["lab_time"], lab_mot, "lab_ankle_midpoint_y_m"
    )
    return score.reset_index(drop=True)


def detect_depth_repetitions(scored, min_distance_seconds=1.0, prominence_degrees=10.0, extension_tolerance=2.0):
    """Find valid held-out repetitions and their immediately preceding upright states.

    A repetition without a local pre-descent extension peak is rejected rather
    than assigning an arbitrary in-descent or first-frame baseline.
    

    Find laboratory knee troughs with observed pre-descent upright reference states.

    Args:
        scored (pandas.DataFrame): Held-out scoring table with bilateral lab knees and
            HJC height.
        min_distance_seconds (float): Minimum laboratory trough separation; locked
            default is 1.0 s.
        prominence_degrees (float): Required included-knee trough prominence; default is
            10 degrees.
        extension_tolerance (float): Near-extension band for selecting an upright
            reference; default is 2 degrees.

    Returns:
        tuple[list[dict], list[dict]]: Accepted event bounds/times and detected
            rejection records.

    Raises:
        ValueError: Required scoring columns are missing.
    """
    required = {"time", "lab_time", "lab_hip_midpoint_y_m", "right_knee_angle_lab", "left_knee_angle_lab"}
    missing = required - set(scored.columns)
    if missing:
        raise ValueError(f"Scored data is missing depth columns: {sorted(missing)}")
    signal = scored[["right_knee_angle_lab", "left_knee_angle_lab"]].mean(axis=1, skipna=False)
    valid = signal.notna() & scored["lab_hip_midpoint_y_m"].notna() & scored["time"].notna()
    events, rejected = [], []
    start = None
    for index, value in enumerate(valid):
        if value and start is None:
            start = index
        if start is None or (value and index != len(valid) - 1):
            continue
        end = index + 1 if value else index
        if end - start < 3:
            start = None
            continue
        segment_time = scored.loc[start:end - 1, "time"].to_numpy(dtype=float)
        dt = float(np.median(np.diff(segment_time)))
        if not np.isfinite(dt) or dt <= 0:
            rejected.append({"reason": "non-monotonic scoring time"})
            start = None
            continue
        distance = max(1, int(np.ceil(min_distance_seconds / dt)))
        local_minima, _ = find_peaks(
            -signal.iloc[start:end].to_numpy(dtype=float), distance=distance, prominence=prominence_degrees
        )
        minima = [start + int(item) for item in local_minima]
        previous_minimum = start - 1
        for trough in minima:
            pre_start = previous_minimum + 1
            pre_signal = signal.iloc[pre_start:trough].to_numpy(dtype=float)
            local_maxima, _ = find_peaks(pre_signal)
            # No observed upright extension peak means no defensible pre-descent
            # depth anchor; do not substitute the first frame or an in-descent state.
            if len(local_maxima) == 0:
                rejected.append({"trough_index": int(trough), "reason": "no pre-descent upright extension peak"})
                previous_minimum = trough
                continue
            maxima = [pre_start + int(item) for item in local_maxima]
            maximum_extension = max(float(signal.iloc[item]) for item in maxima)
            upright_peaks = [item for item in maxima if signal.iloc[item] >= maximum_extension - extension_tolerance]
            latest_peak = upright_peaks[-1]
            plateau = [item for item in range(pre_start, trough) if signal.iloc[item] >= signal.iloc[latest_peak] - extension_tolerance]
            baseline = max(plateau, key=lambda item: (float(scored.loc[item, "lab_hip_midpoint_y_m"]), item))
            events.append({
                "baseline_index": int(baseline),
                "trough_index": int(trough),
                "baseline_time": float(scored.loc[baseline, "time"]),
                "baseline_lab_time": float(scored.loc[baseline, "lab_time"]),
                "trough_time": float(scored.loc[trough, "time"]),
            })
            previous_minimum = trough
        start = None
    for event, following in zip(events, events[1:] + [None]):
        event["end_index"] = int(following["baseline_index"] if following else len(scored) - 1)
    return events, rejected


def calculate_squat_depth_metrics(scored, events=None, detected_rejections=None):
    """Compare matched held-out repetitions using their pre-descent upright states.

    Compare matched repetition depths using each source own fixed upright ankle anchor.

    Args:
        scored (pandas.DataFrame): Held-out knees and source-specific hip/ankle vertical
            positions.
        events (list[dict] or None): Lab-defined repetition events; None invokes
            detection.
        detected_rejections (list[dict] or None): Event-detection rejections to retain
            when events are supplied.

    Returns:
        dict: Unitless repetition depth agreement, source depths, baseline times, and
            rejected repetitions.
    """
    if events is None:
        events, rejected = detect_depth_repetitions(scored)
    else:
        events = list(events)
        rejected = list(detected_rejections or [])
    repetitions = []
    for number, event in enumerate(events, start=1):
        baseline, end = event["baseline_index"], event["end_index"]
        segment = scored.iloc[baseline:end + 1]
        mp_baseline = segment.loc[baseline, "midpoint_hip_y_px"]
        mp_anchor = segment.loc[baseline, "midpoint_ankle_y_px"]
        lab_baseline = segment.loc[baseline, "lab_hip_midpoint_y_m"]
        lab_anchor = segment.loc[baseline, "lab_ankle_midpoint_y_m"]
        # Normalize each source by its own upright vertical separation rather
        # than mixing pixel displacement with a laboratory or 3-D segment length.
        mp_vertical_separation = mp_anchor - mp_baseline
        lab_vertical_separation = lab_baseline - lab_anchor
        if not (
            np.isfinite(mp_vertical_separation) and mp_vertical_separation > 0
            and np.isfinite(lab_vertical_separation) and lab_vertical_separation > 0
            and np.isfinite(mp_baseline) and np.isfinite(lab_baseline)
        ):
            rejected.append({"rep": number, "reason": "upright baseline is missing a valid depth measurement"})
            continue
        mp_positions = segment["midpoint_hip_y_px"].dropna()
        lab_positions = segment["lab_hip_midpoint_y_m"].dropna()
        if mp_positions.empty or lab_positions.empty:
            rejected.append({"rep": number, "reason": "repetition contains no valid depth trajectory"})
            continue
        # Image y increases downward while laboratory Y increases upward.  Each
        # source therefore measures the same baseline-to-trough hip drop using
        # its own fixed bilateral ankle anchor.
        mp_depth = float((mp_positions.max() - mp_baseline) / mp_vertical_separation)
        lab_depth = float((lab_baseline - lab_positions.min()) / lab_vertical_separation)
        repetitions.append({
            "rep": number,
            "baseline_time_seconds": event["baseline_time"],
            "baseline_lab_time_seconds": event["baseline_lab_time"],
            "mediapipe_depth": mp_depth,
            "lab_depth": lab_depth,
            "signed_error": float(mp_depth - lab_depth),
            "absolute_error": float(abs(mp_depth - lab_depth)),
        })
    values = pd.DataFrame(repetitions)
    summary = _metrics(
        values.get("mediapipe_depth", pd.Series(dtype=float)),
        values.get("lab_depth", pd.Series(dtype=float)),
        "repetition_count",
        degrees=False,
    )
    summary["repetitions"] = repetitions
    summary["rejected_repetitions"] = rejected
    return summary


def _peak_flexion(series, convention):
    """Return a flexion-positive peak from one repetition trajectory.

    Extract a finite flexion-positive peak using the configured joint convention.

    Args:
        series (pandas.Series): One source measurement within a matched repetition
            window.
        convention (str): 'included_knee_angle' or 'flexion_positive'.

    Returns:
        float or None: Peak flexion degrees, or None when no finite observations exist.

    Raises:
        ValueError: A nonempty signal uses an unsupported convention.
    """
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty:
        return None
    if convention == "included_knee_angle":
        return float(180.0 - values.min())
    if convention == "flexion_positive":
        return float(values.max())
    raise ValueError(f"Unsupported peak-flexion convention: {convention}")


def calculate_peak_flexion_metrics(scored, measurement, events):
    """Compare independent MediaPipe/lab maximum flexion within matched rep windows.

    Choose each source peak independently inside the same lab-derived event bounds.

    Args:
        scored (pandas.DataFrame): Held-out matched knee/hip measurements.
        measurement (str): Registered bilateral knee or hip key.
        events (list[dict]): Lab-defined baseline/end repetition positions.

    Returns:
        dict: Repetition source peaks, signed/absolute errors, MAE/RMSE, and
            missing-peak rejection records.

    Raises:
        ValueError: Measurement is unconfigured or required source columns are missing.
    """
    try:
        predicted_column, reference_column, convention = PEAK_FLEXION_MEASUREMENTS[measurement]
    except KeyError as error:
        raise ValueError(f"Peak flexion is not configured for {measurement!r}") from error
    required = {predicted_column, reference_column}
    missing = required - set(scored.columns)
    if missing:
        raise ValueError(f"Scored data is missing peak-flexion columns: {sorted(missing)}")

    repetitions, rejected = [], []
    for number, event in enumerate(events, start=1):
        segment = scored.iloc[event["baseline_index"]: event["end_index"] + 1]
        mediapipe_peak = _peak_flexion(segment[predicted_column], convention)
        laboratory_peak = _peak_flexion(segment[reference_column], convention)
        if mediapipe_peak is None or laboratory_peak is None:
            missing_sources = []
            if mediapipe_peak is None:
                missing_sources.append("MediaPipe")
            if laboratory_peak is None:
                missing_sources.append("laboratory")
            rejected.append({
                "rep": number,
                "reason": f"missing valid {' and '.join(missing_sources)} peak-flexion trajectory",
            })
            continue
        signed_error = float(mediapipe_peak - laboratory_peak)
        repetitions.append({
            "rep": number,
            "mediapipe_peak_degrees": mediapipe_peak,
            "lab_peak_degrees": laboratory_peak,
            "signed_error_degrees": signed_error,
            "absolute_error_degrees": float(abs(signed_error)),
        })

    errors = np.asarray([item["signed_error_degrees"] for item in repetitions], dtype=float)
    return {
        "repetition_count": int(len(repetitions)),
        "repetitions": repetitions,
        "MAE_degrees": float(np.mean(np.abs(errors))) if len(errors) else None,
        "RMSE_degrees": float(np.sqrt(np.mean(errors ** 2))) if len(errors) else None,
        "rejected_repetitions": rejected,
    }


def _plot_time_series(scored, name, output_path, subject, camera, movement):
    """Plot already paired raw/reference values without changing their measurements.

    Args:
        scored (pandas.DataFrame): Held-out scored trajectories.
        name (str or tuple): Registered primary key or predicted/reference/label
            supplementary specification.
        output_path (str or pathlib.Path): Destination 300-dpi PNG.
        subject (str): Laboratory subject folder, for example subject2.
        camera (str): Laboratory camera folder, for example Cam4.
        movement (str): Trial stem; default reporting uses squats1 only.

    Returns:
        None. Saves and closes the figure.
    """
    if isinstance(name, tuple):
        predicted, reference, label = name
        title = label.replace(" (degrees)", "").title()
    else:
        predicted, reference, label = TIME_SERIES_MEASUREMENTS[name]
        title = name.replace("_", " ").title()
    data = scored[["time", predicted, reference]].dropna()
    plt.figure(figsize=(12, 6))
    plt.plot(data["time"], data[reference], label="Laboratory reference", linewidth=2)
    plt.plot(data["time"], data[predicted], label="Raw MediaPipe (primary)", alpha=0.85)
    plt.xlabel("Video time (seconds; held-out scoring window)")
    plt.ylabel(label)
    plt.title(f"{subject} {camera} {movement}: {title} validation")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def _plot_squat_depth(depth, output_path, subject, camera, movement):
    """Plot matched per-repetition depth ratios or an explicit unavailable notice.

    Args:
        depth (dict): Squat-depth summary with source-specific repetition values.
        output_path (str or pathlib.Path): Destination 300-dpi PNG.
        subject (str): Laboratory subject folder, for example subject2.
        camera (str): Laboratory camera folder, for example Cam4.
        movement (str): Trial stem; default reporting uses squats1 only.

    Returns:
        None. Saves and closes the figure.
    """
    repetitions = depth["repetitions"]
    plt.figure(figsize=(10, 5))
    if repetitions:
        x = np.arange(len(repetitions))
        plt.plot(x, [item["lab_depth"] for item in repetitions], marker="o", label="Laboratory reference")
        plt.plot(x, [item["mediapipe_depth"] for item in repetitions], marker="o", label="Raw MediaPipe (primary)")
        plt.xticks(x, [f"Rep {item['rep']}" for item in repetitions])
    else:
        plt.text(0.5, 0.5, "No valid held-out repetitions", ha="center", va="center")
        plt.xticks([])
    plt.ylabel("Normalized squat depth")
    plt.title(f"{subject} {camera} {movement}: Squat-depth validation")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def _viewpoint_limitations(camera):
    """Return documented, non-exclusionary perspective context for one camera.

    Record perspective limitations without silently excluding cameras.

    Args:
        camera (str): Laboratory camera folder, for example Cam4.

    Returns:
        dict: Camera classification, construct limitations, and non-exclusionary
            aggregation policy.
    """
    classifications = {
        "Cam0": "sagittal-informative view for global trunk inclination",
        "Cam4": "sagittal-informative view for global trunk inclination",
        "Cam2": "least sagittally informative view for global trunk inclination",
        "Cam1": "viewpoint not classified from the available camera metadata",
        "Cam3": "viewpoint not classified from the available camera metadata",
    }
    classification = classifications.get(camera, "viewpoint not classified from the available camera metadata")
    return {
        "camera": camera,
        "classification": classification,
        "measurement_notes": {
            "trunk_inclination": (
                "This image-plane global trunk measurement is sensitive to camera roll and out-of-plane motion; "
                "Cam2 is particularly limited for sagittal forward lean."
            ),
            "knee_hip_and_depth": (
                "Single-view pose geometry remains affected by perspective and out-of-plane motion; values are "
                "reported without automatic exclusion so reliability can be judged from the paired data."
            ),
        },
        "aggregation": "No camera or measurement is automatically excluded from aggregate reporting.",
    }


def compare_validation_metrics(
    synchronized_knee_csv,
    mediapipe_biomechanical_csv,
    lab_trc_csv,
    lab_mot_csv,
    output_dir,
    subject,
    camera,
    movement,
    synchronization,
):
    """Write complete held-out primary artifacts and return versioned raw metrics.

    Write held-out scoring/figures and construct the primary raw metrics payload.

    Args:
        synchronized_knee_csv (str or pathlib.Path): Held-out knee table with frame and
            shifted lab_time.
        mediapipe_biomechanical_csv (str or pathlib.Path): Frame-aligned MediaPipe
            hip/trunk/depth inputs.
        lab_trc_csv (str or pathlib.Path): Matched laboratory knee/hip trajectory table.
        lab_mot_csv (str or pathlib.Path): Laboratory trunk/depth/lumbar trajectory
            table.
        output_dir (str or pathlib.Path): Trial artifact directory; caller must preserve
            earlier outputs.
        subject (str): Laboratory subject folder, for example subject2.
        camera (str): Laboratory camera folder, for example Cam4.
        movement (str): Trial stem; default reporting uses squats1 only.
        synchronization (dict): Fitting/scoring provenance from the holdout
            synchronization stage.

    Returns:
        dict: Schema-v4 raw primary metrics, isolated supplementary proxy metrics, and
            measurement/viewpoint provenance.

    Raises:
        ValueError: Required scored inputs or measurement contracts are invalid.
        OSError: Scoring table or figures cannot be written.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scored = build_biomechanical_scoring_table(
        synchronized_knee_csv, mediapipe_biomechanical_csv, lab_trc_csv, lab_mot_csv
    )
    scored.to_csv(output_dir / "synchronized_biomechanical_scoring.csv", index=False)
    events, detection_rejections = detect_depth_repetitions(scored)
    primary = {}
    for name, (predicted, reference, _) in TIME_SERIES_MEASUREMENTS.items():
        primary[name] = _metrics(scored[predicted], scored[reference])
        if name in PEAK_FLEXION_MEASUREMENTS:
            primary[name]["peak_flexion_error"] = calculate_peak_flexion_metrics(scored, name, events)
        _plot_time_series(scored, name, output_dir / f"{name}_validation.png", subject, camera, movement)
    primary["squat_depth"] = calculate_squat_depth_metrics(scored, events, detection_rejections)
    _plot_squat_depth(primary["squat_depth"], output_dir / "squat_depth_validation.png", subject, camera, movement)
    # Global trunk inclination versus lumbar flexion compares different
    # constructs; keep this proxy outside the primary validity dictionary.
    supplementary = {}
    for name, (predicted, reference, label) in SUPPLEMENTARY_MEASUREMENTS.items():
        supplementary[name] = {
            "comparison": "MediaPipe global trunk inclination versus laboratory lumbar flexion",
            "primary_validity_measure": False,
            "metrics": _metrics(scored[predicted], scored[reference]),
        }
        _plot_time_series(
            scored,
            (predicted, reference, label),
            output_dir / f"{name}_validation.png",
            subject,
            camera,
            movement,
        )
    return {
        "schema_version": METRICS_SCHEMA_VERSION,
        "subject": subject,
        "camera": camera,
        "movement": movement,
        "primary_raw_mediapipe_vs_lab": primary,
        "supplementary_mediapipe_vs_lab": supplementary,
        "synchronization": _canonical_synchronization(synchronization),
        "measurement_provenance": {
            "coordinate_scaling": "MediaPipe x/z scaled by image width and y by image height before geometry.",
            "smoothing": "MediaPipe landmarks only: Savitzky-Golay window=11, polyorder=2, valid segments only.",
            "laboratory_processing": "No laboratory smoothing or extrapolation.",
            "squat_depth": "Pre-descent upright baseline with a fixed bilateral ankle anchor and source-specific vertical hip/HJC displacement.",
            "trunk_inclination": "Primary laboratory trunk reference uses matched TRC shoulder-to-bilateral-HJC geometry; lumbar flexion is supplementary only.",
            "statistical_agreement": "Held-out finite MediaPipe/laboratory pairs only: nRMSE relative to the reported laboratory range, Bland-Altman differences as MediaPipe minus laboratory, and ICC(A,1).",
            "peak_flexion": "Lab-derived held-out repetition windows only; knee peaks are flexion-positive (180 minus minimum included angle) and hip peaks are maximum flexion.",
        },
        # Keep this final for human readers inspecting metrics.json directly.
        "viewpoint_limitations": _viewpoint_limitations(camera),
    }
