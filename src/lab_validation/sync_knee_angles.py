"""Temporal synchronization with a separate fitting and scoring window.

Pipeline role:
    Reads MediaPipe and laboratory included-knee-angle CSVs, estimates a single
    offset on the first ordinal 30% of valid MediaPipe right-knee samples,
    then writes only later held-out rows within the laboratory time range.
    Returns the scored CSV path and explicit fit/score provenance.

Notes:
    The locked offset grid is -2 to +2 seconds in 0.01-second steps. Scoring
    never influences offset selection, and the fit is based on sample order,
    not 30% of elapsed duration. Each leg retains independent missingness.
    Bounded linear interpolation leaves out-of-range laboratory values NaN.
"""

from pathlib import Path

import numpy as np
import pandas as pd


ANGLE_COLUMNS = ("right_knee_angle", "left_knee_angle")


def _correlation(a, b):
    """Evaluate synchronization agreement only when sample variation supports it.

    Args:
        a (array-like): Paired MediaPipe right-knee fitting values.
        b (array-like): Corresponding interpolated laboratory values.

    Returns:
        float: Pearson correlation, or NaN for fewer than three samples or constant
            signals.
    """
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def _interpolate_without_extrapolation(times, source_times, source_values):
    """Interpolate one signal while representing every out-of-range value as NaN.

    Perform bounded linear laboratory resampling without creating outside values.

    Args:
        times (array-like): Target laboratory times after applying the candidate offset.
        source_times (array-like): Measured laboratory timestamps.
        source_values (array-like): Laboratory angle samples paired with source_times.

    Returns:
        numpy.ndarray: Interpolated angles with NaN outside finite source endpoints or
            with insufficient support.
    """
    valid = pd.DataFrame({"time": source_times, "value": source_values}).dropna().sort_values("time")
    result = np.full(len(times), np.nan, dtype=float)
    if len(valid) < 2:
        return result
    target = np.asarray(times, dtype=float)
    within = (target >= valid["time"].iloc[0]) & (target <= valid["time"].iloc[-1])
    result[within] = np.interp(target[within], valid["time"], valid["value"])
    return result


def synchronize_knee_angles(
    mediapipe_csv,
    lab_csv,
    output_csv,
    fit_fraction=0.30,
    offsets=np.arange(-2.0, 2.001, 0.01),
):
    """Fit an offset on first valid right-knee frames and score later frames.

    The output retains every later MediaPipe timeline row within the lab time
    range. Each leg keeps independent missingness, so unilateral loss cannot
    erase valid observations from the other leg.
    

    Fit on early right-knee samples and publish disjoint later scoring rows.

    Args:
        mediapipe_csv (str or pathlib.Path): Frame/time and bilateral included MediaPipe
            knees.
        lab_csv (str or pathlib.Path): Frame/time and bilateral included reference
            knees.
        output_csv (str or pathlib.Path): Held-out synchronized scoring destination.
        fit_fraction (float): Fitting fraction; locked study value is 0.30.
        offsets (array-like): Candidate seconds added to video time; locked default uses
            0.01-second steps over +/-2 seconds.

    Returns:
        tuple[pathlib.Path, dict]: Scored CSV and selected offset, fit/score
            counts/ranges, fitting correlation, and no-extrapolation provenance.

    Raises:
        ValueError: Inputs/settings lack sufficient valid fitting/scoring support or no
            offset is estimable.
    """
    if not 0 < fit_fraction < 1:
        raise ValueError("fit_fraction must be between 0 and 1")
    mp = pd.read_csv(mediapipe_csv).sort_values("time").reset_index(drop=True)
    lab = pd.read_csv(lab_csv).sort_values("time").reset_index(drop=True)
    required = {"frame", "time", *ANGLE_COLUMNS}
    for name, data in (("MediaPipe", mp), ("lab", lab)):
        missing = required - set(data.columns)
        if missing:
            raise ValueError(f"{name} angle file is missing columns: {sorted(missing)}")

    right_fit_candidates = mp.dropna(subset=["time", "right_knee_angle"]).copy()
    lab_right = lab.dropna(subset=["time", "right_knee_angle"]).copy()
    if len(right_fit_candidates) < 6 or len(lab_right) < 6:
        raise ValueError("Insufficient valid right-knee data for synchronization.")

    # The 30/70 holdout is ordinal over valid right-knee samples; using an
    # elapsed-time fraction would change the locked fitting population.
    fit_count = int(np.ceil(fit_fraction * len(right_fit_candidates)))
    fit = right_fit_candidates.iloc[:fit_count].copy()
    fit_end = float(fit["time"].iloc[-1])
    if len(fit) < 3:
        raise ValueError("Synchronization fitting window contains fewer than three valid frames.")
    lab_min, lab_max = float(lab_right["time"].min()), float(lab_right["time"].max())
    best_offset, best_corr, best_n = None, -np.inf, 0
    for offset in offsets:
        shifted = fit["time"].to_numpy(dtype=float) + offset
        overlap = (shifted >= lab_min) & (shifted <= lab_max)
        if overlap.sum() < 3:
            continue
        lab_values = _interpolate_without_extrapolation(
            shifted[overlap], lab_right["time"], lab_right["right_knee_angle"]
        )
        corr = _correlation(fit.loc[overlap, "right_knee_angle"].to_numpy(), lab_values)
        if np.isfinite(corr) and corr > best_corr:
            best_offset, best_corr, best_n = float(offset), corr, int(overlap.sum())
    if best_offset is None:
        raise ValueError("No valid overlapping offset was found for synchronization.")

    # Strictly later timestamps prevent the same MediaPipe row from both
    # selecting the offset and scoring the resulting agreement.
    score = mp.loc[mp["time"] > fit_end].copy()
    shifted_score = score["time"].to_numpy(dtype=float) + best_offset
    # Score only observed laboratory time support, never synthetic
    # extrapolated reference values.
    right_overlap = (shifted_score >= lab_min) & (shifted_score <= lab_max)
    score = score.loc[right_overlap].copy()
    shifted_score = shifted_score[right_overlap]
    if len(score) < 3:
        raise ValueError("Synchronization scoring window contains fewer than three non-extrapolated frames.")

    synced = pd.DataFrame({
        "frame": score["frame"].to_numpy(),
        "time": score["time"].to_numpy(),
        "lab_time": shifted_score,
        "right_knee_angle_mediapipe": score["right_knee_angle"].to_numpy(),
        "left_knee_angle_mediapipe": score["left_knee_angle"].to_numpy(),
        "right_knee_angle_lab": _interpolate_without_extrapolation(
            shifted_score, lab["time"], lab["right_knee_angle"]
        ),
        "left_knee_angle_lab": _interpolate_without_extrapolation(
            shifted_score, lab["time"], lab["left_knee_angle"]
        ),
    })
    right_scored = synced[["right_knee_angle_mediapipe", "right_knee_angle_lab"]].dropna()
    if len(right_scored) < 3:
        raise ValueError("Fewer than three valid right-knee scoring frames remain after synchronization.")

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    synced.to_csv(output_path, index=False)
    info = {
        "best_offset_seconds": best_offset,
        "synchronization_fit_correlation": float(best_corr),
        "fit_fraction": fit_fraction,
        "fit_time_range_seconds": [float(fit["time"].min()), fit_end],
        "score_time_range_seconds": [float(synced["time"].min()), float(synced["time"].max())],
        "fit_frame_count": int(len(fit)),
        "score_frame_count": int(len(synced)),
        "lab_extrapolation_used": False,
    }
    print(f"Synchronized {len(synced)} scoring timeline frames with {best_offset:.2f}s offset -> {output_path}")
    return output_path, info
