"""Gap-aware landmark smoothing for MediaPipe trajectories.

Pipeline role:
    Reads extracted landmark CSVs and writes a same-timeline CSV with only the
    required landmark coordinates filtered. Both study arms use this stage
    before angle calculation. Detection gaps and insufficiently long runs stay
    unchanged rather than borrowing observations across missing frames.

Notes:
    The locked orchestration uses Savitzky-Golay window 11, polynomial order 2,
    once at landmark level. Neither derived angles nor laboratory signals are
    smoothed by this module.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


KINEMATIC_LANDMARKS = (
    "LEFT_SHOULDER", "RIGHT_SHOULDER",
    "LEFT_HIP", "RIGHT_HIP", "LEFT_KNEE", "RIGHT_KNEE", "LEFT_ANKLE", "RIGHT_ANKLE",
)
COORDINATES = ("x", "y", "z")


def _valid_segments(mask):
    """Yield inclusive-start/exclusive-end ranges of contiguous true values.

    Locate uninterrupted support for independent smoothing.

    Args:
        mask (Iterable[bool]): Frame-aligned validity values.

    Yields:
        tuple[int, int]: Start-inclusive, end-exclusive bounds of each valid run.
    """
    start = None
    for index, value in enumerate(mask):
        if value and start is None:
            start = index
        elif not value and start is not None:
            yield start, index
            start = None
    if start is not None:
        yield start, len(mask)


def smooth_valid_segments(series, valid_mask, window=11, polyorder=2):
    """Smooth only valid uninterrupted runs; short runs remain unchanged.

    Filter each sufficiently long valid segment independently.

    Args:
        series (pandas.Series): One frame-aligned landmark coordinate.
        valid_mask (array-like of bool): Shared complete-landmark/detection mask.
        window (int): Odd Savitzky-Golay window length; locked default is 11.
        polyorder (int): Filter polynomial order; locked default is 2.

    Returns:
        pandas.Series: Float copy with supported runs filtered and gaps retained.
    """
    result = series.astype(float).copy()
    for start, end in _valid_segments(np.asarray(valid_mask, dtype=bool)):
        # A short run cannot support the locked window; leave it measured rather
        # than shrinking the window or joining it to data across a detection gap.
        if end - start >= window:
            result.iloc[start:end] = savgol_filter(
                result.iloc[start:end], window_length=window, polyorder=polyorder
            )
    return result


def smooth_landmarks(input_csv, output_csv, window=11, polyorder=2):
    """Apply Savitzky-Golay smoothing without crossing missing-pose gaps.

    Validate landmark completeness and preserve the full table while filtering.

    Args:
        input_csv (str or pathlib.Path): Raw landmark CSV with required coordinate
            columns.
        output_csv (str or pathlib.Path): Destination smoothed landmark CSV.
        window (int): Odd filtering window; study orchestration supplies 11.
        polyorder (int): Polynomial order smaller than the window; study value is 2.

    Returns:
        pathlib.Path: Written smoothed landmark table.

    Raises:
        ValueError: Filter settings are invalid or required landmark columns are absent.
    """
    if window < 3 or window % 2 == 0 or polyorder >= window:
        raise ValueError("window must be odd, at least 3, and greater than polyorder")

    df = pd.read_csv(input_csv)
    required = [f"{landmark}_{coord}" for landmark in KINEMATIC_LANDMARKS for coord in COORDINATES]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Landmark file is missing required columns: {sorted(missing)}")

    # Use a shared complete-coordinate mask so related joint landmarks are
    # filtered over the same temporal support.
    valid = df[required].notna().all(axis=1)
    if "pose_detected" in df.columns:
        valid &= df["pose_detected"].astype(bool)

    smoothed = df.copy()
    for column in required:
        smoothed[column] = smooth_valid_segments(df[column], valid, window, polyorder)

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    smoothed.to_csv(output_path, index=False)
    print(f"Smoothed {valid.sum()} valid landmark frames without bridging gaps -> {output_path}")
    return output_path
