"""Create a subject-balanced, camera-first summary of schema-v4 metrics.

This utility reads completed trial artifacts only.  It neither recomputes
kinematics nor changes the per-trial metrics files used for validation.


Pipeline role:
    Reporting utility over completed laboratory schema-v4 metrics.json files.
    Validates movement, identities, measurement paths, finite numbers, and
    unique subject-camera pairs, then writes camera-grouped subject means and
    diagnostic two-sample-SD outlier flags. Does not recompute kinematics.

Notes:
    Flagged observations remain included in the means. Missing statistics are
    null with explicit finite counts. Depth ratios retain distinct units and
    the lumbar proxy retains its supplementary measurement identity. Output
    writing uses the selected path; preserve existing artifacts before use.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_SCHEMA_VERSION = 4
REPORTED_STATISTICS = (
    "MAE",
    "RMSE",
    "nRMSE_percent",
    "correlation",
    "ICC",
    "mean_bias",
    "upper_loa_95",
    "lower_loa_95",
)


@dataclass(frozen=True)
class MeasurementSpec:
    """Location and reporting metadata for one normalized measurement.

    Attributes:
        name (str): Normalized reporting measurement key.
        path (tuple[str, ...]): Nested source metrics path.
        unit (str): Degrees or normalized_length_ratio.
        count_type (str): Frame or repetition unit of observation.
        source_statistics (Mapping[str, str]): Normalized-to-source statistic keys.

    Notes:
        Frozen schema metadata keeps primary, peak, depth, and supplementary fields
        explicit; it performs no unit conversion or numerical recalculation.
    """

    name: str
    path: tuple[str, ...]
    unit: str
    count_type: str
    source_statistics: Mapping[str, str]


DEGREE_STATISTICS = {
    "MAE": "MAE_degrees",
    "RMSE": "RMSE_degrees",
    "nRMSE_percent": "nRMSE_percent",
    "correlation": "correlation",
    "ICC": "ICC",
    "mean_bias": "mean_bias_degrees",
    "upper_loa_95": "upper_loa_95_degrees",
    "lower_loa_95": "lower_loa_95_degrees",
}
DEPTH_STATISTICS = {
    "MAE": "MAE",
    "RMSE": "RMSE",
    "nRMSE_percent": "nRMSE_percent",
    "correlation": "correlation",
    "ICC": "ICC",
    "mean_bias": "mean_bias",
    "upper_loa_95": "upper_loa_95",
    "lower_loa_95": "lower_loa_95",
}
PEAK_STATISTICS = {"MAE": "MAE_degrees", "RMSE": "RMSE_degrees"}

MEASUREMENT_SPECS = (
    MeasurementSpec("left_hip", ("primary_raw_mediapipe_vs_lab", "left_hip"), "degrees", "frame", DEGREE_STATISTICS),
    MeasurementSpec("right_hip", ("primary_raw_mediapipe_vs_lab", "right_hip"), "degrees", "frame", DEGREE_STATISTICS),
    MeasurementSpec("left_knee", ("primary_raw_mediapipe_vs_lab", "left_knee"), "degrees", "frame", DEGREE_STATISTICS),
    MeasurementSpec("right_knee", ("primary_raw_mediapipe_vs_lab", "right_knee"), "degrees", "frame", DEGREE_STATISTICS),
    MeasurementSpec("left_hip_peak_flexion", ("primary_raw_mediapipe_vs_lab", "left_hip", "peak_flexion_error"), "degrees", "repetition", PEAK_STATISTICS),
    MeasurementSpec("right_hip_peak_flexion", ("primary_raw_mediapipe_vs_lab", "right_hip", "peak_flexion_error"), "degrees", "repetition", PEAK_STATISTICS),
    MeasurementSpec("left_knee_peak_flexion", ("primary_raw_mediapipe_vs_lab", "left_knee", "peak_flexion_error"), "degrees", "repetition", PEAK_STATISTICS),
    MeasurementSpec("right_knee_peak_flexion", ("primary_raw_mediapipe_vs_lab", "right_knee", "peak_flexion_error"), "degrees", "repetition", PEAK_STATISTICS),
    MeasurementSpec("squat_depth", ("primary_raw_mediapipe_vs_lab", "squat_depth"), "normalized_length_ratio", "repetition", DEPTH_STATISTICS),
    MeasurementSpec("trunk_inclination", ("primary_raw_mediapipe_vs_lab", "trunk_inclination"), "degrees", "frame", DEGREE_STATISTICS),
    MeasurementSpec("lumbar_flexion_proxy", ("supplementary_mediapipe_vs_lab", "lumbar_flexion_proxy", "metrics"), "degrees", "frame", DEGREE_STATISTICS),
)


def _camera_sort_key(camera: str) -> tuple[int, str]:
    """Sort numbered cameras numerically while placing other names afterward.

    Args:
        camera (str): Camera identifier, usually Cam followed by digits.

    Returns:
        tuple: Numeric suffix (or infinity) followed by the original camera name.
    """
    suffix = camera.removeprefix("Cam")
    return (int(suffix), camera) if suffix.isdigit() else (math.inf, camera)


def _mapping_at_path(document: Mapping[str, Any], path: Sequence[str], source: Path) -> Mapping[str, Any]:
    """Validate a required nested metrics object with source-file context.

    Args:
        document (Mapping[str, Any]): Parsed metrics document.
        path (Sequence[str]): Required nested object keys.
        source (pathlib.Path): Source filename used in errors.

    Returns:
        Mapping[str, Any]: Object at the required path.

    Raises:
        ValueError: A path component is missing or the resulting value is not an object.
    """
    value: Any = document
    for key in path:
        if not isinstance(value, Mapping) or key not in value:
            dotted_path = ".".join(path)
            raise ValueError(f"Incomplete schema-v4 metrics file {source}: missing {dotted_path}")
        value = value[key]
    if not isinstance(value, Mapping):
        raise ValueError(f"Incomplete schema-v4 metrics file {source}: {'.'.join(path)} is not an object")
    return value


def _finite_number(value: Any, source: Path, field: str) -> float | None:
    """Accept numerical data or null while rejecting boolean/non-finite values.

    Args:
        value (Any): Stored metric scalar.
        source (pathlib.Path): Input file for error messages.
        field (str): Metric field being validated.

    Returns:
        float or None: Finite converted scalar or preserved null.

    Raises:
        ValueError: Value is boolean, nonnumeric, NaN, or infinity.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"Invalid numeric value in {source}: {field} is boolean")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid numeric value in {source}: {field}={value!r}") from error
    if not math.isfinite(number):
        raise ValueError(f"Invalid numeric value in {source}: {field} must be finite or null")
    return number


def load_metrics_records(input_root: Path, movement: str) -> list[dict[str, Any]]:
    """Load and validate schema-v4 trial metrics for one movement.

    Discover completed metrics and enforce one validated record per subject-camera.

    Args:
        input_root (pathlib.Path): Directory recursively containing per-trial
            metrics.json files.
        movement (str): Movement to select; default CLI reporting is squats1.

    Returns:
        list[dict]: Subject/camera identities with normalized measurement-statistic
            mappings.

    Raises:
        FileNotFoundError: Input root is not a directory.
        ValueError: Matching metrics are absent, malformed, duplicated, wrong-schema, or
            incomplete.
    """
    if not input_root.is_dir():
        raise FileNotFoundError(f"Input root does not exist or is not a directory: {input_root}")

    records: list[dict[str, Any]] = []
    seen_trials: set[tuple[str, str]] = set()
    candidates = sorted(input_root.rglob("metrics.json"))
    for metrics_path in candidates:
        try:
            document = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Could not parse metrics file {metrics_path}: {error}") from error
        if not isinstance(document, Mapping):
            raise ValueError(f"Metrics file is not a JSON object: {metrics_path}")
        if document.get("movement") != movement:
            continue
        if document.get("schema_version") != METRICS_SCHEMA_VERSION:
            raise ValueError(
                f"Expected schema version {METRICS_SCHEMA_VERSION} for {metrics_path}, "
                f"got {document.get('schema_version')!r}"
            )
        subject, camera = document.get("subject"), document.get("camera")
        if not isinstance(subject, str) or not subject or not isinstance(camera, str) or not camera:
            raise ValueError(f"Metrics file lacks a valid subject/camera identifier: {metrics_path}")
        trial_key = (subject, camera)
        if trial_key in seen_trials:
            raise ValueError(f"Duplicate metrics records for {subject}/{camera} under {input_root}")
        seen_trials.add(trial_key)

        normalized: dict[str, dict[str, float | None]] = {}
        for spec in MEASUREMENT_SPECS:
            block = _mapping_at_path(document, spec.path, metrics_path)
            values: dict[str, float | None] = {}
            for statistic, source_field in spec.source_statistics.items():
                if source_field not in block:
                    raise ValueError(
                        f"Incomplete schema-v4 metrics file {metrics_path}: "
                        f"missing {'.'.join(spec.path)}.{source_field}"
                    )
                values[statistic] = _finite_number(block[source_field], metrics_path, source_field)
            normalized[spec.name] = values
        records.append({"subject": subject, "camera": camera, "measurements": normalized})

    if not records:
        raise ValueError(f"No schema-v4 metrics files for movement {movement!r} found under {input_root}")
    return records


def _summary_for_statistic(
    observations: Sequence[dict[str, Any]], statistic: str, source_field: str | None,
) -> tuple[float | None, int, list[dict[str, Any]]]:
    """Return finite-value mean, count, and 2-SD diagnostic flags.

    Compute a finite subject mean and flag extremes without deleting them.

    Args:
        observations (Sequence[dict]): Subject identifiers and validated measurement
            values.
        statistic (str): Normalized statistic key to summarize.
        source_field (str or None): Source metric name; None marks an unsupported
            statistic.

    Returns:
        tuple[float or None, int, list[dict]]: Mean, finite subject count, and
            diagnostic outlier records.
    """
    if source_field is None:
        return None, 0, []
    values = [(item["subject"], item["values"][statistic]) for item in observations]
    finite_values = [(subject, value) for subject, value in values if value is not None]
    count = len(finite_values)
    if not count:
        return None, 0, []

    numeric_values = [value for _, value in finite_values]
    mean = statistics.fmean(numeric_values)
    outliers: list[dict[str, Any]] = []
    # Use the existing minimum support for a sample-SD diagnostic; these
    # flags describe unusual observations and do not exclude them from means.
    if count >= 3:
        standard_deviation = statistics.stdev(numeric_values)
        if standard_deviation > 0.0:
            lower_threshold = mean - 2.0 * standard_deviation
            upper_threshold = mean + 2.0 * standard_deviation
            for subject, value in finite_values:
                if value < lower_threshold or value > upper_threshold:
                    outliers.append({
                        "subject": subject,
                        "metric": source_field,
                        "value": value,
                        "threshold_sd": 2.0,
                        "mean": mean,
                        "standard_deviation": standard_deviation,
                        "lower_threshold": lower_threshold,
                        "upper_threshold": upper_threshold,
                    })
    # Return the mean computed from all finite subjects, including flagged
    # values; outlier removal would change the locked aggregate policy.
    return mean, count, outliers


def build_camera_grouped_summary(records: Sequence[dict[str, Any]], movement: str) -> dict[str, Any]:
    """Build the JSON-ready camera-first report without writing it.

    Assemble camera-first reporting with explicit units and finite subject counts.

    Args:
        records (Sequence[dict]): Validated normalized records from
            load_metrics_records.
        movement (str): Movement identifier carried into report provenance.

    Returns:
        dict: JSON-ready schema-v4 camera summary and flag-only outlier policy.
    """
    by_camera: dict[str, dict[str, Any]] = {}
    for camera in sorted({record["camera"] for record in records}, key=_camera_sort_key):
        camera_records = sorted(
            (record for record in records if record["camera"] == camera), key=lambda record: record["subject"]
        )
        measurements: list[dict[str, Any]] = []
        for spec in MEASUREMENT_SPECS:
            observations = [
                {"subject": record["subject"], "values": record["measurements"][spec.name]}
                for record in camera_records
            ]
            entry: dict[str, Any] = {
                "measurement": spec.name,
                "unit": spec.unit,
                "count_type": spec.count_type,
                "subject_count": len(observations),
            }
            outliers: list[dict[str, Any]] = []
            for statistic in REPORTED_STATISTICS:
                mean, count, statistic_outliers = _summary_for_statistic(
                    observations, statistic, spec.source_statistics.get(statistic)
                )
                entry[f"mean_subject_{statistic}"] = mean
                entry[f"subject_count_{statistic}"] = count
                outliers.extend(statistic_outliers)
            entry["outliers"] = outliers
            measurements.append(entry)
        by_camera[camera] = {"subject_count": len(camera_records), "measurements": measurements}

    return {
        "movement": movement,
        "metrics_schema_version": METRICS_SCHEMA_VERSION,
        "grouping_type": "by_camera",
        "outlier_method": "standard_deviation_2x",
        "outlier_policy": "flag_only_included_in_subject_balanced_means",
        "by_camera": by_camera,
    }


def write_camera_grouped_summary(input_root: Path, movement: str, output: Path) -> Path:
    """Load records and write a strict JSON report with no non-finite values.

    Validate inputs and serialize the camera report with strict numerical JSON.

    Args:
        input_root (pathlib.Path): Root of completed trial metrics.
        movement (str): Movement to select.
        output (pathlib.Path): Destination JSON; caller must preserve earlier artifacts.

    Returns:
        pathlib.Path: Written summary file.

    Raises:
        ValueError: Input validation or strict JSON serialization fails.
        OSError: Input or destination is inaccessible.
    """
    summary = build_camera_grouped_summary(load_metrics_records(input_root, movement), movement)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return output


def parse_args() -> argparse.Namespace:
    """Read camera-summary CLI paths and movement selection.

    Returns:
        argparse.Namespace: Parsed input_root, movement, and optional output.

    Raises:
        SystemExit: Command-line parsing fails.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "lab_validation" / "v4" / "squats1",
        help="Root recursively containing schema-v4 metrics.json trial artifacts.",
    )
    parser.add_argument("--movement", default="squats1", help="Movement identifier to aggregate.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination JSON summary path (defaults to the selected movement name under v4/batches).",
    )
    return parser.parse_args()


def main() -> None:
    """Write the selected camera report and print its destination.

    Returns:
        None. Executes validated summary construction and serialization.
    """
    args = parse_args()
    output_path = args.output or (
        PROJECT_ROOT / "outputs" / "lab_validation" / "v4" / "batches" /
        f"{args.movement}_camera_grouped_summary.json"
    )
    output = write_camera_grouped_summary(args.input_root, args.movement, output_path)
    print(f"Wrote camera-grouped schema-v4 summary -> {output}")


if __name__ == "__main__":
    main()
