"""Copy locked N=21 smartphone report scalars without running pipeline code.

Run directly with ``python -B src/smartphone_experiments/extract_summary_stats.py``.
Inputs are opened read-only. The only runtime writes are two new JSON files in
outputs/publication_summary; an existing destination is always refused.
Environmental errors describe agreement with within-subject baselines, not
laboratory validity. No statistics are calculated or values rounded here.


Pipeline role:
    Standalone standard-library publication export for the locked N=21 reports.
    Reads repeatability.json and robustness.json for participant1-participant21
    without importing analysis modules. Validates stored scalars and copies
    them exactly into cohort_icc_results.json and participant_metrics.json in
    a newly created outputs/publication_summary directory.

Notes:
    This is selection and serialization, not recomputation. Cohort ICC objects
    must agree across all participant reports. Nulls, units, counts, geometry,
    normalization, and review provenance are retained; no values are rounded.
"""

import json
import math
import sys
from pathlib import Path


PARTICIPANTS = tuple(f"participant{i}" for i in range(1, 22))
GEOMETRIES = ("straight_on", "45_degree")
NORMALIZATIONS = ("peak_anchored", "uniform_time")
MEASUREMENTS = (
    "right_knee", "left_knee", "right_hip", "left_hip",
    "trunk_inclination", "squat_depth",
)
ERROR_METRICS = ("MAE", "RMSE", "outside_baseline_sd_fraction")
REVIEW_FIELDS = ("review_flag", "review_reason")


class InputError(ValueError):
    """An input report does not supply the expected locked-report fields.

    Pipeline role:
        ValueError subclass for missing or invalid locked-report fields. Helpers
        include the source file and JSON key/index path in the message so audit
        failures can be traced to the stored report without recalculating data.
    """


def _fail(source, path, message):
    """Raise a validation error with the exact source and nested field location.

    Args:
        source (pathlib.Path): Input file that failed validation.
        path (tuple): Nested object keys or list indices identifying the failure.
        message (str): Specific validation problem.

    Returns:
        None. Always raises InputError.

    Raises:
        InputError: Always, with source and JSON path context.
    """
    location = "$" + "".join(f"[{part!r}]" for part in path)
    raise InputError(f"{source}: {location}: {message}")


def _get(data, path, source):
    """Read a required field without silently substituting a default.

    Args:
        data (dict): Loaded saved report to inspect.
        path (tuple): Required nested JSON key path.
        source (pathlib.Path): Input file named in validation errors.

    Returns:
        object: Stored value at path, unchanged.

    Raises:
        InputError: A required object or nested key is missing.
    """
    value = data
    for index, key in enumerate(path):
        if not isinstance(value, dict) or key not in value:
            _fail(source, path[:index + 1], "missing required field")
        value = value[key]
    return value


def _object(data, path, source, required=()):
    """Validate an object and its required keys without changing its contents.

    Args:
        data (dict): Loaded saved report to inspect.
        path (tuple): Required nested JSON key path.
        source (pathlib.Path): Input file named in validation errors.
        required (tuple): Required direct child keys; additional keys are retained.

    Returns:
        dict: Original object at path.

    Raises:
        InputError: Path is missing, value is not an object, or required keys are
            absent.
    """
    value = _get(data, path, source)
    if not isinstance(value, dict):
        _fail(source, path, "expected an object")
    for key in required:
        _get(data, path + (key,), source)
    return value


def _fields(data, path, source, names):
    """Copy selected stored fields with their original values.

    Args:
        data (dict): Loaded saved report to inspect.
        path (tuple): Required nested JSON key path.
        source (pathlib.Path): Input file named in validation errors.
        names (tuple): Direct child field names to select.

    Returns:
        dict: Selected field names mapped to unchanged source values.

    Raises:
        InputError: A selected field is missing.
    """
    return {name: _get(data, path + (name,), source) for name in names}


def _number(data, path, source):
    """Validate finite numerical scalars or explicit null without coercion.

    Args:
        data (dict): Loaded saved report to inspect.
        path (tuple): Required nested JSON key path.
        source (pathlib.Path): Input file named in validation errors.

    Returns:
        int, float, or None: Exact stored scalar; booleans are rejected.

    Raises:
        InputError: Field is missing or is neither finite numeric data nor null.
    """
    value = _get(data, path, source)
    if value is not None and type(value) not in (int, float):
        _fail(source, path, "expected a finite number or null")
    if isinstance(value, float) and not math.isfinite(value):
        _fail(source, path, "expected a finite number or null")
    return value


def _count(data, path, source):
    """Require a nonnegative integer count and reject boolean substitutes.

    Args:
        data (dict): Loaded saved report to inspect.
        path (tuple): Required nested JSON key path.
        source (pathlib.Path): Input file named in validation errors.

    Returns:
        int: Exact stored nonnegative count.

    Raises:
        InputError: Field is missing or is not a nonnegative integer.
    """
    value = _get(data, path, source)
    if type(value) is not int or value < 0:
        _fail(source, path, "expected a nonnegative integer count")
    return value


def _finite_json(value, source, path=()):
    """Recursively reject non-finite numerical values before publication copying.

    Args:
        value (object): Parsed JSON value or subtree.
        source (pathlib.Path): File used for error context.
        path (tuple): Current nested key/index path; empty at the root.

    Returns:
        None. Validates without mutating value.

    Raises:
        InputError: A float is NaN or infinity anywhere in the tree.
    """
    if isinstance(value, dict):
        for key, child in value.items():
            _finite_json(child, source, path + (key,))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _finite_json(child, source, path + (index,))
    elif isinstance(value, float) and not math.isfinite(value):
        _fail(source, path, "non-finite JSON number")


def _load(source, participant, analysis_type):
    """Read and validate one locked participant report using read-only file access.

    Args:
        source (pathlib.Path): Statistical report JSON.
        participant (str): Expected participant identity.
        analysis_type (str): Expected schema-v1 analysis type.

    Returns:
        dict: Parsed report with finite-number and identity checks complete.

    Raises:
        InputError: File cannot be read/parsed or identity/schema/finite-number
            validation fails.
    """
    try:
        with source.open("r", encoding="utf-8") as stream:
            data = json.load(stream)
    except (OSError, ValueError) as error:
        _fail(source, (), str(error))
    _finite_json(data, source)
    _object(data, (), source)
    for key, expected in (
        ("participant", participant), ("schema_version", 1),
        ("analysis_type", analysis_type),
    ):
        if _get(data, (key,), source) != expected:
            _fail(source, (key,), f"expected {expected!r}")
    return data


def extract_participant(repeatability, robustness, repeatability_path, robustness_path):
    """Select stored values only; callers supply report objects and source paths.

    Copy reliability, peak kinematics, and environmental-error scalars.

    Args:
        repeatability (dict): Loaded and identity-validated repeatability report.
        robustness (dict): Loaded and identity-validated robustness report.
        repeatability_path (pathlib.Path): Repeatability source for field-level error
            messages.
        robustness_path (pathlib.Path): Robustness source for field-level error
            messages.

    Returns:
        dict: Selected stored values grouped as reliability, kinematics, and
            environmental_error.

    Raises:
        InputError: Required fields, counts, numerical values, or baseline geometry are
            invalid.
    """
    r, b = repeatability, robustness
    rp, bp = repeatability_path, robustness_path
    result = {"reliability": {}, "kinematics": {}, "environmental_error": {}}
    groups = _object(r, ("baseline_groups",), rp, GEOMETRIES)
    for geometry in groups:
        base = ("baseline_groups", geometry)
        reliability = _fields(r, base, rp, (
            "baseline_trials", "expected_repetitions", "available_repetitions",
        ) + REVIEW_FIELDS)
        for field in ("expected_repetitions", "available_repetitions"):
            _count(r, base + (field,), rp)
        reliability["normalizations"] = {}
        methods = _object(r, base + ("waveforms",), rp, NORMALIZATIONS)
        for normalization in methods:
            method = base + ("waveforms", normalization)
            measurements = _object(r, method, rp, MEASUREMENTS)
            selected = {}
            for measurement in measurements:
                path = method + (measurement,)
                item = _fields(r, path, rp, ("unit",) + REVIEW_FIELDS)
                item["CMC"] = _fields(r, path + ("CMC",), rp, (
                    "value", "repetition_count", "phase_point_count", "reason",
                ))
                _number(r, path + ("CMC", "value"), rp)
                for field in ("repetition_count", "phase_point_count"):
                    _count(r, path + ("CMC", field), rp)
                selected[measurement] = item
            reliability["normalizations"][normalization] = selected
        result["reliability"][geometry] = reliability

        peaks = _object(r, base + ("peaks",), rp, MEASUREMENTS)
        result["kinematics"][geometry] = {}
        for measurement in peaks:
            path = base + ("peaks", measurement)
            item = _fields(r, path, rp, ("unit",) + REVIEW_FIELDS)
            summary = path + ("all_baseline_repetitions",)
            item.update(_fields(r, summary, rp, ("mean", "sd", "count")))
            for field in ("mean", "sd"):
                _number(r, summary + (field,), rp)
            _count(r, summary + ("count",), rp)
            result["kinematics"][geometry][measurement] = item

    conditions = _object(b, ("conditions",), bp)
    if not conditions:
        _fail(bp, ("conditions",), "expected recorded conditions")
    for condition in conditions:
        base = ("conditions", condition)
        item = _fields(b, base, bp, (
            "baseline_group", "status", "accepted_repetitions",
            "expected_repetitions", "baseline_repetitions",
        ) + REVIEW_FIELDS)
        if item["baseline_group"] not in groups:
            _fail(bp, base + ("baseline_group",), "unknown baseline geometry")
        for field in ("accepted_repetitions", "expected_repetitions", "baseline_repetitions"):
            _count(b, base + (field,), bp)
        item["methods"] = {}
        methods = _object(b, base + ("methods",), bp, NORMALIZATIONS)
        for normalization in methods:
            method = base + ("methods", normalization)
            measurements = _object(b, method, bp, MEASUREMENTS)
            item["methods"][normalization] = {}
            for measurement in measurements:
                path = method + (measurement,)
                scalar = _fields(b, path, bp, ("unit",) + REVIEW_FIELDS)
                for metric in ERROR_METRICS:
                    scalar[metric] = {
                        "mean": _number(b, path + (metric, "mean"), bp),
                        "count": _count(b, path + (metric, "count"), bp),
                    }
                item["methods"][normalization][measurement] = scalar
        result["environmental_error"][condition] = item
    return result


def build_summaries(input_root):
    """Read exactly the 42 N=21 reports and return the two output payloads.

    Select the full fixed cohort while requiring identical saved cohort ICC objects.

    Args:
        input_root (pathlib.Path): Statistical root containing participant1 through
            participant21.

    Returns:
        tuple[dict, dict]: Shared cohort ICC object and participant-keyed selected
            metrics.

    Raises:
        InputError: Any of the 42 reports is absent/invalid or cohort ICC objects
            differ.
    """
    cohort = None
    participants = {}
    for participant in PARTICIPANTS:
        rp = input_root / participant / "repeatability.json"
        bp = input_root / participant / "robustness.json"
        repeatability = _load(rp, participant, "intrasession_repeatability")
        robustness = _load(bp, participant, "environmental_robustness")
        icc = _object(repeatability, ("cohort_peak_icc",), rp, GEOMETRIES)
        for geometry in icc:
            path = ("cohort_peak_icc", geometry)
            for measurement in _object(repeatability, path, rp, MEASUREMENTS):
                _number(repeatability, path + (measurement, "ICC_A1"), rp)
                _count(repeatability, path + (measurement, "participant_count"), rp)
        if cohort is None:
            cohort = icc
        # Each report repeats the same cohort object; disagreement is a source
        # inconsistency, not a reason to average or select a different ICC.
        elif icc != cohort:
            _fail(rp, ("cohort_peak_icc",), "differs from participant1")
        participants[participant] = extract_participant(repeatability, robustness, rp, bp)
    return cohort, participants


def write_summaries(output_root, cohort, participants):
    """Serialize before creating a new directory; never replace existing files.

    Serialize both payloads before exclusively creating publication destinations.

    Args:
        output_root (pathlib.Path): Absent publication-summary directory; parent must
            exist.
        cohort (dict): Previously selected cohort ICC object.
        participants (dict): Previously selected participant scalar summaries.

    Returns:
        None. Creates the directory and its two JSON files.

    Raises:
        FileExistsError: Output directory or an exclusively opened destination already
            exists.
        ValueError: Strict JSON serialization encounters a non-finite value.
        OSError: Destination creation or writing fails.
    """
    payloads = {
        "cohort_icc_results.json": cohort,
        "participant_metrics.json": participants,
    }
    serialized = {
        name: json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        for name, payload in payloads.items()
    }
    # Refuse an existing publication directory so an export cannot silently
    # replace values already reviewed for manuscript use.
    output_root.mkdir(exist_ok=False)
    for name, content in serialized.items():
        with (output_root / name).open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(content)


def main():
    """Export the fixed cohort or report a validation/preservation failure.

    Returns:
        int: Zero after successful export, otherwise one with an error on stderr.
    """
    repository = Path(__file__).resolve().parents[2]
    destination = repository / "outputs" / "publication_summary"
    try:
        if destination.exists():
            raise FileExistsError(f"Refusing existing destination: {destination}")
        cohort, participants = build_summaries(repository / "outputs" / "statistical_analysis")
        write_summaries(destination, cohort, participants)
    except (InputError, OSError, ValueError) as error:
        print(f"Summary extraction failed: {error}", file=sys.stderr)
        return 1
    print(f"Extracted {len(participants)} participants into {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
