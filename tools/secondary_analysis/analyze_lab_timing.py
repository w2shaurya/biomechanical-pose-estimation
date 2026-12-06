"""Versioned, prespecified timing audit of 45 saved laboratory squat pairs.

This secondary analysis never calls a production writer. ``prepare`` freezes
the original 42-pair benchmark and numerical fitting inputs; ``pilot`` fits only
Subject 2 and emits private visual evidence. Protocol v3 then audits the other
40 pairs and finalizes either a verified or blocked numerical handoff. It uses fixed interior
fitting support, amplitude-qualified events, symmetric recording boundaries,
and separate cycle-identity and strict sub-event precision checks.

Examples (paths are relative to the repository, independently of cwd)::

    .venv/Scripts/python.exe -B tools/secondary_analysis/analyze_lab_timing.py --stage prepare --output-dir outputs/validation_extensions/timing/v3
    .venv/Scripts/python.exe -B tools/secondary_analysis/analyze_lab_timing.py --stage pilot --output-dir outputs/validation_extensions/timing/v3

Review files contain ``subject``, ``reviewer``, ``evidence_sha256`` (the exact
diagnostic index checksum), and five ``views`` with camera, status (pass/fail/
ambiguous), evidence_ids, notes, and explicit per-laboratory-cycle decisions.
Import a review with another invocation of
the same stage and ``--review-file``. Numerical results are immutable; review
imports create a separate reviewed result. Audit review files contain a
``reviews`` list for the eight remaining subjects. No visual decision defaults
to pass. Numerical replay tests need neither raw TRCs nor acquisition videos.
Historical diagnostic paths are optional local-only provenance. Public replay
verifies ``public_dependencies`` without opening those diagnostic files.
"""
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sys.path.insert(0, str(_PublicPath(__file__).resolve().parents[2]))
from tools.secondary_analysis import assemble_publication_figures as PUBLIC_RELEASE

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import statistics
import sys

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import find_peaks

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
V1_ROOT = ROOT / "outputs/validation_extensions/timing"
V2_ROOT = V1_ROOT / "v2"
NUMERICAL_ROOT = V1_ROOT / "v3"
DIAGNOSTIC_ROOT = ROOT / "diagnostics/validation_extensions_timing"
SAVED_ROOT = ROOT / "outputs/lab_validation/v4/squats1"
QC_ROOT = ROOT / "outputs/secondary_analyses/lab_validation_sync_qc"
SUBJECTS = tuple(f"subject{n}" for n in (2, 3, 4, 5, 7, 8, 9, 10, 11))
CAMERAS = {"Cam0": -70, "Cam1": -45, "Cam2": 0, "Cam3": 45, "Cam4": 70}
MEASURES = ("right_knee", "left_knee", "right_hip", "left_hip", "trunk_inclination", "squat_depth")
OFFSETS = np.arange(-2.0, 2.001, 0.01)
NUMERIC_FILES = ("metrics.json", "synchronization.json", "mediapipe_landmarks.csv",
                 "mediapipe_landmarks_smoothed.csv", "mediapipe_knee_angles.csv",
                 "mediapipe_biomechanical_angles.csv", "lab_knee_angles.csv",
                 "lab_mot_biomechanical.csv", "synchronized_scoring_angles.csv",
                 "synchronized_biomechanical_scoring.csv")


def read_json(path):
    """Read strict JSON without accepting nonstandard numeric constants.

    Args:
        path (Path): Existing numerical JSON file.

    Returns:
        object: Decoded JSON value.
    """
    def reject(value):
        """Reject a nonstandard JSON constant rather than silently loading it."""
        raise ValueError(f"Nonstandard JSON constant: {value}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject)


def clean(value):
    """Convert NumPy values to strict JSON types, preserving unavailable values.

    Args:
        value (object): Nested numerical payload.

    Returns:
        object: JSON-compatible payload with non-finite numbers represented as null.
    """
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def encoded(value):
    """Encode an unrounded numerical payload deterministically.

    Args:
        value (object): Nested JSON-compatible value.

    Returns:
        bytes: UTF-8 strict JSON with a terminal newline.
    """
    return (json.dumps(clean(value), indent=2, allow_nan=False) + "\n").encode("utf-8")


def digest(path):
    """Hash an existing file without modifying it.

    Args:
        path (Path): File to read.

    Returns:
        str: SHA-256 hexadecimal digest.
    """
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def relative(path):
    """Return a repository-relative path and reject escapes after resolution.

    Args:
        path (Path): Input or output location.

    Returns:
        str: Portable repository-relative POSIX path.
    """
    return Path(path).resolve().relative_to(ROOT).as_posix()


def resolve_output_dir(value):
    """Resolve a reproduction destination inside the numerical timing subtree.

    Args:
        value (str or Path): Absolute or repository-relative destination.

    Returns:
        Path: Resolved, contained destination.

    Raises:
        ValueError: A traversal or symlink escapes the authorized subtree.
    """
    path = Path(value)
    path = (path if path.is_absolute() else ROOT / path).resolve()
    if not path.is_relative_to(NUMERICAL_ROOT.resolve()) or not path.is_relative_to(ROOT):
        raise ValueError("Numerical destination must remain inside outputs/validation_extensions/timing/v3")
    return path


def write_new(path, payload):
    """Exclusively create one authorized numerical or diagnostic artifact.

    Args:
        path (Path): Destination inside the timing output or diagnostic subtree.
        payload (bytes): Exact bytes to create.

    Returns:
        None: Creates a file; never replaces existing bytes.

    Raises:
        FileExistsError: The filename already exists, including a symlink.
        ValueError: The destination escapes the permitted workspace subtrees.
    """
    path = Path(path)
    resolved = path.resolve()
    diagnostic_relative = resolved.relative_to(DIAGNOSTIC_ROOT.resolve()) if resolved.is_relative_to(DIAGNOSTIC_ROOT.resolve()) else None
    allowed = (resolved.is_relative_to(NUMERICAL_ROOT.resolve()) or
               (diagnostic_relative is not None and diagnostic_relative.parts and diagnostic_relative.parts[0].startswith("v3_")))
    if not allowed or not resolved.is_relative_to(ROOT):
        raise ValueError("Unauthorized timing write")
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)


def write_json(path, value):
    """Exclusively create a strict numerical JSON document.

    Args:
        path (Path): Authorized new filename.
        value (object): Numerical document.

    Returns:
        None: Writes the encoded document.
    """
    write_new(path, encoded(value))


def csv_bytes(rows):
    """Serialize heterogeneous audit rows without truncating nested records.

    Args:
        rows (list[dict]): Records with scalar or nested numerical fields.

    Returns:
        bytes: CSV; nested fields contain strict JSON strings.
    """
    import csv
    stream = io.StringIO(newline="")
    rows = clean(rows)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v, allow_nan=False) if isinstance(v, (list, dict)) else v
                         for k, v in row.items()})
    return stream.getvalue().encode("utf-8")


def classify_provenance(spec):
    """Separate required public numerical inputs from optional local evidence.

    Args:
        spec (dict): Protocol, including historical path-to-checksum mappings.

    Returns:
        dict: Copy with explicit dependency classes. No file is opened; existing
            diagnostic hashes remain historical evidence even on public clones.

    Raises:
        ValueError: A historical reference is outside outputs or diagnostics.
    """
    result = dict(spec)
    public = {}
    local = dict(spec.get("optional_local_provenance", {}))
    for field in ("v1_pilot_provenance", "v2_provenance"):
        numerical = {}
        for name, expected in spec.get(field, {}).items():
            if name.startswith("outputs/"):
                numerical[name] = expected
            elif name.startswith("diagnostics/"):
                local[name] = dict(scope="local_only", required=False,
                                   kind="file", sha256=expected)
            else:
                raise ValueError("Historical provenance must identify outputs or diagnostics")
        result[field] = numerical
        public.update(numerical)
    local[spec["diagnostic_directory"]] = dict(
        scope="local_only", required=False, kind="directory",
        purpose="Optional local visual evidence, integrity logs and runtime files")
    result.update(public_dependencies=public, optional_local_provenance=local,
                  provenance_policy=dict(
                      public_verification_requires_diagnostics=False,
                      required_checksum_mapping="public_dependencies",
                      optional_checksum_mapping="optional_local_provenance",
                      diagnostic_directory_role="optional_local_output_directory",
                      optional_local_hashes="Historical receipts only; absence never fails numerical verification"))
    return result


def verify_public_provenance(document):
    """Verify required numerical dependencies without accessing local evidence.

    Args:
        document (dict): Classified protocol or finalized handoff document.

    Returns:
        None: Raises if a required public file is missing or has changed.

    Raises:
        ValueError: Dependency classes are invalid or a public checksum differs.
    """
    if document.get("provenance_policy", {}).get("public_verification_requires_diagnostics") is not False:
        raise ValueError("Public verification must explicitly exclude diagnostic dependencies")
    public = document.get("public_dependencies")
    if not isinstance(public, dict) or not public:
        raise ValueError("Required public dependencies must be explicit")
    for name, expected in public.items():
        path = ROOT / name
        if not name.startswith("outputs/") or not path.resolve().is_relative_to(ROOT / "outputs"):
            raise ValueError("A required public dependency escapes outputs")
        if PUBLIC_RELEASE.verify_binding(relative(path), expected) != expected:
            raise ValueError(f"Required public dependency changed: {name}")
    # Validate labels only. Do not stat, open, or hash optional local references.
    for name, metadata in document.get("optional_local_provenance", {}).items():
        if (not name.startswith("diagnostics/") or metadata.get("required") is not False
                or metadata.get("scope") != "local_only"):
            raise ValueError("Diagnostic provenance must be optional and local-only")


def protocol(run_id):
    """Build the v2-informed sensitivity protocol before any v3 fitting.

    Args:
        run_id (str): Unique diagnostic run identifier.

    Returns:
        dict: Immutable rules, historical numerical seals and amendment rationale.
    """
    if not (V2_ROOT / 'protocol.json').is_file():
        spec = read_json(NUMERICAL_ROOT / 'protocol.json')
        spec.update(run_id=run_id, diagnostic_directory=relative(DIAGNOSTIC_ROOT / ('v3_' + run_id)))
        for metadata in spec['optional_local_provenance'].values():
            if metadata['kind'] == 'file': metadata['sha256'] = None
        return spec
    spec = read_json(V2_ROOT / "protocol.json")
    provenance = [V2_ROOT / name for name in (
        "protocol.json", "protocol_checksums.json", "timing_handoff.json", "timing_handoff.sha256",
        "audit_45.json", "finalize_checksums.json")]
    previous_diagnostics = ROOT / spec["diagnostic_directory"]
    local_files = [previous_diagnostics / name for name in ("audit_failure_details.csv", "results_report.md")]
    spec.update(schema_version=3, protocol_id="protocol_v3", run_id=run_id,
        diagnostic_directory=relative(DIAGNOSTIC_ROOT / ("v3_" + run_id)),
        v2_provenance={relative(path): digest(path) for path in provenance},
        optional_local_provenance={relative(path): dict(
            scope="local_only", required=False, kind="file",
            sha256=digest(path) if path.is_file() else None) for path in local_files},
        historical_implementation_sha256=read_json(V2_ROOT / "finalize_checksums.json")["implementation_sha256"],
        amendment_basis="Exploratory sensitivity analysis motivated by completed v2 results; sealed before v3 fitting; not a prospective original-study protocol",
        leading_fitting_buffer_seconds=0.50,
        support_rule="original fitting rows with video time >= 0.50 s, through unchanged original endpoint; all fixed interior rows required for every offset",
        original_fit_definition=spec["fit_definition"],
        fit_definition="first ceil(0.30*N) finite time/right-knee rows define original boundary; retain their rows with time >= 0.50 s for independent fitting",
        bottom_candidate_prominence_fraction=0.10, bottom_prominence_fraction=0.25,
        event_candidate_rule="catalogue historical 10% prominence candidates with >=1 s separation; qualify >=25% of source P95-P5 range BEFORE upright intervals/cycle IDs; retain every rejected candidate",
        maximum_bottom_residual_seconds=0.25, strict_bottom_residual_seconds=0.10,
        time_comparison_tolerance_seconds=1e-12,
        bottom_residual_rule="point-to-point abs(video_bottom + offset - lab_bottom) <= 0.25 s for identity; <=0.10 s for descriptive precision; time limits allow 1e-12 s roundoff only",
        event_completeness="every eligible qualified bottom must match uniquely; preceding/following plateaus required except proven first/last recording-boundary truncation",
        plateau_coverage_rule="intersect observed intervals with shared shifted-video/laboratory coverage; clipping descriptive; unavailable boundary gaps null",
        initial_rule="first eligible source/lab cycle only; absent preceding evidence must coincide with initial shared recording coverage with uninterrupted finite support through the bottom; never waive internal gaps or a measured excessive gap",
        terminal_rule="last eligible source/lab cycle only; absent following evidence must coincide with terminal shared recording coverage with uninterrupted finite support from the bottom; never waive internal gaps or a measured excessive gap",
        tier1_rule="all eligible qualified cycles matched one-to-one in order; >=2 per pair/common across five views; r>=0.80; full interior support; five-view offset span<=0.20 s; explicit visual confirmation",
        tier2_rule="all uniquely matched bottom residuals <=0.10 s; null if no unique matches; descriptive only and never an offset-selection or rescore gate",
        cohort_gate="all three excluded Subject 2 views AND all 45 pairs pass full Tier 1 cycle identity; strict precision does not gate rescoring")
    return classify_provenance(spec)


def configure_runtime(spec):
    """Confine process-local caches and temporary files to this diagnostic run.

    Args:
        spec (dict): Saved prespecification. TIMING_DIAGNOSTIC_DIR may select a
            fresh local runtime directory without changing saved provenance.

    Returns:
        Path: Diagnostic directory for this run.
    """
    directory = ROOT / os.environ.get("TIMING_DIAGNOSTIC_DIR", spec["diagnostic_directory"])
    if (not directory.resolve().is_relative_to(DIAGNOSTIC_ROOT.resolve())
            or not directory.name.startswith("v3_") or spec.get("protocol_id") != "protocol_v3"):
        raise ValueError("Diagnostic path escapes its subtree")
    runtime = directory / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg",
                      MPLCONFIGDIR=str(runtime / "matplotlib"), TEMP=str(runtime), TMP=str(runtime))
    import tempfile
    tempfile.tempdir = str(runtime)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    return directory


def finite_segments(times, values):
    """Identify finite runs without closing missing rows or timestamp gaps.

    Args:
        times (array-like): Strictly increasing source timestamps.
        values (array-like): Source channel, including NaNs for failed frames.

    Returns:
        list[numpy.ndarray]: Original integer row indices for each valid run.
    """
    times, values = np.asarray(times, float), np.asarray(values, float)
    if len(times) != len(values) or np.any(np.diff(times) <= 0) or not np.isfinite(times).all():
        raise ValueError("Timing channels require finite, strictly increasing timestamps")
    if len(times) < 2:
        return []
    nominal = float(np.median(np.diff(times)))
    valid = np.isfinite(values)
    indices = np.flatnonzero(valid)
    cuts = np.flatnonzero((np.diff(indices) != 1) | (np.diff(times[indices]) > 1.5 * nominal)) + 1
    return [run for run in np.split(indices, cuts) if len(run)]


def bounded_interpolate(target, times, values):
    """Interpolate only inside uninterrupted finite laboratory support.

    Args:
        target (array-like): Candidate shifted video timestamps.
        times (array-like): Laboratory timestamps.
        values (array-like): Unsmoothed laboratory height values.

    Returns:
        numpy.ndarray: Interpolated values; gaps and out-of-range targets are NaN.
    """
    target, times, values = np.asarray(target, float), np.asarray(times, float), np.asarray(values, float)
    result = np.full(len(target), np.nan)
    for run in finite_segments(times, values):
        if len(run) < 2:
            continue
        within = (target >= times[run[0]]) & (target <= times[run[-1]])
        result[within] = interp1d(times[run], values[run], bounds_error=False,
                                 fill_value=np.nan, assume_sorted=True)(target[within])
    return result


def fit_fixed_support(fit, lab, spec):
    """Select an independent offset without changing the prescribed interior rows.

    Args:
        fit (dict): Prespecified interior frame IDs, time and upward-positive height.
        lab (dict): Raw laboratory time and height arrays.
        spec (dict): Locked protocol.

    Returns:
        dict: Selected offset/correlation, support identity, and all candidate rows.
            Inadmissible offsets retain their actual coverage count and reason.
    """
    times = np.asarray(fit["time"], float)
    height = np.asarray(fit["height"], float)
    count = len(times)
    sufficient = count >= spec["minimum_fitting_samples"] and times[-1] - times[0] >= spec["minimum_fitting_span_seconds"]
    rows = []
    for offset in spec["candidate_offsets_seconds"]:
        reference = bounded_interpolate(times + offset, lab["time"], lab["height"])
        valid = np.isfinite(height) & np.isfinite(reference)
        overlap = int(valid.sum())
        admissible = bool(sufficient and overlap == count)
        correlation = None
        reason = None if admissible else ("insufficient_original_fitting_support" if not sufficient else "incomplete_fixed_support")
        if admissible:
            if np.std(height) > 0 and np.std(reference) > 0:
                correlation = float(np.corrcoef(height, reference)[0, 1])
            if correlation is None or not math.isfinite(correlation):
                admissible, reason = False, "undefined_correlation"
        rows.append(dict(offset_seconds=offset, finite_overlap_count=overlap,
                         admissible=admissible, correlation=correlation, reason=reason))
    candidates = [r for r in rows if r["admissible"]]
    best = min(candidates, key=lambda r: (-r["correlation"], abs(r["offset_seconds"]), r["offset_seconds"])) if candidates else None
    return dict(independent_offset_seconds=best["offset_seconds"] if best else None,
                independent_correlation=best["correlation"] if best else None,
                fixed_support_overlap_count=count if best else 0, fitting_total=count,
                support_frame_ids=fit["frame"], support_sha256=hashlib.sha256(encoded(fit["frame"])).hexdigest(),
                candidates=rows)


def time_within(value, limit, spec):
    """Compare measured seconds using only the prespecified roundoff allowance.

    Args:
        value (float): Unrounded nonnegative temporal residual or span.
        limit (float): Scientific threshold in seconds.
        spec (dict): Sealed protocol containing the absolute numerical tolerance.

    Returns:
        bool: Whether the finite measurement is at or below the inclusive limit.
    """
    return bool(value is not None and math.isfinite(value)
                and value <= limit + spec.get("time_comparison_tolerance_seconds", 0.0))


def interior_fitting_support(fit, spec):
    """Select the fixed interior once without consulting any candidate score.

    Args:
        fit (dict): Original first-30% frame IDs, times and independent heights.
        spec (dict): Sealed leading-buffer specification.

    Returns:
        dict: Interior samples plus original/removed frame provenance.
    """
    mask = np.asarray(fit["time"], float) >= spec["leading_fitting_buffer_seconds"]
    result = dict(fit)
    for key in ("frame", "time", "height"):
        result[key] = np.asarray(fit[key])[mask].tolist()
    result.update(original_frame_ids=list(fit["frame"]),
                  removed_frame_ids=np.asarray(fit["frame"])[~mask].astype(int).tolist(),
                  original_time_range_seconds=[fit["time"][0], fit["time"][-1]])
    return result


def interval_distance(video_interval, lab_interval, offset=0.0):
    """Measure plateau separation without selecting a point inside either pause.

    Args:
        video_interval (sequence[float]): Observed start and end in video time.
        lab_interval (sequence[float]): Observed start and end in laboratory time.
        offset (float): Seconds added to the video interval.

    Returns:
        float: Zero for overlapping plateaus, otherwise their boundary distance.
    """
    a, b = video_interval
    c, d = lab_interval
    if a > b or c > d:
        raise ValueError("Reversed upright interval")
    return float(max(0.0, c - (b + offset), (a + offset) - d))


def timing_event_catalog(times, height, spec):
    """Extract audit bottoms and their contiguous observed upright intervals.

    Args:
        times (array-like): Full source timeline, retaining missing-frame gaps.
        height (array-like): Upward-positive, unmodified height channel.
        spec (dict): Prespecified audit event thresholds.

    Returns:
        dict: Qualified events and every historical candidate with its disposition.
            This detector does not define any scoring-depth baseline.
    """
    times, height = np.asarray(times, float), np.asarray(height, float)
    finite = height[np.isfinite(height)]
    if len(finite) < 3:
        return dict(events=[], candidates=[])
    excursion = float(np.percentile(finite, 95) - np.percentile(finite, 5))
    if excursion <= 0:
        return dict(events=[], candidates=[])
    events, catalog = [], []
    for run in finite_segments(times, height):
        if len(run) < 3:
            continue
        t, y = times[run], height[run]
        distance = max(1, int(np.ceil(spec["minimum_bottom_separation_seconds"] / np.median(np.diff(t)))))
        candidates, properties = find_peaks(-y, distance=distance,
            prominence=spec["bottom_candidate_prominence_fraction"] * excursion)
        accepted = []
        for j, bottom in enumerate(candidates):
            fraction = float(properties["prominences"][j] / excursion)
            qualified = fraction >= spec["bottom_prominence_fraction"]
            catalog.append(dict(candidate_id=len(catalog) + 1, bottom_time=float(t[bottom]),
                source_row=int(run[bottom]), prominence=float(properties["prominences"][j]),
                prominence_fraction=fraction, source_height_range=excursion, qualified=bool(qualified),
                reason=None if qualified else "prominence_below_0.25_source_range"))
            if qualified:
                accepted.append(int(bottom))
        # Shallow dips cannot partition the upright search into artificial cycles.
        bottoms = np.asarray(accepted, dtype=int)

        def plateau(start, end, preceding):
            """Find a contiguous upright band around an observed local maximum.

            Args:
                start (int): Inclusive index within this finite run.
                end (int): Exclusive run index.
                preceding (bool): Prefer the latest preceding or earliest following band.

            Returns:
                list[float] or None: Observed interval; no first/last-frame fallback.
            """
            peaks, _ = find_peaks(y[start:end])
            if not len(peaks):
                return None
            peaks = peaks + start
            maximum = float(np.max(y[peaks]))
            band = spec["upright_height_tolerance_fraction"] * excursion
            peaks = peaks[y[peaks] >= maximum - band]
            peak = int(peaks[-1] if preceding else peaks[0])
            left = right = peak
            # Expand only contiguous samples; separate pauses must never merge.
            while left > start and y[left - 1] >= maximum - band:
                left -= 1
            while right + 1 < end and y[right + 1] >= maximum - band:
                right += 1
            return [float(t[left]), float(t[right])]

        for i, bottom in enumerate(bottoms):
            start = int(bottoms[i - 1] + 1) if i else 0
            end = int(bottoms[i + 1]) if i + 1 < len(bottoms) else len(run)
            before = plateau(start, int(bottom), True)
            after = plateau(int(bottom) + 1, end, False)
            events.append(dict(bottom_time=float(t[bottom]), source_row=int(run[bottom]),
                               upright_interval=before, following_upright_interval=after,
                               complete=before is not None and after is not None))
    for index, event in enumerate(events, 1):
        event["cycle_id"] = index
        run = next(run for run in finite_segments(times, height) if event["source_row"] in run)
        event["initial_source_cycle"] = index == 1
        event["finite_support_from_recording_start"] = bool(run[0] == 0)
        event["terminal_source_cycle"] = index == len(events)
        event["recording_time_range_seconds"] = [float(times[0]), float(times[-1])]
        event["finite_segment_time_range_seconds"] = [float(times[run[0]]), float(times[run[-1]])]
        event["finite_support_to_recording_end"] = bool(run[-1] == len(times) - 1)
    return dict(events=events, candidates=catalog)


def timing_events(times, height, spec):
    """Return only qualified events, retaining the public detector interface.

    Args:
        times (array-like): Full source timestamps, without closing missing rows.
        height (array-like): Saved once-smoothed video or unsmoothed laboratory height.
        spec (dict): Sealed uniform event-qualification rules.

    Returns:
        list[dict]: Qualified chronological cycles with finite-support metadata.
    """
    return timing_event_catalog(times, height, spec)["events"]


def clip_interval(interval, coverage, offset=0.0):
    """Intersect an observed plateau with shared measured time support.

    Args:
        interval (sequence[float] or None): Observed source interval.
        coverage (sequence[float]): Shared laboratory time limits.
        offset (float): Seconds added to source time.

    Returns:
        list[float] or None: Nonempty closed intersection, including a singleton;
            null denotes no observed support, never a synthetic zero-gap plateau.
    """
    if interval is None:
        return None
    start, end = max(interval[0] + offset, coverage[0]), min(interval[1] + offset, coverage[1])
    return [float(start), float(end)] if start <= end else None


def boundary_following_absence(event, offset, coverage, terminal):
    """Determine whether missing following evidence is caused by the end boundary.

    Args:
        event (dict): Original detector event with finite-segment metadata.
        offset (float): Source-to-laboratory offset.
        coverage (sequence[float]): Shared measured laboratory coverage.
        terminal (bool): Whether this is the last source bottom in shared coverage.

    Returns:
        bool: True only for end truncation supported by an uninterrupted source run.
            A missing internal plateau or internal NaN run cannot use the exception.
    """
    segment = event.get("finite_segment_time_range_seconds")
    if not terminal or segment is None or segment[1] + offset < coverage[1] - 1e-12:
        return False
    following = event.get("following_upright_interval")
    if following is None:
        return bool(event.get("terminal_source_cycle") and event.get("finite_support_to_recording_end"))
    return following[0] + offset > coverage[1]


def boundary_preceding_absence(event, offset, coverage, initial):
    """Recognize initial truncation without borrowing an internal upright state.

    Args:
        event (dict): Detector event and uninterrupted finite-segment provenance.
        offset (float): Source-to-laboratory shift in seconds.
        coverage (sequence[float]): Shared observed laboratory-time bounds.
        initial (bool): Whether this is the first source bottom in shared coverage.

    Returns:
        bool: True only when initial recording/shared coverage explains absence.
    """
    segment = event.get("finite_segment_time_range_seconds")
    if not initial or segment is None or segment[0] + offset > coverage[0] + 1e-12:
        return False
    preceding = event.get("upright_interval")
    if preceding is None:
        return bool(event.get("initial_source_cycle") and event.get("finite_support_from_recording_start"))
    return preceding[1] + offset < coverage[0]


def match_cycles(video_events, lab_events, offset, coverage, spec):
    """Verify unique ordered cycle identities after the offset is irrevocably fit.

    Args:
        video_events (list[dict]): Observed video height events.
        lab_events (list[dict]): Independently observed laboratory events.
        offset (float): Selected fitting-only offset.
        coverage (sequence[float]): Shared full-trajectory laboratory time bounds.
        spec (dict): Locked point and interval thresholds.

    Returns:
        dict: Complete matching evidence, residuals, unmatched events and reasons.
    """
    # Admission uses observed bottoms, not containment of an entire standing pause.
    videos = [e for e in video_events if coverage[0] <= e["bottom_time"] + offset <= coverage[1]]
    labs = [e for e in lab_events if coverage[0] <= e["bottom_time"] <= coverage[1]]
    matches, reasons = [], []
    used = []
    for event in videos:
        comparisons = []
        for lab in labs:
            bottom = abs(event["bottom_time"] + offset - lab["bottom_time"])
            vp = clip_interval(event["upright_interval"], coverage, offset)
            lp = clip_interval(lab["upright_interval"], coverage)
            vf = clip_interval(event["following_upright_interval"], coverage, offset)
            lf = clip_interval(lab["following_upright_interval"], coverage)
            upright = interval_distance(vp, lp) if vp is not None and lp is not None else None
            following = interval_distance(vf, lf) if vf is not None and lf is not None else None
            terminal = bool(videos and labs and event is videos[-1] and lab is labs[-1])
            missing_sources = []
            if vf is None:
                missing_sources.append(boundary_following_absence(event, offset, coverage, terminal))
            if lf is None:
                missing_sources.append(boundary_following_absence(lab, 0.0, coverage, terminal))
            truncated = bool(missing_sources and all(missing_sources))
            initial = bool(videos and labs and event is videos[0] and lab is labs[0])
            missing_preceding = []
            if vp is None:
                missing_preceding.append(boundary_preceding_absence(event, offset, coverage, initial))
            if lp is None:
                missing_preceding.append(boundary_preceding_absence(lab, 0.0, coverage, initial))
            preceding_truncated = bool(missing_preceding and all(missing_preceding))
            failures = []
            if not time_within(bottom, spec["maximum_bottom_residual_seconds"], spec):
                failures.append("bottom_residual_exceeds_0.25_s")
            if upright is None and not preceding_truncated:
                failures.append("missing_preceding_upright_in_shared_coverage")
            elif upright is not None and not time_within(upright, spec["maximum_upright_interval_gap_seconds"], spec):
                failures.append("preceding_upright_gap_exceeds_0.10_s")
            if following is None and not truncated:
                failures.append("missing_following_upright_not_recording_boundary")
            elif following is not None and not time_within(following, spec["maximum_upright_interval_gap_seconds"], spec):
                failures.append("following_upright_gap_exceeds_0.10_s")
            comparisons.append(dict(lab_cycle_id=lab["cycle_id"], bottom_residual_seconds=bottom,
                                    strict_0_10s_precision=time_within(bottom, spec["strict_bottom_residual_seconds"], spec),
                                    preceding_plateau_truncated_at_boundary=preceding_truncated,
                                    lab_bottom_time=lab["bottom_time"], shifted_video_bottom_time=event["bottom_time"] + offset,
                                    upright_interval_gap_seconds=upright, following_interval_gap_seconds=following,
                                    original_video_preceding=event["upright_interval"], original_lab_preceding=lab["upright_interval"],
                                    original_video_following=event["following_upright_interval"], original_lab_following=lab["following_upright_interval"],
                                    clipped_video_preceding=vp, clipped_lab_preceding=lp,
                                    clipped_video_following=vf, clipped_lab_following=lf,
                                    preceding_plateau_clipped_at_boundary=bool(
                                        (event["upright_interval"] is not None and vp != [x + offset for x in event["upright_interval"]])
                                        or lp != lab["upright_interval"]),
                                    following_plateau_clipped_at_boundary=bool(
                                        (event["following_upright_interval"] is not None and vf != [x + offset for x in event["following_upright_interval"]])
                                        or lf != lab["following_upright_interval"]),
                                    following_plateau_truncated_at_boundary=truncated,
                                    following_check="passed" if following is not None and time_within(following, spec["maximum_upright_interval_gap_seconds"], spec) else (
                                        "not_observed_at_recording_boundary" if truncated else "failed"),
                                    failure_reasons=failures, passes=not failures))
        passing = [r for r in comparisons if r["passes"]]
        unique = len(passing) == 1
        nearest = min(comparisons, key=lambda r: r["bottom_residual_seconds"]) if comparisons else None
        chosen = passing[0] if unique else nearest
        matches.append(dict(video_cycle_id=event["cycle_id"], video_bottom_time=event["bottom_time"],
                            video_upright_interval=event["upright_interval"], unique_match=unique,
                            candidate_match_count=len(passing), nearest_or_matched=chosen))
        if unique:
            used.append(passing[0]["lab_cycle_id"])
        else:
            reasons.append(f"video_cycle_{event['cycle_id']}: {'ambiguous' if passing else 'no_matching_lab_cycle'}")
            if chosen:
                reasons.extend(f"video_cycle_{event['cycle_id']}: {reason}" for reason in chosen["failure_reasons"])
    if len(used) < spec["minimum_complete_cycles"]:
        reasons.append("fewer_than_two_complete_matched_cycles")
    if used != sorted(set(used)):
        reasons.append("nonunique_or_unordered_lab_cycle_assignment")
    unmatched = sorted(set(e["cycle_id"] for e in labs) - set(used))
    if unmatched:
        reasons.append("unmatched_complete_laboratory_cycles")
    precision = [r["nearest_or_matched"]["strict_0_10s_precision"] for r in matches if r["unique_match"]]
    return dict(cycle_identity_verified=not reasons, event_cycle_assignment_verified=not reasons,
                strict_0_10s_precision=all(precision) if precision else None, lab_cycle_ids=used, matches=matches,
                unmatched_lab_cycle_ids=unmatched, complete_video_cycles=len(videos),
                complete_lab_cycles=len(labs), shared_coverage_lab_seconds=coverage, reasons=reasons,
                review_required_lab_cycle_ids=[e["cycle_id"] for e in labs],
                recording_boundary_metadata="missing initial/final boundary gaps are null; observed gaps tested; audit cycles never define scoring anchors")


def source_paths(subject, camera):
    """Identify the original numerical, marker, MOT and optional local video files.

    Args:
        subject (str): Laboratory subject identifier.
        camera (str): Cam0 through Cam4.

    Returns:
        dict[str, Path]: Exact repository-contained source paths.
    """
    folder = SAVED_ROOT / subject / camera
    acquisition = ROOT / "LabValidation_withVideos" / subject
    return {**{name: folder / name for name in NUMERIC_FILES},
            "trc": acquisition / "MarkerData/Mocap/squats1.trc",
            "mot": acquisition / "OpenSimData/Video/OpenPose_highAccuracy/2-cameras/IK/squats1.mot",
            "video": acquisition / f"VideoData/Session0/{camera}/squats1/squats1_syncdWithMocap.avi"}


def original_record(subject, camera):
    """Reconstruct original fit/scoring support while copying frozen scalars exactly.

    Args:
        subject (str): Laboratory participant.
        camera (str): Camera identifier.

    Returns:
        tuple[dict, dict]: Complete original manifest record and numerical fit input.
            Scoring anchors are copied from saved metrics; additional event windows
            are explicitly reproduced read-only from the saved scored CSV.
    """
    from src.lab_validation.compare_validation_metrics import detect_depth_repetitions
    paths = source_paths(subject, camera)
    sync, metrics = read_json(paths["synchronization.json"]), read_json(paths["metrics.json"])
    mp = pd.read_csv(paths["mediapipe_knee_angles.csv"]).sort_values("time").reset_index(drop=True)
    valid = mp.dropna(subset=["time", "right_knee_angle"])
    fit = valid.iloc[:int(np.ceil(0.30 * len(valid)))].copy()
    np.testing.assert_allclose(fit.time.iloc[[0, -1]], sync["fit_time_range_seconds"], atol=1e-12, rtol=0)
    if len(fit) != sync["fit_frame_count"]:
        raise ValueError("Original ordinal fitting count does not match saved metadata")
    bio = pd.read_csv(paths["mediapipe_biomechanical_angles.csv"])
    merged = fit[["frame", "time"]].merge(bio[["frame", "midpoint_hip_y_px"]], validate="one_to_one", how="left")
    lab = pd.read_csv(paths["lab_knee_angles.csv"]).dropna(subset=["time", "right_knee_angle"]).sort_values("time")
    target = fit.time.to_numpy() + sync["best_offset_seconds"]
    overlap = int(((target >= lab.time.iloc[0]) & (target <= lab.time.iloc[-1])).sum())
    score = pd.read_csv(paths["synchronized_biomechanical_scoring.csv"])
    if not (score.time > fit.time.iloc[-1]).all():
        raise ValueError("Original fitting/scoring overlap")
    events, rejections = detect_depth_repetitions(score)
    anchors = []
    for rep in metrics["primary_raw_mediapipe_vs_lab"]["squat_depth"]["repetitions"]:
        row = score.iloc[int(np.argmin(np.abs(score.time - rep["baseline_time_seconds"])))]
        anchors.append(dict(rep=rep["rep"], frame=int(row.frame),
                            video_time=rep["baseline_time_seconds"], lab_time=rep["baseline_lab_time_seconds"]))
    record = dict(subject=subject, participant=subject, camera=camera, view_angle_degrees=CAMERAS[camera],
                  saved_offset_seconds=sync["best_offset_seconds"], applied_offset_seconds=sync["best_offset_seconds"],
                  fitting_boundary_seconds=float(fit.time.iloc[-1]), fitting_frame_ids=fit.frame.astype(int).tolist(),
                  fitting_time_range_seconds=sync["fit_time_range_seconds"], fitting_total=len(fit),
                  original_fitting_overlap_count=overlap, scored_frame_ids=score.frame.astype(int).tolist(),
                  scored_frame_range=[int(score.frame.iloc[0]), int(score.frame.iloc[-1])],
                  scored_video_time_range_seconds=sync["score_time_range_seconds"],
                  scored_lab_time_range_seconds=[float(score.lab_time.iloc[0]), float(score.lab_time.iloc[-1])],
                  upright_anchors=anchors, scoring_depth_repetitions=metrics["primary_raw_mediapipe_vs_lab"]["squat_depth"]["repetitions"],
                  scoring_event_windows=events, scoring_event_rejections=rejections,
                  scoring_event_provenance="read-only detect_depth_repetitions(saved scoring CSV); not a saved array",
                  sources={k: relative(v) for k, v in paths.items() if k != "video"})
    return record, dict(subject=subject, camera=camera, frame=merged.frame.astype(int).tolist(),
                        time=merged.time.tolist(), height=(-merged.midpoint_hip_y_px).tolist())


def checksum_receipt(output, stage, files):
    """Freeze the bytes of a completed stage with a separate exclusive receipt.

    Args:
        output (Path): Numerical run destination.
        stage (str): Unique stage/phase name.
        files (list[Path]): Completed artifacts to seal.

    Returns:
        None: Creates one checksum receipt.
    """
    implementation = [Path(__file__), ROOT / "tools/secondary_analysis/test_lab_timing.py"]
    write_json(output / f"{stage}_checksums.json", dict(schema_version=1, stage=stage,
               files={relative(path): digest(path) for path in files},
               implementation_sha256={relative(path): digest(path) for path in implementation}))


def verify_receipt(output, stage):
    """Refuse continuation if completed numerical stage bytes have changed.

    Args:
        output (Path): Numerical run destination.
        stage (str): Receipt name.

    Returns:
        None: Raises on any missing or altered completed artifact.
    """
    receipt = read_json(output / f"{stage}_checksums.json")
    for name, expected in {**receipt["files"], **receipt.get("implementation_sha256", {})}.items():
        path = ROOT / name
        relative(path)
        if PUBLIC_RELEASE.verify_binding(relative(path), expected) != expected:
            raise ValueError(f"Completed stage changed: {name}")


def prepare(output, run_id):
    """Freeze the protocol, all inputs, benchmark manifest and numerical fixtures.

    Args:
        output (Path): Fresh numerical destination.
        run_id (str): Unique diagnostic run directory name.

    Returns:
        dict: Saved protocol; no independent alignment is fit in this stage.
    """
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Prepare requires a fresh or empty numerical directory")
    if not run_id or any(c not in "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_-" for c in run_id):
        raise ValueError("Invalid diagnostic run identifier")
    spec = protocol(run_id)
    configure_runtime(spec)
    # Seal all v2-informed amendments before computing any new v3 candidate score.
    write_json(output / "protocol.json", spec)
    checksum_receipt(output, "protocol", [output / "protocol.json"])
    from src.lab_validation.trc_angle_extraction import load_trc
    qc = read_json(QC_ROOT / "qc_exclusion_manifest.json")
    records, fixtures, inventory, lab_sources = [], [], [], {}
    hashes = {}
    for subject in SUBJECTS:
        trc_path = source_paths(subject, "Cam0")["trc"]
        trc = load_trc(trc_path)
        # These exports declare millimetres; never infer camera-derived MOT pelvis height.
        if "mm" not in trc_path.read_text(encoding="utf-8").splitlines()[2].split():
            raise ValueError("Unexpected TRC units")
        lab_sources[subject] = dict(time=trc.Time.tolist(), height=((trc.R_HJC_Y + trc.L_HJC_Y) / 2000).tolist())
        for camera in CAMERAS:
            paths = source_paths(subject, camera)
            for name, path in paths.items():
                if not path.is_file():
                    raise FileNotFoundError(path)
                relative(path)
            record, fit = original_record(subject, camera)
            records.append(record)
            fixtures.append(interior_fitting_support(fit, spec))
            saved_lab = pd.read_csv(paths["lab_mot_biomechanical.csv"])
            # Saved biomechanical CSVs can start later because the original MOT
            # join restricts their timeline. Validate at those saved timestamps;
            # independent fitting still uses the entire observed raw TRC channel.
            reference = bounded_interpolate(saved_lab.time, lab_sources[subject]["time"], lab_sources[subject]["height"])
            np.testing.assert_allclose(saved_lab.lab_hip_midpoint_y_m, reference, atol=1e-12, rtol=0, equal_nan=True)
            landmarks = pd.read_csv(paths["mediapipe_landmarks_smoothed.csv"],
                                    usecols=["frame", "LEFT_HIP_y", "RIGHT_HIP_y", "image_height"])
            height = (landmarks.LEFT_HIP_y + landmarks.RIGHT_HIP_y) * landmarks.image_height / 2
            saved_height = pd.read_csv(paths["mediapipe_biomechanical_angles.csv"]).midpoint_hip_y_px
            np.testing.assert_allclose(height, saved_height, atol=1e-12, rtol=0, equal_nan=True)
            sources = {}
            for name, path in paths.items():
                key = relative(path)
                stat = path.stat()
                if name != "video" and key not in hashes:
                    hashes[key] = digest(path)
                sources[name] = dict(path=key, size=stat.st_size, sha256=hashes.get(key),
                                     optional_for_numerical_tests=name in {"video", "trc", "mot"})
            inventory.append(dict(subject=subject, camera=camera, sources=sources))
    retained = {(r["subject"], r["camera"]) for r in qc["retained_trials"]}
    frozen = [r for r in records if (r["subject"], r["camera"]) in retained]
    if len(records) != 45 or len(frozen) != 42:
        raise ValueError("Unexpected candidate/frozen denominator")
    files = {
        "input_manifest.json": dict(schema_version=1, pairs=inventory, pair_count=45,
                                    qc_manifest_path=relative(QC_ROOT / "qc_exclusion_manifest.json"),
                                    qc_manifest_sha256=digest(QC_ROOT / "qc_exclusion_manifest.json")),
        "original_45_manifest.json": dict(schema_version=1, records=records),
        "frozen_42_manifest.json": read_json(V1_ROOT / "frozen_42_manifest.json"),
        "numerical_fixtures.json": dict(schema_version=1, fitting_inputs=fixtures, lab_sources=lab_sources,
                                        notes="Only fitting-channel samples plus shared laboratory height; no decoded images or duplicate scoring trajectories"),
    }
    support_rows = []
    for fit in fixtures:
        lab = lab_sources[fit["subject"]]
        times = np.asarray(fit["time"], float)
        counts = [int(np.isfinite(bounded_interpolate(times + offset, lab["time"], lab["height"])).sum())
                  for offset in OFFSETS if -0.500000000001 <= offset < 0]
        row = dict(subject=fit["subject"], camera=fit["camera"], original_count=len(fit["original_frame_ids"]),
                   interior_count=len(times), interior_span_seconds=float(times[-1] - times[0]),
                   interior_frame_ids=fit["frame"], removed_frame_ids=fit["removed_frame_ids"],
                   negative_grid_overlap_counts=counts,
                   wrong_cycle_minus1_34_overlap=int(np.isfinite(bounded_interpolate(times - 1.34, lab["time"], lab["height"])).sum()))
        if (len(times) < 60 or times[-1] - times[0] < 1 or not np.isfinite(fit["height"]).all()
                or any(n != len(times) for n in counts)):
            raise ValueError("Prespecified fixed interior support failed preflight")
        support_rows.append(row)
    files["fitting_support_audit.json"] = dict(schema_version=3, records=support_rows)
    for name in files:
        if (output / name).exists():
            raise FileExistsError(output / name)
    for name, value in files.items():
        write_json(output / name, value)
    if encoded(dict(schema_version=1, records=frozen, exclusion_manifest=qc)) != (V1_ROOT / "frozen_42_manifest.json").read_bytes():
        raise ValueError("Reconstructed frozen manifest differs from the preserved v1 benchmark")
    checksum_receipt(output, "prepare", [output / "protocol.json", output / "protocol_checksums.json", *[output / name for name in files]])
    return spec


def audit_pair(original, fit, lab, spec):
    """Fit and independently verify one pair without computing knee agreement.

    Args:
        original (dict): Immutable original manifest record.
        fit (dict): Frozen fitting-only independent channel.
        lab (dict): Shared unsmoothed laboratory height channel.
        spec (dict): Saved protocol.

    Returns:
        dict: Candidate profile, events, cycle checks and explicit quantitative status.
    """
    result = fit_fixed_support(fit, lab, spec)
    offset = result["independent_offset_seconds"]
    bio = pd.read_csv(ROOT / original["sources"]["mediapipe_biomechanical_angles.csv"])
    video_catalog = timing_event_catalog(bio.time, -bio.midpoint_hip_y_px, spec)
    lab_catalog = timing_event_catalog(lab["time"], lab["height"], spec)
    video_events, lab_events = video_catalog["events"], lab_catalog["events"]
    if offset is None:
        cycle = dict(cycle_identity_verified=False, lab_cycle_ids=[], matches=[], reasons=["no_admissible_offset"],
                     review_required_lab_cycle_ids=[], shared_coverage_lab_seconds=None,
                     event_cycle_assignment_verified=False, strict_0_10s_precision=None)
    else:
        coverage = [max(float(bio.time.iloc[0]) + offset, lab["time"][0]),
                    min(float(bio.time.iloc[-1]) + offset, lab["time"][-1])]
        cycle = match_cycles(video_events, lab_events, offset, coverage, spec)
    correlation = result["independent_correlation"]
    reasons = list(cycle["reasons"])
    cycle["cycle_identity_verified"] = False  # Final Tier 1 also requires the explicit five-view review.
    if correlation is None or correlation < spec["minimum_correlation"]:
        reasons.append("independent_correlation_below_0.80_or_unavailable")
    return dict(subject=original["subject"], camera=original["camera"], view_angle_degrees=original["view_angle_degrees"],
                original_saved_offset_seconds=original["saved_offset_seconds"],
                original_fitting_overlap_count=original["original_fitting_overlap_count"],
                original_fitting_total=original["fitting_total"], fitting_boundary_seconds=original["fitting_boundary_seconds"],
                **result, video_events=video_events, laboratory_events=lab_events, **cycle,
                video_bottom_candidates=video_catalog["candidates"], laboratory_bottom_candidates=lab_catalog["candidates"],
                audit_fitting_frame_ids=fit["frame"], removed_fitting_frame_ids=fit["removed_frame_ids"],
                audit_fitting_time_range_seconds=[fit["time"][0], fit["time"][-1]],
                quantitative_pair_verified=not reasons, quantitative_reasons=list(dict.fromkeys(reasons)),
                visual_review_status="pending", verified=False)


def subject_checks(rows, spec):
    """Check all-five-view consistency without changing any fitted offsets.

    Args:
        rows (list[dict]): Five numerical audit records for one subject.
        spec (dict): Locked thresholds.

    Returns:
        dict: Offset span and common laboratory identities with explicit gates.
    """
    values = [r["independent_offset_seconds"] for r in rows if r["independent_offset_seconds"] is not None]
    span = max(values) - min(values) if len(values) == 5 else None
    common = sorted(set.intersection(*(set(r["lab_cycle_ids"]) for r in rows))) if len(rows) == 5 else []
    passes = (len(rows) == 5 and span is not None and time_within(span, spec["maximum_inter_camera_span_seconds"], spec)
              and len(common) >= spec["minimum_complete_cycles"] and all(r["quantitative_pair_verified"] for r in rows))
    return dict(offset_span_seconds=span, common_lab_cycle_ids=common,
                all_five_same_cycles_verified=passes,
                cycle_identity_by_view={r["camera"]: r["lab_cycle_ids"] for r in rows})


def make_diagnostics(rows, spec, output):
    """Write five-view evidence sheets and their redistributable numeric metadata.

    Args:
        rows (list[dict]): Five separately fitted records for one laboratory subject.
        spec (dict): Sealed protocol_v3.
        output (Path): Numerical run directory for metadata only, never images.

    Returns:
        Path: Diagnostic evidence index. Following pauses and terminal endpoints
            are shown explicitly; out-of-coverage requests are not decoder failures.
    """
    import cv2
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw
    directory = configure_runtime(spec) / rows[0]["subject"]
    directory.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(5, 1, figsize=(10, 9), sharex=True)
    for ax, row in zip(axes, rows):
        paths = source_paths(row["subject"], row["camera"])
        bio = pd.read_csv(paths["mediapipe_biomechanical_angles.csv"])
        lab = pd.read_csv(paths["lab_mot_biomechanical.csv"])
        shift = row["independent_offset_seconds"]
        if shift is not None:
            y = -bio.midpoint_hip_y_px.to_numpy()
            ax.plot(bio.time + shift, (y - np.nanmean(y)) / np.nanstd(y), label="Video hip height")
            ax.axvline(row["fitting_boundary_seconds"] + shift, color="0.6", ls=":")
        else:
            ax.text(0.02, 0.8, "No estimable independent offset", transform=ax.transAxes)
        z = lab.lab_hip_midpoint_y_m.to_numpy()
        ax.plot(lab.time, (z - np.nanmean(z)) / np.nanstd(z), color="black", ls="--", label="TRC HJC height")
        ax.set_ylabel(row["camera"])
    axes[0].legend(loc="upper right", ncol=2)
    axes[-1].set_xlabel("Laboratory time (s); dotted line = original fitting boundary")
    fig.tight_layout()
    stream = io.BytesIO()
    fig.savefig(stream, format="png", dpi=130, bbox_inches=None)
    plt.close(fig)
    plot = directory / "independent_height_alignment.png"
    write_new(plot, stream.getvalue())
    coverages = [r["shared_coverage_lab_seconds"] for r in rows if r["shared_coverage_lab_seconds"]]
    common = [max(c[0] for c in coverages), min(c[1] for c in coverages)] if coverages else None
    evidence, failures, omissions = [], [], []
    lab_events = rows[0]["laboratory_events"]
    for event in lab_events:
        pre = clip_interval(event["upright_interval"], common) if common else None
        post = clip_interval(event["following_upright_interval"], common) if common else None
        canvas = Image.new("RGB", (1500, 1250), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 8), f"protocol_v3 | {rows[0]['subject']} | laboratory cycle {event['cycle_id']} | times in laboratory seconds", fill="black")
        frames = []
        for i, row in enumerate(rows):
            paths = source_paths(row["subject"], row["camera"])
            cap = cv2.VideoCapture(str(paths["video"]))
            fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
            coverage = row["shared_coverage_lab_seconds"]
            terminal = event is lab_events[-1]
            observed_pre = clip_interval(event["upright_interval"], coverage) if coverage else None
            initial = event is lab_events[0]
            times = [("recording start" if initial and not observed_pre else "preceding start",
                      observed_pre[0] if observed_pre else (coverage[0] if initial and coverage else None)),
                     ("preceding end", observed_pre[1] if observed_pre else None),
                     ("squat bottom", event["bottom_time"]),
                     ("following upright", sum(post) / 2 if post else None),
                     ("recording endpoint" if terminal else "following end",
                      coverage[1] if terminal and coverage else (post[1] if post else None))]
            try:
                for j, (label, lab_time) in enumerate(times):
                    offset = row["independent_offset_seconds"]
                    video_time = lab_time - offset if lab_time is not None and offset is not None else None
                    in_support = bool(video_time is not None and coverage and coverage[0] <= lab_time <= coverage[1])
                    frame_id = int(round(video_time * fps)) if in_support and fps > 0 else None
                    ok, frame = False, None
                    if frame_id is not None and 0 <= frame_id < count and cap.isOpened():
                        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
                        ok, frame = cap.read()
                    x, y = j * 300, 50 + i * 240
                    if ok:
                        thumb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        thumb.thumbnail((294, 202))
                        canvas.paste(thumb, (x + (300 - thumb.width) // 2, y + 32))
                    elif in_support:
                        failures.append(dict(camera=row["camera"], cycle_id=event["cycle_id"], event=label, frame=frame_id))
                        draw.text((x + 4, y + 80), "DECODING FAILED", fill="red")
                    else:
                        omissions.append(dict(camera=row["camera"], cycle_id=event["cycle_id"], event=label,
                                              reason="outside_shared_coverage_or_unobserved_interval"))
                        draw.text((x + 4, y + 80), "Not observed in shared coverage", fill="black")
                    draw.text((x + 4, y + 2), f"{row['camera']} | {label}", fill="black")
                    draw.text((x + 4, y + 16), f"lab {lab_time:.4f} / frame {frame_id}" if lab_time is not None else "No observed plateau", fill="black")
                    frames.append(dict(camera=row["camera"], event=label, lab_cycle_id=event["cycle_id"],
                                       lab_time=lab_time, video_time=video_time, frame=frame_id, fps=fps,
                                       decoded_video_time=frame_id / fps if ok else None,
                                       inside_shared_coverage=in_support, decoded=bool(ok)))
            finally:
                cap.release()
        path = directory / f"five_view_cycle_{event['cycle_id']:02d}.png"
        stream = io.BytesIO()
        canvas.save(stream, format="PNG")
        write_new(path, stream.getvalue())
        evidence.append(dict(evidence_id=f"{rows[0]['subject']}_cycle_{event['cycle_id']:02d}", lab_cycle_id=event["cycle_id"],
                             path=relative(path), sha256=digest(path), frames=frames))
    metadata = dict(schema_version=3, protocol_id="protocol_v3", subject=rows[0]["subject"], sheets=evidence,
                    common_coverage_lab_seconds=common, timing_plot=dict(path=relative(plot), sha256=digest(plot)),
                    decoding_failures=failures, descriptive_boundary_omissions=omissions)
    index = directory / "visual_evidence_index.json"
    write_json(index, metadata)
    write_json(output / "visual_evidence_metadata" / f"{rows[0]['subject']}.json", metadata)
    return index


def apply_review(rows, review, spec, evidence):
    """Validate explicit numerical per-cycle reviews without opening any images.

    Args:
        rows (list[dict]): Five numerical records with unchanged fitting results.
        review (dict): Reviewer, evidence digest, and five views with cycle decisions.
        spec (dict): Sealed protocol_v3.
        evidence (dict): Saved numerical evidence metadata; image bytes are unnecessary.

    Returns:
        list[dict]: Reviewed records. All required cycle/view decisions must pass;
            descriptive boundary omissions never create an automatic ambiguous flag.

    Raises:
        ValueError: Review IDs, evidence binding, or cycle completeness are invalid.
    """
    checks = subject_checks(rows, spec)
    subject = rows[0]["subject"]
    if review.get("subject") != subject or not review.get("reviewer") or evidence.get("subject") != subject:
        raise ValueError("Review subject/reviewer missing or inconsistent")
    if review.get("evidence_sha256") != hashlib.sha256(encoded(evidence)).hexdigest():
        raise ValueError("Review does not bind to the saved numerical visual-evidence metadata")
    views = {r["camera"]: r for r in review["views"]}
    if set(views) != set(CAMERAS) or len(review["views"]) != 5:
        raise ValueError("Review must explicitly cover all five cameras")
    sheets = {s["lab_cycle_id"]: s["evidence_id"] for s in evidence["sheets"]}
    all_visual_pass = True
    for row in rows:
        view = views[row["camera"]]
        if view.get("status") not in {"pass", "fail", "ambiguous"} or not view.get("notes"):
            raise ValueError("Missing explicit view-level visual decision/reason")
        cycles = view.get("cycles", [])
        by_cycle = {c["lab_cycle_id"]: c for c in cycles}
        if len(cycles) != len(by_cycle) or set(by_cycle) != set(sheets):
            raise ValueError("Every evidence cycle needs an explicit per-view cycle review")
        required = set(row["review_required_lab_cycle_ids"])
        for cycle_id, cycle in by_cycle.items():
            if cycle.get("status") not in {"pass", "fail", "ambiguous", "not_observable"} or not cycle.get("notes"):
                raise ValueError("Missing explicit cycle-level decision/reason")
            if sheets[cycle_id] not in cycle.get("evidence_ids", []):
                raise ValueError("Cycle review does not identify its evidence sheet")
            if cycle_id in required and cycle["status"] == "not_observable":
                raise ValueError("A required shared-coverage cycle cannot be silently omitted")
        if view["status"] == "pass" and any(by_cycle[c]["status"] != "pass" for c in required):
            raise ValueError("A view pass cannot override a missing/failed/ambiguous cycle")
        all_visual_pass &= view["status"] == "pass" and all(by_cycle[c]["status"] == "pass" for c in required)
    result = []
    for row in rows:
        view = views[row["camera"]]
        required = set(row["review_required_lab_cycle_ids"])
        failed_decode = any(r["camera"] == row["camera"] and r["cycle_id"] in required for r in evidence["decoding_failures"])
        verified = bool(row["quantitative_pair_verified"] and checks["all_five_same_cycles_verified"]
                        and all_visual_pass and view["status"] == "pass" and not failed_decode)
        reasons = list(row["quantitative_reasons"])
        if not checks["all_five_same_cycles_verified"]:
            reasons.append("five_view_quantitative_consistency_gate_failed")
        if not all_visual_pass:
            reasons.append("five_view_visual_consistency_gate_failed")
        if failed_decode:
            reasons.append("required_visual_evidence_decoding_failed")
        result.append(dict(row, visual_review_status=view["status"], visual_review=view,
                           visual_cycle_reviews=view["cycles"], all_five_visual_reviews_pass=bool(all_visual_pass),
                           reviewer=review["reviewer"], evidence_sha256=review["evidence_sha256"],
                           verified=verified, cycle_identity_verified=verified, verification_reasons=reasons))
    return result


def execute_pairs(output, spec, subjects, stage):
    """Checkpoint numerical pairs before generating grouped diagnostic evidence.

    Args:
        output (Path): Prepared numerical run.
        spec (dict): Verified immutable protocol.
        subjects (sequence[str]): Explicit subject subset for this stage.
        stage (str): Pilot or audit checkpoint prefix.

    Returns:
        list[dict]: Numerical pair records; resumes only checksum-validated completions.
    """
    fixtures = read_json(output / "numerical_fixtures.json")
    originals = read_json(output / "original_45_manifest.json")["records"]
    lookup = {(r["subject"], r["camera"]): r for r in originals}
    fits = {(r["subject"], r["camera"]): r for r in fixtures["fitting_inputs"]}
    all_rows = []
    for subject in subjects:
        rows = []
        for camera in CAMERAS:
            key = (subject, camera)
            filename = output / "pair_receipts" / f"{subject}_{camera}.json"
            seal = filename.with_suffix(".sha256.json")
            if filename.exists():
                receipt = read_json(seal)
                if receipt["sha256"] != digest(filename) or receipt["protocol_sha256"] != digest(output / "protocol.json"):
                    raise ValueError("Checkpoint bytes/protocol changed")
                row = read_json(filename)
            else:
                for source in lookup[key]["sources"].values():
                    relative(ROOT / source)
                try:
                    row = audit_pair(lookup[key], fits[key], fixtures["lab_sources"][subject], spec)
                except Exception as error:
                    # Preserve failed attempts rather than silently dropping a pair;
                    # completed pair receipts remain available for a safe resume.
                    failure = ROOT / spec["diagnostic_directory"] / "failure_receipts" / (
                        f"{subject}_{camera}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.json")
                    write_json(failure, dict(subject=subject, camera=camera, stage=stage,
                                           error_type=type(error).__name__, error=str(error)))
                    raise
                write_json(filename, row)
                write_json(seal, dict(sha256=digest(filename), protocol_sha256=digest(output / "protocol.json")))
            rows.append(row)
        index = ROOT / spec["diagnostic_directory"] / subject / "visual_evidence_index.json"
        if not index.exists():
            make_diagnostics(rows, spec, output)
        elif not (output / "visual_evidence_metadata" / f"{subject}.json").exists():
            write_new(output / "visual_evidence_metadata" / f"{subject}.json", index.read_bytes())
        all_rows.extend(rows)
    return all_rows


def run_stage(output, stage, review_file=None):
    """Execute one separately requested post-prepare stage, without chaining stages.

    Args:
        output (Path): Prepared numerical run.
        stage (str): pilot, audit or finalize.
        review_file (Path or None): Explicit recorded visual review to import.

    Returns:
        dict: Numerical stage summary suitable for console reporting.
    """
    verify_receipt(output, "prepare")
    spec = read_json(output / "protocol.json")
    directory = configure_runtime(spec)
    if stage == "finalize":
        return finalize(output, spec)
    if stage == "audit":
        verify_receipt(output, "pilot_review")
        pilot = read_json(output / "pilot_subject2_reviewed.json")
    else:
        pilot = None
    stem = "pilot_subject2" if stage == "pilot" else "audit_numerical_45"
    numerical_path = output / f"{stem}.json"
    if review_file:
        verify_receipt(output, f"{stage}_numerical")
        document = read_json(numerical_path)
        review = read_json(review_file)
        reviews = [review] if stage == "pilot" else review["reviews"]
        subjects = ["subject2"] if stage == "pilot" else list(SUBJECTS[1:])
        if {r["subject"] for r in reviews} != set(subjects) or len(reviews) != len(subjects):
            raise ValueError("Review set does not match this stage")
        rows = list(pilot["records"]) if pilot else []
        for subject in subjects:
            selected = [r for r in document["records"] if r["subject"] == subject]
            evidence = read_json(output / "visual_evidence_metadata" / f"{subject}.json")
            rows.extend(apply_review(selected, next(r for r in reviews if r["subject"] == subject), spec, evidence))
        name = "pilot_subject2_reviewed" if stage == "pilot" else "audit_45"
        summary = dict(schema_version=3, protocol_id="protocol_v3", records=rows, subjects={s: subject_checks([r for r in rows if r["subject"] == s], spec)
                       for s in dict.fromkeys(r["subject"] for r in rows)},
                       all_verified=all(r["verified"] for r in rows),
                       all_three_subject2_views_verified=all(r["verified"] for r in rows if r["subject"] == "subject2" and r["camera"] in {"Cam1", "Cam3", "Cam4"}),
                       all_45_pairs_cycle_identity_verified=len(rows) == 45 and all(r["verified"] for r in rows),
                       next_action="continue authorized audit" if stage == "pilot" else "explicit finalize invocation")
        write_json(output / f"{name}.json", summary)
        write_new(output / f"{name}.csv", csv_bytes([{k: v for k, v in r.items() if k not in {"candidates", "video_events", "laboratory_events"}} for r in rows]))
        checksum_receipt(output, f"{stage}_review", [output / f"{name}.json", output / f"{name}.csv"])
        return dict(stage=stage, phase="reviewed", count=len(rows), all_verified=summary["all_verified"], next_action=summary["next_action"])
    if numerical_path.exists():
        raise FileExistsError("Numerical stage already complete; supply --review-file to import an inspection")
    receipt = read_json(directory / "component_tests.json")
    if receipt.get("tests_run") != 62 or not receipt.get("passed"):
        raise ValueError("All 62 existing component tests must pass before fitting")
    # Verify saved numerical source bytes before using a checkpoint or new fit.
    inventory = read_json(output / "input_manifest.json")
    seen = set()
    for pair in inventory["pairs"]:
        for name, item in pair["sources"].items():
            if name == "video" or item["path"] in seen:
                continue
            seen.add(item["path"])
            if digest(ROOT / item["path"]) != item["sha256"]:
                raise ValueError(f"Source changed: {item['path']}")
    rows = execute_pairs(output, spec, ["subject2"] if stage == "pilot" else SUBJECTS[1:], stage)
    if pilot:
        rows = list(pilot["records"]) + rows
    document = dict(schema_version=3, protocol_id="protocol_v3", records=rows,
                    subjects={s: subject_checks([r for r in rows if r["subject"] == s], spec)
                              for s in dict.fromkeys(r["subject"] for r in rows)}, visual_review_required=True)
    write_json(numerical_path, document)
    numerical_files = [numerical_path, *sorted((output / "visual_evidence_metadata").glob("*.json")),
                       *sorted((output / "pair_receipts").glob("*.json"))]
    checksum_receipt(output, f"{stage}_numerical", numerical_files)
    return dict(stage=stage, phase="numerical", count=len(rows), diagnostics=spec["diagnostic_directory"],
                next_action="inspect contact sheets and import explicit per-cycle/per-view review")


def rescore(original, offset):
    """Reproduce locked raw scoring definitions in memory with a new offset.

    Args:
        original (dict): Frozen original record and source paths.
        offset (float): Independently verified offset.

    Returns:
        tuple[dict, dict]: Corrected manifest record and primary raw metrics.
            No trajectory files or per-pair production plots are written.
    """
    from src.lab_validation.compare_validation_metrics import (
        TIME_SERIES_MEASUREMENTS, PEAK_FLEXION_MEASUREMENTS, _metrics,
        _interpolate_without_extrapolation, detect_depth_repetitions,
        calculate_squat_depth_metrics, calculate_peak_flexion_metrics,
    )
    paths = {k: ROOT / v for k, v in original["sources"].items()}
    mp = pd.read_csv(paths["mediapipe_knee_angles.csv"]).sort_values("time")
    lab = pd.read_csv(paths["lab_knee_angles.csv"])
    lab_right = lab.dropna(subset=["time", "right_knee_angle"])
    score = mp.loc[mp.time > original["fitting_boundary_seconds"]].copy()
    score["lab_time"] = score.time + offset
    score = score.loc[score.lab_time.between(lab_right.time.min(), lab_right.time.max())]
    score = score.rename(columns={f"{side}_knee_angle": f"{side}_knee_angle_mediapipe" for side in ("right", "left")})
    for side in ("right", "left"):
        score[f"{side}_knee_angle_lab"] = _interpolate_without_extrapolation(score.lab_time, lab, f"{side}_knee_angle")
    # The locked pipeline serializes synchronized knees before its scoring-table
    # join. Reproduce that floating-point parsing boundary in memory, so a replay
    # of a saved offset retains even very small reference-range/nRMSE differences.
    knee_columns = ["frame", "time", "lab_time", "right_knee_angle_mediapipe", "left_knee_angle_mediapipe",
                    "right_knee_angle_lab", "left_knee_angle_lab"]
    score = pd.read_csv(io.StringIO(score[knee_columns].to_csv(index=False)))
    bio = pd.read_csv(paths["mediapipe_biomechanical_angles.csv"])
    columns = ["frame", "right_hip_angle", "left_hip_angle", "trunk_inclination", "midpoint_hip_y_px", "midpoint_ankle_y_px"]
    score = score.merge(bio[columns], on="frame", how="left", validate="one_to_one")
    score = score.rename(columns={k: f"{k}_mediapipe" for k in ("right_hip_angle", "left_hip_angle", "trunk_inclination")})
    lab_bio = pd.read_csv(paths["lab_mot_biomechanical.csv"])
    for side in ("right", "left"):
        score[f"{side}_hip_angle_lab"] = _interpolate_without_extrapolation(score.lab_time, lab, f"{side}_hip_angle")
    for source, destination in (("trunk_inclination", "trunk_inclination_lab"), ("lab_hip_midpoint_y_m", "lab_hip_midpoint_y_m"),
                                ("lab_ankle_midpoint_y_m", "lab_ankle_midpoint_y_m")):
        score[destination] = _interpolate_without_extrapolation(score.lab_time, lab_bio, source)
    score = score.reset_index(drop=True)
    if len(score) < 3:
        raise ValueError("Insufficient corrected held-out support")
    events, rejected = detect_depth_repetitions(score)
    primary = {}
    for name, (predicted, reference, _) in TIME_SERIES_MEASUREMENTS.items():
        primary[name] = _metrics(score[predicted], score[reference])
        if name in PEAK_FLEXION_MEASUREMENTS:
            primary[name]["peak_flexion_error"] = calculate_peak_flexion_metrics(score, name, events)
    primary["squat_depth"] = calculate_squat_depth_metrics(score, events, rejected)
    anchors = [dict(rep=r["rep"], video_time=r["baseline_time_seconds"], lab_time=r["baseline_lab_time_seconds"],
                    frame=int(score.iloc[np.argmin(np.abs(score.time - r["baseline_time_seconds"]))].frame))
               for r in primary["squat_depth"]["repetitions"]]
    corrected = dict(original, applied_offset_seconds=offset, scored_frame_ids=score.frame.astype(int).tolist(),
                     scored_frame_range=[int(score.frame.iloc[0]), int(score.frame.iloc[-1])],
                     scored_video_time_range_seconds=[float(score.time.iloc[0]), float(score.time.iloc[-1])],
                     scored_lab_time_range_seconds=[float(score.lab_time.iloc[0]), float(score.lab_time.iloc[-1])],
                     upright_anchors=anchors, scoring_event_windows=events, scoring_event_rejections=rejected,
                     scoring_depth_repetitions=primary["squat_depth"]["repetitions"],
                     scoring_event_provenance="same locked detector, read-only corrected in-memory scoring table")
    return corrected, primary


def cohort_summaries(records):
    """Calculate camera-balanced raw metrics and equal-subject paired contrasts.

    Args:
        records (list[dict]): Subject, camera and primary metric dictionaries.

    Returns:
        dict: Camera-balanced means, denominators, individual contrasts and summaries.
    """
    fields = ("MAE", "RMSE", "nRMSE_percent", "correlation", "ICC", "mean_bias", "lower_loa_95", "upper_loa_95")

    def average(values):
        """Average only finite observations with explicit empty-cell nulls."""
        finite = [float(v) for v in values if v is not None and np.isfinite(v)]
        return statistics.fmean(finite) if finite else None

    def value(record, measurement, field):
        """Read a unit-aware original raw metric without changing its value."""
        suffix = "_degrees" if measurement != "squat_depth" and field in {"MAE", "RMSE", "mean_bias", "lower_loa_95", "upper_loa_95"} else ""
        return record["primary"][measurement][field + suffix]

    pooled, pairs, summaries = [], [], []
    lookup = {(r["subject"], r["camera"]): r for r in records}
    for measurement in MEASURES:
        components = [{"camera": c, "trial_count": sum(r["camera"] == c for r in records),
                       **{f: average([value(r, measurement, f) for r in records if r["camera"] == c]) for f in fields}}
                      for c in CAMERAS]
        pooled.append(dict(measurement=measurement, components=components,
                           camera_valid_trial_counts={c: {f: sum(value(r, measurement, f) is not None for r in records if r["camera"] == c) for f in fields} for c in CAMERAS},
                           **{f: average([r[f] for r in components]) for f in fields}))
        for camera in ("Cam0", "Cam1", "Cam3", "Cam4"):
            selected = []
            for subject in SUBJECTS:
                if (subject, "Cam2") in lookup and (subject, camera) in lookup:
                    a, b = value(lookup[subject, "Cam2"], measurement, "MAE"), value(lookup[subject, camera], measurement, "MAE")
                    if a is not None and b is not None:
                        row = dict(subject=subject, measurement=measurement, comparison_camera=camera, delta=a - b)
                        selected.append(row)
                        pairs.append(row)
            values = [r["delta"] for r in selected]
            q = np.percentile(values, [25, 50, 75]).tolist() if values else [None] * 3
            summaries.append(dict(measurement=measurement, comparison_camera=camera, n=len(values),
                                  mean=average(values), q25=q[0], median=q[1], q75=q[2], iqr=q[2] - q[0] if values else None))
    return dict(trial_count=len(records), camera_denominators={c: sum(r["camera"] == c for r in records) for c in CAMERAS},
                camera_balanced=pooled, paired_subjects=pairs, paired_summaries=summaries)


def build_handoff(spec, frozen, audit, corrected=None, protocol_sha256=None):
    """Build a complete or blocked downstream contract from numerical records.

    Args:
        spec (dict): Locked prespecification.
        frozen (list[dict]): Exact original 42-pair manifest records.
        audit (list[dict]): All 45 reviewed records.
        corrected (list[dict] or None): Verified corrected manifest, if eligible.
        protocol_sha256 (str or None): Saved protocol bytes checksum.

    Returns:
        dict: Machine-readable handoff with explicit eligibility and failure reasons.

    Raises:
        ValueError: Denominators/keys are incomplete or corrected records bypass a gate.
    """
    expected = {(s, c) for s in SUBJECTS for c in CAMERAS}
    if len(frozen) != 42 or len(audit) != 45 or {(r["subject"], r["camera"]) for r in audit} != expected:
        raise ValueError("Handoff requires exact frozen 42 and audited 45 denominators")
    frozen_keys = expected - {("subject2", c) for c in ("Cam1", "Cam3", "Cam4")}
    if {(r["subject"], r["camera"]) for r in frozen} != frozen_keys:
        raise ValueError("Frozen cohort identities differ from the locked exclusions")
    required = {"participant", "view_angle_degrees", "saved_offset_seconds", "applied_offset_seconds",
                "fitting_boundary_seconds", "fitting_frame_ids", "scored_frame_ids", "scored_frame_range",
                "scored_video_time_range_seconds", "scored_lab_time_range_seconds", "upright_anchors"}
    for row in audit:
        if row.get("cycle_identity_verified") != row.get("verified"):
            raise ValueError("Final cycle identity must include quantitative and explicit visual gates")
    for record in frozen + (corrected or []):
        if not required.issubset(record):
            raise ValueError("Incomplete downstream timing manifest record")
    for row in audit:
        if row.get("verified") is True and not (row.get("cycle_identity_verified") is True
                and row.get("quantitative_pair_verified") is True and row.get("visual_review_status") == "pass"
                and row.get("independent_correlation", -1) >= spec["minimum_correlation"]
                and row.get("fixed_support_overlap_count") == row.get("fitting_total")):
            raise ValueError("A claimed verified pair bypasses an independent gate")
        if row.get("verified") is True:
            matches = row.get("matches", [])
            if (len(matches) < spec["minimum_complete_cycles"] or not all(m["unique_match"] for m in matches)
                    or len(matches) != len(row["lab_cycle_ids"])):
                raise ValueError("A claimed Tier 1 pass must cover every eligible cycle")
            strict = []
            for match in matches:
                event = match["nearest_or_matched"]
                if not time_within(event["bottom_residual_seconds"], spec["maximum_bottom_residual_seconds"], spec):
                    raise ValueError("A claimed Tier 1 pass exceeds bottom identity tolerance")
                strict.append(time_within(event["bottom_residual_seconds"], spec["strict_bottom_residual_seconds"], spec))
            if row.get("strict_0_10s_precision") != all(strict):
                raise ValueError("Descriptive strict precision differs from matched residuals")
            reviews = row.get("visual_cycle_reviews", [])
            required_cycles = set(row.get("review_required_lab_cycle_ids", []))
            if (not required_cycles or len(reviews) != len({r["lab_cycle_id"] for r in reviews})
                    or not required_cycles.issubset({r["lab_cycle_id"] for r in reviews})
                    or any(r["status"] != "pass" for r in reviews if r["lab_cycle_id"] in required_cycles)
                    or row.get("all_five_visual_reviews_pass") is not True):
                raise ValueError("A claimed verified pair lacks explicit cycle-level visual passes")
    for subject in SUBJECTS:
        rows = [r for r in audit if r["subject"] == subject]
        if all(r.get("verified") is True for r in rows) and not subject_checks(rows, spec)["all_five_same_cycles_verified"]:
            raise ValueError("A claimed verified subject bypasses the five-view gate")
    excluded = [r for r in audit if r["subject"] == "subject2" and r["camera"] in {"Cam1", "Cam3", "Cam4"}]
    three = all(r.get("verified") is True for r in excluded)
    all_verified = all(r.get("verified") is True for r in audit)
    if corrected is not None and (not three or not all_verified or len(corrected) != 45
                                  or {(r["subject"], r["camera"]) for r in corrected} != expected):
        raise ValueError("Corrected cohort cannot bypass independent verification")
    ready = bool(three and all_verified and corrected is not None)
    return dict(schema_version=3, protocol_id="protocol_v3", movement="squats1", protocol=spec, protocol_sha256=protocol_sha256,
                public_dependencies=spec["public_dependencies"],
                optional_local_provenance=spec["optional_local_provenance"],
                provenance_policy=spec["provenance_policy"],
                frozen_42_manifest=frozen, audit_45=audit, all_three_subject2_views_verified=three,
                all_45_pairs_strict_0_10s_precision=all_verified and all(r.get("strict_0_10s_precision") is True for r in audit),
                all_45_pairs_cycle_identity_verified=all_verified, corrected_45_manifest=corrected,
                blocking_reasons=[dict(subject=r["subject"], camera=r["camera"],
                                       reasons=r.get("verification_reasons", ["not_independently_verified"]))
                                  for r in audit if not r.get("verified")],
                downstream_ready=ready, rescore_status="completed" if ready else "withheld")


def audit_statistics(rows):
    """Summarize fixed support and matched-event errors without changing gates.

    Args:
        rows (list[dict]): All 45 reviewed numerical records.

    Returns:
        dict: Per-subject offsets/overlaps, global totals, and exact failed-pair reasons.
            Only unique same-cycle matches contribute to reported residual maxima.
    """
    subjects = []
    for subject in SUBJECTS:
        selected = [r for r in rows if r["subject"] == subject]
        original = [r["original_saved_offset_seconds"] for r in selected]
        audited = [r["independent_offset_seconds"] for r in selected if r["independent_offset_seconds"] is not None]
        matches = [m["nearest_or_matched"] for r in selected for m in r["matches"] if m["unique_match"]]
        gaps = [m[k] for m in matches for k in ("upright_interval_gap_seconds", "following_interval_gap_seconds") if m[k] is not None]
        subjects.append(dict(subject=subject, pair_count=len(selected), verified_pair_count=sum(r["verified"] for r in selected),
                             original_offset_range_seconds=[min(original), max(original)], original_offset_span_seconds=max(original)-min(original),
                             audited_offset_range_seconds=[min(audited), max(audited)] if audited else None,
                             audited_offset_span_seconds=max(audited)-min(audited) if audited else None,
                             original_overlap_total=sum(r["original_fitting_overlap_count"] for r in selected),
                             fitting_support_total=sum(r["fitting_total"] for r in selected),
                             fixed_support_overlap_total=sum(r["fixed_support_overlap_count"] for r in selected),
                             matched_cycle_count=len(matches),
                             maximum_matched_bottom_residual_seconds=max((m["bottom_residual_seconds"] for m in matches), default=None),
                             maximum_matched_upright_gap_seconds=max(gaps, default=None),
                             following_plateau_truncated_count=sum(m["following_plateau_truncated_at_boundary"] for m in matches),
                             preceding_plateau_truncated_count=sum(m["preceding_plateau_truncated_at_boundary"] for m in matches),
                             strict_precision_pair_count=sum(r["strict_0_10s_precision"] is True for r in selected),
                             strict_precision_cycle_failure_count=sum(m["strict_0_10s_precision"] is False for m in matches)))
    return dict(schema_version=3, subjects=subjects,
                original_overlap_total=sum(r["original_fitting_overlap_count"] for r in rows),
                fitting_support_total=sum(r["fitting_total"] for r in rows),
                fixed_support_overlap_total=sum(r["fixed_support_overlap_count"] for r in rows),
                original_partial_overlap_pair_count=sum(r["original_fitting_overlap_count"] < r["fitting_total"] for r in rows),
                full_fixed_support_pair_count=sum(r["fixed_support_overlap_count"] == r["fitting_total"] for r in rows),
                non_verified_pairs=[dict(subject=r["subject"], camera=r["camera"],
                                         reasons=r["verification_reasons"], independent_correlation=r["independent_correlation"],
                                         nearest_unmatched_events=[m for m in r["matches"] if not m["unique_match"]],
                                         visual_review=r["visual_review"]) for r in rows if not r["verified"]])


def finalize(output, spec):
    """Seal the full audit and conditionally rescore, never completing a pilot run.

    Args:
        output (Path): Fully reviewed numerical run.
        spec (dict): Immutable protocol.

    Returns:
        dict: Final eligibility and output filename summary.
    """
    verify_receipt(output, "audit_review")
    for name in ("timing_handoff.json", "timing_handoff.sha256", "audit_subject_summary.json", "audit_subject_summary.csv", "finalize_checksums.json"):
        if (output / name).exists():
            raise FileExistsError(output / name)
    audit = read_json(output / "audit_45.json")["records"]
    frozen = read_json(output / "frozen_42_manifest.json")["records"]
    originals = read_json(output / "original_45_manifest.json")["records"]
    corrected = None
    files = []
    statistics_document = audit_statistics(audit)
    write_json(output / "audit_subject_summary.json", statistics_document)
    write_new(output / "audit_subject_summary.csv", csv_bytes(statistics_document["subjects"]))
    files.extend([output / "audit_subject_summary.json", output / "audit_subject_summary.csv"])
    precision_rows = []
    catalog_rows = []
    for row in audit:
        for signal, key in (("video", "video_bottom_candidates"), ("laboratory", "laboratory_bottom_candidates")):
            catalog_rows.extend(dict(subject=row["subject"], camera=row["camera"], signal=signal, **candidate)
                                for candidate in row[key])
        for match in row["matches"]:
            event = match["nearest_or_matched"]
            if match["unique_match"] and event["bottom_residual_seconds"] > spec["strict_bottom_residual_seconds"]:
                precision_rows.append(dict(subject=row["subject"], camera=row["camera"],
                    video_cycle_id=match["video_cycle_id"], lab_cycle_id=event["lab_cycle_id"],
                    bottom_residual_seconds=event["bottom_residual_seconds"],
                    strict_0_10s_precision=event["strict_0_10s_precision"], cycle_identity_verified=row["verified"]))
    for name, payload in (("strict_precision_exceedances.json", dict(schema_version=3, records=precision_rows)),
                          ("event_candidate_catalog.json", dict(schema_version=3, records=catalog_rows))):
        write_json(output / name, payload)
        files.append(output / name)
    write_new(output / "strict_precision_exceedances.csv", csv_bytes(precision_rows))
    files.append(output / "strict_precision_exceedances.csv")
    if all(r["verified"] is True for r in audit):
        corrected, metrics = [], []
        index = {(r["subject"], r["camera"]): r for r in audit}
        for original in originals:
            row, primary = rescore(original, index[original["subject"], original["camera"]]["independent_offset_seconds"])
            audit_row = index[original["subject"], original["camera"]]
            row.update(original_fitting_frame_ids=original["fitting_frame_ids"],
                       audit_fitting_frame_ids=audit_row["support_frame_ids"],
                       audit_fitting_time_range_seconds=audit_row["audit_fitting_time_range_seconds"],
                       removed_fitting_frame_ids=audit_row["removed_fitting_frame_ids"],
                       audit_leading_buffer_seconds=spec["leading_fitting_buffer_seconds"])
            corrected.append(row)
            metrics.append(dict(subject=row["subject"], camera=row["camera"], primary=primary,
                                scored_frame_count=len(row["scored_frame_ids"])))
        keys = {(r["subject"], r["camera"]) for r in frozen}
        baseline = [dict(subject=r["subject"], camera=r["camera"],
                         primary=read_json(ROOT / r["sources"]["metrics.json"])["primary_raw_mediapipe_vs_lab"]) for r in frozen]
        cohorts = {"frozen_42": cohort_summaries(baseline),
                   "audited_42": cohort_summaries([r for r in metrics if (r["subject"], r["camera"]) in keys]),
                   "corrected_45": cohort_summaries(metrics)}
        # Explicitly validate benchmark aggregation against the frozen QC outputs.
        saved = read_json(QC_ROOT / "lab_agreement_pooled_qc.json")["rows"]
        for row in cohorts["frozen_42"]["camera_balanced"]:
            reference = next(r for r in saved if r["cohort"] == "camera_balanced_42" and r["measurement"] == row["measurement"])
            for field in ("MAE", "RMSE", "correlation", "ICC", "nRMSE_percent"):
                np.testing.assert_allclose(row[field], reference[field], atol=1e-12, rtol=0)
        contrast_rows = []
        for old, same, full in zip(*(cohorts[c]["paired_summaries"] for c in ("frozen_42", "audited_42", "corrected_45"))):
            row = dict(measurement=old["measurement"], comparison_camera=old["comparison_camera"],
                       frozen_42=old, audited_42=same, corrected_45=full)
            for field in ("mean", "median", "q25", "q75", "iqr"):
                row[f"timing_change_{field}"] = same[field] - old[field] if same[field] is not None and old[field] is not None else None
                row[f"inclusion_change_{field}"] = full[field] - same[field] if full[field] is not None and same[field] is not None else None
            contrast_rows.append(row)
        balanced_rows = []
        for old, same, full in zip(*(cohorts[c]["camera_balanced"] for c in ("frozen_42", "audited_42", "corrected_45"))):
            balanced_rows.append(dict(measurement=old["measurement"], frozen_42=old, audited_42=same, corrected_45=full,
                timing_change_MAE=same["MAE"] - old["MAE"], inclusion_change_MAE=full["MAE"] - same["MAE"]))
        payloads = {"corrected_45_manifest.json": dict(schema_version=1, records=corrected),
                    "corrected_45_metrics.json": dict(schema_version=1, records=metrics),
                    "before_after_comparison.json": dict(schema_version=1, cohorts=cohorts, contrasts=contrast_rows,
                        weighting="equal camera means; paired deltas equal subject weight; no pooled-frame ICC",
                        camera_balanced_comparison=balanced_rows,
                        scored_support_changes=[dict(subject=a["subject"], camera=a["camera"],
                            original_count=len(a["scored_frame_ids"]), corrected_count=len(b["scored_frame_ids"]),
                            original_range=a["scored_video_time_range_seconds"], corrected_range=b["scored_video_time_range_seconds"],
                            added_frame_ids=sorted(set(b["scored_frame_ids"]) - set(a["scored_frame_ids"])),
                            removed_frame_ids=sorted(set(a["scored_frame_ids"]) - set(b["scored_frame_ids"])))
                            for a, b in zip(originals, corrected)])}
        for name in [*payloads, "before_after_comparison.csv", "timing_handoff.json", "finalize_checksums.json"]:
            if (output / name).exists():
                raise FileExistsError(output / name)
        for name, payload in payloads.items():
            write_json(output / name, payload)
            files.append(output / name)
        write_new(output / "before_after_comparison.csv", csv_bytes(contrast_rows))
        files.append(output / "before_after_comparison.csv")
        write_new(output / "camera_balanced_comparison.csv", csv_bytes(balanced_rows))
        files.append(output / "camera_balanced_comparison.csv")
    handoff = build_handoff(spec, frozen, audit, corrected, digest(output / "protocol.json"))
    handoff["source_manifest_sha256"] = digest(output / "input_manifest.json")
    handoff["audit_summary"] = statistics_document
    write_json(output / "timing_handoff.json", handoff)
    files.append(output / "timing_handoff.json")
    write_new(output / "timing_handoff.sha256", (digest(output / "timing_handoff.json") + "  timing_handoff.json\n").encode("ascii"))
    files.append(output / "timing_handoff.sha256")
    checksum_receipt(output, "finalize", files)
    return dict(stage="finalize", downstream_ready=handoff["downstream_ready"], rescore_status=handoff["rescore_status"])


def main(argv=None):
    """Parse and execute exactly one explicitly requested stage.

    Args:
        argv (list[str] or None): CLI tokens, defaulting to the process arguments.

    Returns:
        int: Zero on completion; errors propagate without replacing existing files.
    """
    if '--verify' in (sys.argv[1:] if argv is None else argv):
        return PUBLIC_RELEASE.public_verify('test_lab_timing.py')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "pilot", "audit", "finalize"), default="prepare")
    parser.add_argument("--output-dir", default="outputs/validation_extensions/timing/v3")
    parser.add_argument("--run-id", help="Unique diagnostic identifier for prepare only")
    parser.add_argument("--review-file", help="Repository-relative recorded visual review; pilot/audit only")
    args = parser.parse_args(argv)
    output = resolve_output_dir(args.output_dir)
    if args.stage == "prepare":
        if args.review_file:
            parser.error("--review-file applies to pilot or audit")
        spec = prepare(output, args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
        result = dict(stage="prepare", pair_count=45, frozen_count=42, diagnostics=spec["diagnostic_directory"])
    else:
        if args.run_id or (args.review_file and args.stage == "finalize"):
            parser.error("--run-id is prepare-only; --review-file is pilot/audit-only")
        review = ROOT / args.review_file if args.review_file else None
        if review:
            relative(review)
        result = run_stage(output, args.stage, review)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
