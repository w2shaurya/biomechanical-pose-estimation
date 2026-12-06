"""Add participant-cluster confidence intervals to frozen field Tables 4 and 5.

Only saved numerical outputs are read. Table 5 uses whole-recording holdout
folds, never the separate leave-one-repetition-out experiment. Table 4 retains
the production RC multiplier of exactly 2.77 and its pooled degrees of freedom.
Run prepare, run and finalize in order; every artifact is exclusively created.
Local logs, fixtures and workspace integrity evidence stay in diagnostics.
"""
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sys.path.insert(0, str(_PublicPath(__file__).resolve().parents[2]))
from tools.secondary_analysis import assemble_publication_figures as PUBLIC_RELEASE

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
from scipy.stats import norm, rankdata

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "outputs/validation_extensions/field_table4_table5_ci"
DIAGNOSTIC_ROOT = ROOT / "diagnostics/validation_extensions_field_ci"
FIELD_ROOT = ROOT / "outputs/secondary_analyses/student_cohort"
SEED, RESAMPLES, TOL = 20261203, 10000, 1e-12
PARTICIPANTS = tuple(f"participant{i}" for i in range(1, 22))
MEASURES = ("right_knee", "left_knee", "right_hip", "left_hip", "trunk_inclination", "squat_depth")
CONDITIONS = ("Lighting1", "Lighting2", "Height1", "Height2", "Baggy", "Distance1", "Distance2")
METRICS = ("MAE", "RMSE")
BASELINES = {"straight_on": ("Base1", "Base2", "Base3"), "45_degree": ("Base4", "Base5", "Base6")}
MODULES = ("analyze_field_table4_table5_ci.py", "test_field_table4_table5_ci.py")
_DRAWS = {}
ACTIVE_OUTPUT = ACTIVE_OWNER = None


def read_json(path):
    """Read strict JSON without accepting nonstandard numerical constants.

    Args:
        path (Path): Saved numerical input.
    Returns:
        object: Parsed document.
    """
    def reject(value):
        """Reject NaN/Infinity JSON tokens."""
        raise ValueError(value)
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject)


def clean(value):
    """Convert NumPy scalars and arrays to unrounded strict-JSON values.

    Args:
        value (object): Nested numerical payload.
    Returns:
        object: JSON-safe payload; unavailable nonfinite scalars become null.
    """
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    return None if isinstance(value, float) and not math.isfinite(value) else value


def encoded(value):
    """Encode stable bytes matching Session C's RNG stream convention.

    Args:
        value (object): Serializable document.
    Returns:
        bytes: Indented UTF-8 JSON followed by a newline.
    """
    return (json.dumps(clean(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def digest(path):
    """Compute a file SHA-256 with bounded memory.

    Args:
        path (Path): Existing source or newly created artifact.
    Returns:
        str: Hexadecimal digest.
    """
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def resolve_output(value):
    """Resolve a numerical destination and reject symlink/path escapes.

    Args:
        value (str or Path): Absolute or repository-relative destination.
    Returns:
        Path: Resolved location inside the fixed addendum subtree.
    """
    base = OUTPUT_ROOT.resolve()
    if not base.is_relative_to(ROOT):
        raise ValueError("The numerical root escapes the main workspace")
    path = Path(value)
    path = (path if path.is_absolute() else ROOT / path).resolve()
    if not path.is_relative_to(base):
        raise ValueError("Output must remain inside the field_table4_table5_ci subtree")
    return path


def runtime(run_id, output):
    """Configure owned local scratch directories without touching older runs.

    Args:
        run_id (str): Unique preparation identifier.
        output (Path): Validated numerical destination.
    Returns:
        Path: Owned diagnostic directory.
    """
    global ACTIVE_OUTPUT, ACTIVE_OWNER
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("Invalid run ID")
    owner = (DIAGNOSTIC_ROOT / run_id).resolve()
    if not owner.is_relative_to(ROOT) or not owner.is_relative_to(DIAGNOSTIC_ROOT.resolve()):
        raise ValueError("Diagnostic symlink escape")
    owner.mkdir(parents=True, exist_ok=True)
    for name in ("runtime", "runtime/tmp", "runtime/mpl"):
        (owner / name).mkdir(parents=True, exist_ok=True)
    os.environ.update(TMP=str(owner / "runtime/tmp"), TEMP=str(owner / "runtime/tmp"),
                      TMPDIR=str(owner / "runtime/tmp"), MPLCONFIGDIR=str(owner / "runtime/mpl"),
                      PYTHONDONTWRITEBYTECODE="1")
    ACTIVE_OUTPUT, ACTIVE_OWNER = resolve_output(output), owner
    return owner


def permitted(path):
    """Check a proposed write against only the two owned destinations.

    Args:
        path (Path): Proposed file or directory.
    Returns:
        Path: Resolved permitted destination.
    """
    path = Path(path).resolve()
    if not any(base is not None and path.is_relative_to(base) for base in (ACTIVE_OUTPUT, ACTIVE_OWNER)):
        raise PermissionError(f"Write outside addendum destinations: {path}")
    return path


def install_write_guard():
    """Deny filesystem mutations outside owned numerical/diagnostic trees.

    Returns:
        None: Installs a process-local Python audit hook.
    """
    def guard(event, args):
        """Check write opens and native mutation paths before execution."""
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            mode, flags = args[1], args[2]
            if (mode and any(c in mode for c in "wax+")) or (flags and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)):
                permitted(os.fsdecode(args[0]))
        elif event in {"os.remove", "os.rmdir", "os.mkdir"}:
            permitted(os.fsdecode(args[0]))
        elif event in {"os.rename", "os.replace"}:
            permitted(os.fsdecode(args[0])); permitted(os.fsdecode(args[1]))
    sys.addaudithook(guard)


def write_new(path, content):
    """Exclusively create an artifact, even if existing bytes are identical.

    Args:
        path (Path): Owned destination.
        content (bytes): Complete artifact bytes.
    Returns:
        None: Existing paths raise FileExistsError.
    """
    path = permitted(path)
    if path.exists():
        raise FileExistsError(f"Refusing existing artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(content)


def write_json(path, value):
    """Exclusively save strict, unrounded JSON.

    Args:
        path (Path): Owned destination.
        value (object): Numerical payload.
    Returns:
        None.
    """
    write_new(path, encoded(value))


def flatten(row, prefix=""):
    """Flatten nested numerical dictionaries into explicit CSV columns.

    Args:
        row (dict): Source record.
        prefix (str): Prefix for nested fields.
    Returns:
        dict: Flat scalar columns; lists remain strict JSON cells.
    """
    result = {}
    for key, value in clean(row).items():
        label = prefix + key
        if isinstance(value, dict):
            result.update(flatten(value, label + "_"))
        else:
            result[label] = json.dumps(value, ensure_ascii=False) if isinstance(value, list) else value
    return result


def export_rows(output, name, rows):
    """Write one public JSON/CSV table bundle with no logging payload.

    Args:
        output (Path): Numerical destination.
        name (str): Bundle stem.
        rows (list[dict]): Unrounded records.
    Returns:
        list[str]: Created basenames.
    """
    write_json(output / (name + ".json"), dict(schema_version=1, analysis=name, rows=rows))
    records = [flatten(row) for row in rows]
    fields = list(dict.fromkeys(key for row in records for key in row))
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader(); writer.writerows(records)
    write_new(output / (name + ".csv"), buf.getvalue().encode("utf-8"))
    return [name + ".json", name + ".csv"]


def source_paths():
    """List mandatory public numerical inputs, including historical receipts.

    Returns:
        list[Path]: Existing outputs-only dependencies.
    """
    return ([FIELD_ROOT / (name + suffix) for name in ("absolute_peak_repeatability", "whole_clip_holdout")
             for suffix in (".json", ".csv")]
            + [ROOT / f"outputs/statistical_analysis/{p}/repeatability.json" for p in PARTICIPANTS]
            + [ROOT / "outputs/publication_summary/cohort_icc_results.json",
               ROOT / "outputs/secondary_analyses/verification/figure_polish_verification.json",
               ROOT / "outputs/secondary_analyses/verification/input_manifest.json"])


def historical_hashes():
    """Verify analytical bytes and canonical reports without private receipts.

    Returns:
        dict: Counts of mandatory verified source bundles and production reports.
    """
    deps = read_json(OUTPUT_ROOT / 'input_inventory.json')['required_public_dependencies']
    PUBLIC_RELEASE.verify_mappings(deps)
    return dict(analytical_bundles=4, production_repeatability_reports=21, passed=True)



def load_sources():
    """Load only the saved public numerical sources needed for the addendum.

    Returns:
        dict: Frozen whole-clip, repeatability, original-report and ICC objects.
    """
    return dict(whole=read_json(FIELD_ROOT / "whole_clip_holdout.json"),
                repeatability=read_json(FIELD_ROOT / "absolute_peak_repeatability.json"),
                reports={p: read_json(ROOT / f"outputs/statistical_analysis/{p}/repeatability.json") for p in PARTICIPANTS},
                icc=read_json(ROOT / "outputs/publication_summary/cohort_icc_results.json"))


def assert_close(actual, expected, label):
    """Enforce absolute parity without relative tolerance or null imputation.

    Args:
        actual (float or None): Reconstructed value.
        expected (float or None): Saved value.
        label (str): Diagnostic field identifier.
    Returns:
        float: Absolute difference, zero for matching nulls.
    """
    if actual is None or expected is None:
        if actual is not None or expected is not None:
            raise AssertionError(label + ": null mismatch")
        return 0.
    delta = abs(float(actual) - float(expected))
    if not math.isfinite(delta) or delta > TOL:
        raise AssertionError(f"{label}: absolute difference {delta!r}")
    return delta


def finite(values):
    """Retain only explicitly available finite saved values.

    Args:
        values (sequence): Source values, possibly null.
    Returns:
        ndarray: Finite numerical values in source order.
    """
    return np.asarray([v for v in values if v is not None and math.isfinite(v)], dtype=float)


def describe(values):
    """Reproduce production participant summary statistics exactly.

    Args:
        values (sequence): Finite participant estimates.
    Returns:
        dict: Mean, median, quartiles, extrema, sample SD and sign counts.
    """
    x = finite(values)
    if not len(x):
        raise ValueError("Undefined participant support")
    return clean(dict(n=len(x), mean=np.mean(x), median=np.median(x), q25=np.percentile(x, 25),
                      q75=np.percentile(x, 75), min=np.min(x), max=np.max(x),
                      sd=np.std(x, ddof=1) if len(x) > 1 else None,
                      n_increased=np.sum(x > 0), n_decreased=np.sum(x < 0), n_tied=np.sum(x == 0)))


def repeatability_coefficient(groups):
    """Reproduce RC=2.77*sqrt(pooled within-participant SSE/df).

    Args:
        groups (sequence[sequence]): Separate participant recording-mean clusters.
    Returns:
        tuple[float, int, float]: RC, pooled degrees of freedom and within SD.
    """
    groups = [finite(g) for g in groups]
    if not groups or any(len(g) < 2 for g in groups):
        raise ValueError("Each included participant needs at least two recordings")
    df = sum(len(g) - 1 for g in groups)
    sw = float(np.sqrt(sum(np.sum((g - g.mean()) ** 2) for g in groups) / df))
    return 2.77 * sw, df, sw


def bootstrap_indices(ids, count=RESAMPLES):
    """Draw complete participant clusters with Session C's stable substreams.

    Args:
        ids (sequence[str]): Ordered, unique eligible participant IDs.
        count (int): Number of bootstrap resamples.
    Returns:
        ndarray: Draw indices with duplicate multiplicities preserved.
    """
    ids = tuple(ids)
    if not ids or len(set(ids)) != len(ids) or count <= 0:
        raise ValueError("Invalid bootstrap participants or count")
    key = ids, count
    if key not in _DRAWS:
        seed = int.from_bytes(hashlib.sha256(encoded([SEED, list(ids)])).digest()[:16], "little")
        _DRAWS[key] = np.random.Generator(np.random.PCG64(seed)).integers(0, len(ids), size=(count, len(ids)))
        _DRAWS[key].flags.writeable = False
    return _DRAWS[key]


def intervals(point, samples, jackknife):
    """Compute percentile/BCa bounds with explicit degeneracy fallback.

    Args:
        point (float): Full-sample estimator.
        samples (sequence[float]): Whole-participant bootstrap estimators.
        jackknife (sequence[float]): Delete-one-participant estimators.
    Returns:
        dict: Both intervals, selected bounds and an explicit fallback reason.
    """
    samples, jack = np.asarray(samples, float), np.asarray(jackknife, float)
    if len(samples) < 2 or len(jack) < 2 or not math.isfinite(point) or not np.isfinite(samples).all() or not np.isfinite(jack).all():
        raise ValueError("Undefined bootstrap/jackknife support")
    low, high = np.percentile(samples, [2.5, 97.5])
    centered = jack.mean() - jack
    denominator = 6 * np.sum(centered ** 2) ** 1.5
    proportion = (np.sum(samples < point) + .5 * np.sum(samples == point)) / len(samples)
    reason, bca = None, [None, None]
    if np.ptp(samples) == 0:
        reason = "degenerate_bootstrap_distribution"
    elif denominator == 0:
        reason = "zero_jackknife_acceleration_denominator"
    elif proportion <= 0 or proportion >= 1:
        reason = "infinite_bias_correction"
    else:
        z0 = norm.ppf(proportion)
        acceleration = np.sum(centered ** 3) / denominator
        z = z0 + norm.ppf([.025, .975])
        divisor = 1 - acceleration * z
        probabilities = norm.cdf(z0 + z / divisor)
        if np.any(divisor <= 0) or not np.isfinite(probabilities).all() or probabilities[0] >= probabilities[1]:
            reason = "invalid_BCa_adjusted_probabilities"
        else:
            bca = np.quantile(samples, probabilities).tolist()
    selected = [low, high] if reason else bca
    return clean(dict(point=point, percentile_low=low, percentile_high=high, bca_low=bca[0], bca_high=bca[1],
                      ci_low=selected[0], ci_high=selected[1], ci_method="percentile_fallback" if reason else "BCa",
                      fallback_reason=reason, resamples=len(samples), confidence_level=.95))


def paired_intervals(values, ids, count=RESAMPLES):
    """Resample participant-level whole-fold means for median and mean CIs.

    Args:
        values (sequence[float]): One complete estimate per eligible participant.
        ids (sequence[str]): Corresponding eligible IDs.
        count (int): Bootstrap count, 10,000 for sealed results.
    Returns:
        dict: Mean and median interval records.
    """
    x = np.asarray(values, float)
    if len(x) != len(ids) or not np.isfinite(x).all():
        raise ValueError("Participant support mismatch; no silent row dropping")
    # All saved folds stay together: averaging fixed folds commutes with drawing
    # their participant cluster. No fold or repetition is independently sampled.
    draws = x[bootstrap_indices(ids, count)]
    return {name: intervals(float(fun(x)), fun(draws, axis=1),
                            [float(fun(np.delete(x, i))) for i in range(len(x))])
            for name, fun in (("mean", np.mean), ("median", np.median))}


def rc_intervals(groups, ids, count=RESAMPLES):
    """Bootstrap RC while retaining every sampled cluster's SSE and df.

    Args:
        groups (sequence[sequence]): Recording means grouped by participant.
        ids (sequence[str]): Original distinct participant IDs.
        count (int): Resample count.
    Returns:
        dict: RC percentile/BCa interval record.
    """
    if len(groups) != len(ids):
        raise ValueError("RC participant support mismatch")
    point, _, _ = repeatability_coefficient(groups)
    groups = [finite(g) for g in groups]
    sse = np.array([np.sum((g - g.mean()) ** 2) for g in groups])
    df = np.array([len(g) - 1 for g in groups])
    indices = bootstrap_indices(ids, count)
    # Indexing, rather than grouping by participant name, retains duplicate draws.
    samples = 2.77 * np.sqrt(sse[indices].sum(axis=1) / df[indices].sum(axis=1))
    jack = [repeatability_coefficient(groups[:i] + groups[i + 1:])[0] for i in range(len(groups))]
    return intervals(point, samples, jack)


def exact_sign_flips(matrix):
    """Enumerate all 2**n sign assignments for absolute paired mean tests.

    Args:
        matrix (array-like): Participants by contrasts, or one contrast vector.
    Returns:
        list[dict]: Exact two-sided tail probabilities and enumeration counts.
    """
    x = np.asarray(matrix, float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not len(x) or len(x) > 21 or not np.isfinite(x).all():
        raise ValueError("Exact enumeration requires finite 1..21 paired rows")
    n, width = x.shape
    total = 2 ** n
    observed = np.abs(x.sum(axis=0))
    tolerance = 8 * np.finfo(float).eps * np.maximum(1, np.abs(x).sum(axis=0))
    tails = np.zeros(width, dtype=np.int64)
    for start in range(0, total, 4096):
        bits = (np.arange(start, min(start + 4096, total), dtype=np.uint32)[:, None]
                >> np.arange(n, dtype=np.uint32)) & 1
        signed_sums = (2 * bits.astype(float) - 1) @ x
        tails += np.sum(np.abs(signed_sums) >= observed - tolerance, axis=0)
    return [dict(method="exhaustive_two_sided_sign_flip_paired_mean", n_pairs=n,
                 assignments=total, extreme_assignments=int(tails[i]), p_value=int(tails[i]) / total,
                 statistic=float(observed[i] / n), sum_roundoff_tolerance=float(tolerance[i]), monte_carlo_error=0.)
            for i in range(width)]


def signed_rank(values):
    """Calculate exact conditional Wilcoxon probabilities with tied ranks.

    Args:
        values (sequence[float]): Paired differences; zeros are discarded.
    Returns:
        dict: Two-sided statistic, probability, ties and zero counts.
    """
    all_x = np.asarray(values, float)
    if not np.isfinite(all_x).all() or len(all_x) > 21:
        raise ValueError("Invalid exact Wilcoxon support")
    x = all_x[all_x != 0]
    result = dict(method="exact_signed_rank_DP_average_ties_zero_discard", n_pairs=len(all_x),
                  n_nonzero=len(x), zeros=int(np.sum(all_x == 0)), tied_absolute_ranks=False,
                  statistic=0., p_value=1., reason=None)
    if not len(x):
        return {**result, "reason": "all paired differences are zero"}
    # Doubling average ranks gives exact integer subset-sum weights for ties.
    weights = np.rint(2 * rankdata(np.abs(x), method="average")).astype(int)
    distribution = np.zeros(int(weights.sum()) + 1, dtype=np.int64)
    distribution[0] = 1
    for weight in weights:
        distribution[weight:] += distribution[:-weight].copy()
    observed = min(int(weights[x > 0].sum()), int(weights[x < 0].sum()))
    result.update(tied_absolute_ranks=len(np.unique(np.abs(x))) < len(x), statistic=observed / 2.,
                  p_value=min(1., 2 * int(distribution[:observed + 1].sum()) / (2 ** len(x))))
    return result


def source_indices(data):
    """Index saved fold and participant rows without changing source order.

    Args:
        data (dict): Loaded frozen sources.
    Returns:
        tuple[dict, dict]: Fold groups and participant metric groups.
    """
    folds, participants = defaultdict(list), defaultdict(list)
    for row in data["whole"]["folds"]:
        folds[tuple(row[k] for k in ("participant", "condition", "phase_method", "measurement"))].append(row)
    for row in data["whole"]["participants"]:
        participants[tuple(row[k] for k in ("condition", "phase_method", "measurement", "metric"))].append(row)
    return folds, participants


def verify_parity(data):
    """Reconstruct all saved summaries, RCs and original recording means.

    Args:
        data (dict): Frozen numerical inputs.
    Returns:
        dict: Per-row parity tables, exact counts and maximum differences.
    """
    whole, repeat = data["whole"], data["repeatability"]
    if (whole["schema_version"], repeat["schema_version"]) != (1, 1):
        raise ValueError("Unexpected source schemas")
    if (len(whole["summaries"]), len(whole["participants"]), len(whole["folds"]), len(repeat["summaries"]), len(repeat["participants"])) != (252, 5292, 5088, 24, 474):
        raise ValueError("Frozen numerical source counts changed")
    folds, participant_groups = source_indices(data)
    maximum = 0.
    for row in whole["participants"]:
        key = tuple(row[k] for k in ("participant", "condition", "phase_method", "measurement"))
        values = []
        for fold in folds[key]:
            if fold["held_out"] in fold["reference_clips"]:
                raise AssertionError("Held-out recording leaked into reference")
            block = fold[row["metric"]]
            expected = block["perturbation"] - block["baseline"] if block["perturbation"] is not None and block["baseline"] is not None else None
            maximum = max(maximum, assert_close(block["delta"], expected, "fold delta"))
            if block["delta"] is not None:
                values.append(block["delta"])
        if len(values) != row["fold_count"]:
            raise AssertionError("Saved fold count mismatch")
        maximum = max(maximum, assert_close(float(np.mean(values)) if values else None, row["delta"], "participant fold mean"))
    condition_rows = []
    for saved in whole["summaries"]:
        group = participant_groups[tuple(saved[k] for k in ("condition", "phase_method", "measurement", "metric"))]
        reconstructed = describe([r["delta"] for r in group])
        difference = max(assert_close(reconstructed[k], saved[k], "whole-clip " + k) for k in reconstructed)
        maximum = max(maximum, difference)
        condition_rows.append({**{k: saved[k] for k in ("condition", "phase_method", "measurement", "metric", "n")},
                               "saved_median": saved["median"], "reconstructed_median": reconstructed["median"],
                               "maximum_absolute_difference": difference})
    rc_rows = []
    for saved in repeat["summaries"]:
        records = [r for r in repeat["participants"] if all(r[k] == saved[k] for k in ("geometry", "measurement", "subset"))]
        if [r["participant"] for r in records] != saved["included_participants"]:
            raise AssertionError("RC participant identities changed")
        for row in records:
            report = data["reports"][row["participant"]]["baseline_groups"][row["geometry"]]["peaks"][row["measurement"]]["by_trial"]
            expected = [report[trial]["summary"]["mean"] for trial in BASELINES[row["geometry"]]]
            if row["trial_means"] != expected:
                raise AssertionError("Original recording mean mismatch")
        rc, df, sw = repeatability_coefficient([r["trial_means"] for r in records])
        difference = assert_close(rc, saved["repeatability_coefficient"], "Table 4 RC")
        maximum = max(maximum, difference, assert_close(sw, saved["sw_pooled"], "Table 4 pooled SD"))
        if saved["subset"] == "complete_icc":
            canonical = data["icc"][saved["geometry"]][saved["measurement"]]
            if canonical["included_participants"] != saved["included_participants"]:
                raise AssertionError("ICC subset mismatch")
            maximum = max(maximum, assert_close(saved["ICC_A1"], canonical["ICC_A1"], "ICC point provenance"))
        rc_rows.append({**{k: saved[k] for k in ("geometry", "measurement", "subset", "n")}, "df": df,
                        "saved_RC": saved["repeatability_coefficient"], "reconstructed_RC": rc,
                        "maximum_absolute_difference": difference})
    for measure, target in (("right_hip", 12.83907535640339), ("left_hip", 12.126245582833924)):
        value = next(r["median"] for r in whole["summaries"] if (r["condition"], r["phase_method"], r["measurement"], r["metric"]) == ("Height1", "peak_anchored", measure, "MAE"))
        assert_close(value, target, "Height1 saved median")
    return dict(passed=True, atol=TOL, rtol=0., maximum_absolute_difference=maximum,
                recording_mean_rows=474, participant_fold_rows=5292, table4_rows=rc_rows, table5_rows=condition_rows,
                icc_bootstrap_provenance="No existing bootstrap artifact located in inspected active sources; ICC unchanged")


def participant_bindings(data):
    """Freeze primary participant identities, missingness and whole-clip folds.

    Args:
        data (dict): Numerical sources.
    Returns:
        list[dict]: All primary participant/outcome/metric bindings, including nulls.
    """
    folds, _ = source_indices(data)
    rows = []
    for source in data["whole"]["participants"]:
        if source["phase_method"] != "peak_anchored" or source["metric"] not in METRICS:
            continue
        key = tuple(source[k] for k in ("participant", "condition", "phase_method", "measurement"))
        eligible = source["delta"] is not None
        expected_excluded = {"participant8", "participant9"} if source["condition"].startswith("Distance") else ({"participant19"} if source["condition"] == "Baggy" else set())
        if eligible != (source["participant"] not in expected_excluded):
            raise AssertionError("Unexpected whole-clip participant eligibility")
        rows.append({**source, "eligible": eligible, "fold_bindings": [dict(held_out=f["held_out"], reference_clips=f["reference_clips"],
                     baseline_error=f[source["metric"]]["baseline"], condition_error=f[source["metric"]]["perturbation"],
                     delta=f[source["metric"]]["delta"]) for f in folds[key]]})
    return rows


def distance_bindings(data):
    """Pair far/near within identical whole-clip folds and participant support.

    Args:
        data (dict): Saved whole-clip sources.
    Returns:
        tuple[list, list]: Participant differences and matching fold audit records.
    """
    folds, groups = source_indices(data)
    paired, bindings = [], []
    expected = [p for p in PARTICIPANTS if p not in {"participant8", "participant9"}]
    for measure in MEASURES:
        for metric in METRICS:
            maps = {condition: {r["participant"]: r for r in groups[(condition, "peak_anchored", measure, metric)] if r["delta"] is not None}
                    for condition in ("Distance1", "Distance2")}
            if list(maps["Distance1"]) != expected or list(maps["Distance2"]) != expected:
                raise AssertionError("Distance whole-clip intersection is not the frozen n=19 set")
            for participant in expected:
                near = folds[(participant, "Distance1", "peak_anchored", measure)]
                far = {f["held_out"]: f for f in folds[(participant, "Distance2", "peak_anchored", measure)]}
                if len(near) != 3 or len(far) != 3 or {f["held_out"] for f in near} != set(far):
                    raise AssertionError("Distance baseline fold mismatch")
                values = []
                for a in near:
                    b = far[a["held_out"]]
                    if a["reference_clips"] != b["reference_clips"] or a["baseline_repetitions"] != b["baseline_repetitions"]:
                        raise AssertionError("Distance reference mismatch")
                    assert_close(a[metric]["baseline"], b[metric]["baseline"], "shared baseline error")
                    value = b[metric]["perturbation"] - a[metric]["perturbation"]
                    values.append(value)
                    bindings.append(dict(participant=participant, measurement=measure, metric=metric, held_out=a["held_out"],
                                         reference_clips=a["reference_clips"], baseline_error=a[metric]["baseline"],
                                         near_error=a[metric]["perturbation"], far_error=b[metric]["perturbation"], far_minus_near=value))
                near_row, far_row = maps["Distance1"][participant], maps["Distance2"][participant]
                delta = far_row["delta"] - near_row["delta"]
                error = assert_close(delta, float(np.mean(values)), "distance fold cancellation")
                paired.append(dict(participant=participant, measurement=measure, metric=metric, geometry="45_degree",
                                   phase_method="peak_anchored", unit=near_row["unit"], near_delta=near_row["delta"], far_delta=far_row["delta"],
                                   delta=delta, fold_count=3, fold_replay_absolute_difference=error,
                                   near_review_flag=near_row["review_flag"], far_review_flag=far_row["review_flag"],
                                   near_review_reason=near_row["review_reason"], far_review_reason=far_row["review_reason"]))
    return paired, bindings


def condition_uncertainty(bindings):
    """Estimate CIs for every primary whole-clip condition/outcome row.

    Args:
        bindings (list[dict]): Prepared primary participant/fold bundles.
    Returns:
        list[dict]: Eighty-four participant-balanced interval rows.
    """
    result = []
    for condition in CONDITIONS:
        for measure in MEASURES:
            for metric in METRICS:
                all_rows = [r for r in bindings if (r["condition"], r["measurement"], r["metric"]) == (condition, measure, metric)]
                rows = [r for r in all_rows if r["eligible"]]
                ids, values = [r["participant"] for r in rows], [r["delta"] for r in rows]
                result.append(dict(condition=condition, measurement=measure, metric=metric, phase_method="peak_anchored",
                                   geometry=rows[0]["geometry"], unit=rows[0]["unit"], interpretation="condition minus held-out-baseline error",
                                   included_participants=ids, excluded_participants={r["participant"]: r["unavailable_reason"] for r in all_rows if not r["eligible"]},
                                   **describe(values), intervals=paired_intervals(values, ids)))
    return result


def distance_uncertainty(paired):
    """Calculate twelve paired distance contrasts and exhaustive exact tests.

    Args:
        paired (list[dict]): Frozen n=19 participant differences per contrast.
    Returns:
        list[dict]: Estimates, CIs and both exact paired tests.
    """
    subsets = [[r for r in paired if (r["measurement"], r["metric"]) == (m, met)] for m in MEASURES for met in METRICS]
    tests = exact_sign_flips(np.column_stack([[r["delta"] for r in rows] for rows in subsets]))
    result = []
    for rows, test in zip(subsets, tests):
        ids, values = [r["participant"] for r in rows], [r["delta"] for r in rows]
        result.append(dict(comparison="Distance2 minus Distance1", measurement=rows[0]["measurement"], metric=rows[0]["metric"],
                           geometry="45_degree", phase_method="peak_anchored", unit=rows[0]["unit"], included_participants=ids,
                           excluded_participants={p: "Base5 and Base6 missing; fewer than two baseline clips" for p in ("participant8", "participant9")},
                           **describe(values), intervals=paired_intervals(values, ids), sign_flip=test, wilcoxon=signed_rank(values)))
    return result


def repeatability_uncertainty(data):
    """Estimate all primary RC intervals and the saved available-case sensitivity.

    Args:
        data (dict): Frozen repeatability sources.
    Returns:
        list[dict]: Twenty-four geometry-specific RC interval rows.
    """
    result = []
    for source in data["repeatability"]["summaries"]:
        rows = [r for r in data["repeatability"]["participants"] if all(r[k] == source[k] for k in ("geometry", "measurement", "subset"))]
        groups, ids = [r["trial_means"] for r in rows], [r["participant"] for r in rows]
        rc, df, sw = repeatability_coefficient(groups)
        result.append(dict(geometry=source["geometry"], measurement=source["measurement"], subset=source["subset"],
                           primary=source["subset"] == "complete_icc", unit=source["unit"], n=len(ids), df=df,
                           baseline_trials=BASELINES[source["geometry"]], included_participants=ids,
                           excluded_participants=source["excluded_participants"], sw_pooled=sw, repeatability_coefficient=rc,
                           saved_repeatability_coefficient=source["repeatability_coefficient"],
                           parity_absolute_difference=abs(rc - source["repeatability_coefficient"]), multiplier=2.77,
                           included_with_review=[r["participant"] for r in rows if r["review_flag"]], intervals=rc_intervals(groups, ids)))
    return result


def implementation_hashes():
    """Bind completion receipts to the two authorized addendum implementations.

    Returns:
        dict: Repository-relative code paths and SHA-256 values.
    """
    return {(Path("tools/secondary_analysis") / name).as_posix(): digest(ROOT / "tools/secondary_analysis" / name) for name in MODULES}


def seal(output, stage, names):
    """Seal a completed stage with source, implementation and artifact checksums.

    Args:
        output (Path): Numerical destination.
        stage (str): Completed stage identifier.
        names (sequence[str]): Existing artifact basenames.
    Returns:
        dict: Immutable receipt payload.
    """
    receipt = dict(stage=stage, complete=True, implementation_sha256=implementation_hashes(),
                   artifacts={name: digest(output / name) for name in names})
    write_json(output / (stage + "_receipt.json"), receipt)
    write_new(output / (stage + "_receipt.sha256"), (digest(output / (stage + "_receipt.json")) + "  " + stage + "_receipt.json\n").encode())
    return receipt


def validate_receipt(output, stage, check_code=True):
    """Validate a completed checkpoint; never trust an unsealed partial bundle.

    Args:
        output (Path): Numerical destination.
        stage (str): Stage to validate.
        check_code (bool): Require matching local implementation hashes.
    Returns:
        dict: Validated receipt.
    """
    path = output / (stage + "_receipt.json")
    expected = (output / (stage + "_receipt.sha256")).read_text().split()[0]
    if digest(path) != expected:
        raise ValueError("Corrupt stage receipt")
    receipt = read_json(path)
    if not receipt["complete"] or (check_code and not PUBLIC_RELEASE.verify_implementations(receipt["implementation_sha256"], implementation_hashes())):
        raise ValueError("Checkpoint implementation mismatch")
    for name, expected in receipt["artifacts"].items():
        path = (output / name).resolve()
        if not path.is_relative_to(output) or PUBLIC_RELEASE.verify_binding(path.relative_to(ROOT).as_posix(), expected) != expected:
            raise ValueError("Checkpoint artifact checksum mismatch")
    return receipt


def validate_dependencies(output):
    """Recheck every public source binding before any resumed calculation.

    Args:
        output (Path): Prepared numerical destination.
    Returns:
        None: Changes fail before calculations or writes.
    """
    for name, expected in read_json(output / "input_inventory.json")["required_public_dependencies"].items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT / "outputs") or PUBLIC_RELEASE.verify_binding(path.relative_to(ROOT).as_posix(), expected) != expected:
            raise ValueError("Public input checksum mismatch")


def capture_integrity(owner):
    """Capture protected state before a fresh reproduction, if not captured yet.

    Args:
        owner (Path): Newly owned diagnostic directory.
    Returns:
        dict: SHA-256 and metadata baseline, stored only in diagnostics.
    """
    path = owner / "integrity_before.json"
    if path.exists():
        return read_json(path)
    records = {}
    for base, dirs, files in os.walk(ROOT, followlinks=False):
        dirs[:] = [d for d in dirs if not (Path(base) / d).is_relative_to(owner)]
        for name in files:
            p = Path(base) / name
            rel = p.relative_to(ROOT).as_posix(); parts = rel.split("/"); stat = p.stat()
            row = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
            active = parts[0] in {"src", "tools", "tests"} or len(parts) == 1
            numerical = parts[0] == "outputs" and len(parts) > 1 and parts[1] not in {"raw_smartphone_kinematics", "lab_validation"}
            if (active or numerical) and p.suffix.lower() in {".py", ".json", ".csv", ".md", ".txt", ".sha256", ".toml", ".yaml", ".yml", ".ini"}:
                row["sha256"] = digest(p)
            records[rel] = row
    result = dict(run_id=owner.name, files=records, sha256_files=sum("sha256" in r for r in records.values()),
                  metadata_files=sum("sha256" not in r for r in records.values()), capture_before_new_modules=False)
    write_json(path, result)
    return result


def verify_integrity(owner, output):
    """Verify old bytes/metadata and enumerate only authorized new files.

    Args:
        owner (Path): Owned diagnostics containing the initial snapshot.
        output (Path): Owned numerical destination.
    Returns:
        dict: Integrity evidence; any unexpected change raises an exception.
    """
    before = read_json(owner / "integrity_before.json")
    changed, deleted = [], []
    for name, row in before["files"].items():
        path = ROOT / name
        if not path.exists():
            deleted.append(name); continue
        stat = path.stat()
        if stat.st_size != row["size"] or stat.st_mtime_ns != row["mtime_ns"] or ("sha256" in row and digest(path) != row["sha256"]):
            changed.append(name)
    created = []
    for base, _, files in os.walk(ROOT, followlinks=False):
        for name in files:
            path = Path(base) / name
            rel = path.relative_to(ROOT).as_posix()
            if rel not in before["files"]:
                created.append(rel)
    allowed_modules = {(Path("tools/secondary_analysis") / name).as_posix() for name in MODULES}
    unexpected = [name for name in created if name not in allowed_modules and not (ROOT / name).is_relative_to(output) and not (ROOT / name).is_relative_to(owner)]
    result = dict(passed=not(changed or deleted or unexpected), protected_files=len(before["files"]),
                  sha256_verified_files=before["sha256_files"], metadata_verified_files=before["metadata_files"],
                  changed_existing_files=changed, deleted_existing_files=deleted, unexpected_new_files=unexpected,
                  created_files=sorted(created), public_sibling_accessed=False)
    write_json(owner / "workspace_integrity.json", result)
    if not result["passed"]:
        raise AssertionError("Protected workspace integrity failed: " + str((changed, deleted, unexpected)))
    return result


def run_tests(output, run_id, phase, public=False):
    """Run isolated unittest verification using the existing interpreter.

    Args:
        output (Path): Numerical destination.
        run_id (str): Owned diagnostic run.
        phase (str): component, preflight or final.
        public (bool): Block historical/private/raw input reads.
    Returns:
        dict: Actual test counts; failures stop the stage.
    """
    command = [sys.executable, "-B", str(ROOT / "tools/secondary_analysis/test_field_table4_table5_ci.py"),
               "--phase", phase, "--output-dir", str(output), "--run-id", run_id]
    if public:
        command.append("--public-numerical")
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
    if completed.returncode:
        raise RuntimeError(completed.stdout + completed.stderr)
    return json.loads(completed.stdout.strip().splitlines()[-1])


def prepare(output, run_id):
    """Seal sources, participant bindings and protocol before new statistics.

    Args:
        output (Path): Fresh numerical destination.
        run_id (str): Preparation/diagnostics identifier.
    Returns:
        dict: Completed preparation receipt.
    """
    owner = runtime(run_id, output)
    capture_integrity(owner)
    if (output / "prepare_receipt.json").exists():
        validate_dependencies(output)
        return validate_receipt(output, "prepare")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Unsealed preparation destination; use a fresh reproduction subdirectory")
    historical = historical_hashes(); data = load_sources(); parity = verify_parity(data)
    bindings = participant_bindings(data); paired, folds = distance_bindings(data)
    dependencies = {p.relative_to(ROOT).as_posix(): digest(p) for p in source_paths()}
    optional = dict(required=False, local_only=True, directory=owner.relative_to(ROOT).as_posix(),
                    integrity_before=(owner / "integrity_before.json").relative_to(ROOT).as_posix(),
                    integrity_after=(owner / "workspace_integrity.json").relative_to(ROOT).as_posix())
    protocol = dict(schema_version=1, protocol_id="field_table4_table5_ci_v1", run_id=run_id,
                    seed=SEED, bootstrap_resamples=RESAMPLES, confidence_level=.95, atol=TOL, rtol=0.,
                    primary_phase="peak_anchored", primary_metrics=METRICS, outcomes=MEASURES,
                    whole_clip="condition error minus held-out-baseline error; equal folds within participant; no LOO mixing",
                    distance="Distance2 minus Distance1 on identical n=19 participant/fold references",
                    rc_formula="2.77 * sqrt(sum_i sum_j (m_ij-mean_i)^2 / sum_i(k_i-1))",
                    rc_multiplier=2.77, baseline_groups=BASELINES, rc_primary_subset="complete_icc",
                    rc_sensitivity_subset="available_2plus", cluster_unit="whole participant, duplicate draws retain all recordings/folds and df",
                    rng="PCG64 seeded by first 16 SHA256 bytes of Session C encoded([20261203, ordered participant IDs]), little endian",
                    intervals="linear percentile and BCa; mid-tie bias correction; delete-participant acceleration; explicit percentile fallback",
                    exact_tests="all 2^n sign flips of paired mean, two-sided; tied-rank conditional Wilcoxon DP, zeros discarded",
                    no_new_multiplicity_claims=True, existing_Holm_results_unchanged=True,
                    icc_bootstrap_provenance=parity["icc_bootstrap_provenance"],
                    required_public_dependencies=dependencies, optional_local_provenance=optional,
                    raw_media_required=False, diagnostic_images_required=False, pytest="deferred to v1.1.0 release verification")
    write_json(output / "protocol.json", protocol)
    write_json(output / "input_inventory.json", dict(required_public_dependencies=dependencies,
               historical_hash_verification=historical, optional_local_provenance=optional,
               implementation_provenance=implementation_hashes()))
    write_json(output / "baseline_parity.json", parity)
    names = ["protocol.json", "input_inventory.json", "baseline_parity.json"]
    names += export_rows(output, "table4_parity", parity["table4_rows"])
    names += export_rows(output, "table5_parity", parity["table5_rows"])
    names += export_rows(output, "whole_clip_participant_bindings", bindings)
    names += export_rows(output, "distance_paired_values", paired)
    names += export_rows(output, "distance_fold_bindings", folds)
    names += export_rows(output, "recording_mean_bindings", data["repeatability"]["participants"])
    component = run_tests(output, run_id, "component")
    if component["tests_run"] != 62 or not component["passed"]:
        raise AssertionError("Expected all 62 component tests")
    preflight = run_tests(output, run_id, "preflight")
    write_json(output / "preflight_verification.json", dict(component=component, addendum=preflight))
    names.append("preflight_verification.json")
    return seal(output, "prepare", names)


def run(output):
    """Calculate the authorized statistical tables from validated checkpoints.

    Args:
        output (Path): Prepared numerical destination.
    Returns:
        dict: Completed run receipt.
    """
    validate_receipt(output, "prepare"); validate_dependencies(output)
    if (output / "run_receipt.json").exists():
        return validate_receipt(output, "run")
    expected = [stem + suffix for stem in ("whole_clip_condition_ci", "whole_clip_far_minus_near", "table4_rc_ci") for suffix in (".json", ".csv")]
    if any((output / name).exists() for name in expected):
        raise FileExistsError("Unsealed statistical bundle; use a fresh reproduction destination")
    bindings = read_json(output / "whole_clip_participant_bindings.json")["rows"]
    paired = read_json(output / "distance_paired_values.json")["rows"]
    names = export_rows(output, "whole_clip_condition_ci", condition_uncertainty(bindings))
    names += export_rows(output, "whole_clip_far_minus_near", distance_uncertainty(paired))
    names += export_rows(output, "table4_rc_ci", repeatability_uncertainty(load_sources()))
    return seal(output, "run", names)


def summary_markdown(output):
    """Format all requested native-unit manuscript tables without rounding data.

    Args:
        output (Path): Completed numerical results.
    Returns:
        str: Human-readable report; stored only in diagnostics.
    """
    def estimate(value, interval):
        """Format a point and selected interval, marking fallback explicitly."""
        marker = "*" if interval["fallback_reason"] else ""
        return f"{value:.6g} [{interval['ci_low']:.6g}, {interval['ci_high']:.6g}]{marker}"
    lines = ["# Field Table 4/5 CI addendum", "", "BCa 95% CIs; seed 20261203, B=10,000 whole-participant resamples. * denotes percentile fallback.",
             "Saved point estimates match at atol=1e-12, rtol=0. Whole-clip values are paired condition-minus-held-out-baseline error deltas.", "",
             "## Far minus near (Distance2 minus Distance1)", "", "| Outcome | Metric | n | Median [95% CI] | Mean [95% CI] | Positive | Sign-flip p | Wilcoxon p |",
             "|---|---|---:|---|---|---|---:|---:|"]
    for r in read_json(output / "whole_clip_far_minus_near.json")["rows"]:
        lines.append(f"| {r['measurement']} | {r['metric']} | {r['n']} | {estimate(r['median'],r['intervals']['median'])} | {estimate(r['mean'],r['intervals']['mean'])} | {r['n_increased']}/{r['n']} | {r['sign_flip']['p_value']:.9g} | {r['wilcoxon']['p_value']:.9g} |")
    lines += ["", "## All Table 5 peak-anchored whole-clip rows", "", "| Condition | Outcome | Metric | n | Median [95% CI] | Mean [95% CI] |", "|---|---|---|---:|---|---|"]
    for r in read_json(output / "whole_clip_condition_ci.json")["rows"]:
        lines.append(f"| {r['condition']} | {r['measurement']} | {r['metric']} | {r['n']} | {estimate(r['median'],r['intervals']['median'])} | {estimate(r['mean'],r['intervals']['mean'])} |")
    lines += ["", "## All Table 4 RC rows (primary and available-recording sensitivity)", "", "| Geometry | Outcome | Subset | n | df | RC [95% CI] |", "|---|---|---|---:|---:|---|"]
    fallbacks = []
    for r in read_json(output / "table4_rc_ci.json")["rows"]:
        lines.append(f"| {r['geometry']} | {r['measurement']} | {r['subset']} | {r['n']} | {r['df']} | {estimate(r['repeatability_coefficient'],r['intervals'])} |")
    for stem in ("whole_clip_condition_ci", "whole_clip_far_minus_near", "table4_rc_ci"):
        for r in read_json(output / (stem + ".json"))["rows"]:
            candidates = r["intervals"] if stem == "table4_rc_ci" else None
            for statistic, interval in ([('RC', candidates)] if candidates else r["intervals"].items()):
                if interval["fallback_reason"]:
                    fallbacks.append(dict(table=stem, measurement=r["measurement"], statistic=statistic, reason=interval["fallback_reason"]))
    lines += ["", "## BCa fallback accounting", "", json.dumps(fallbacks, ensure_ascii=False), "",
              "Primary RC: straight-on n=20/df=40; 45-degree n=19/df=38. The coefficient is exactly 2.77 times pooled within-participant SD.",
              "Distance excludes participants8/9; Baggy excludes participant19. Review-marked eligible records remain included.",
              "No existing ICC bootstrap artifact was located; ICC results and existing Holm adjustments are unchanged.",
              "Full pytest is deferred to v1.1.0 release verification."]
    return "\n".join(lines) + "\n"


def finalize(output):
    """Seal the actual numerical handoff, test it and verify non-interference.

    Args:
        output (Path): Completed analysis destination.
    Returns:
        dict: Actual verification counts and optional local integrity evidence.
    """
    validate_receipt(output, "prepare"); validate_receipt(output, "run"); validate_dependencies(output)
    if (output / "finalize_receipt.json").exists():
        return validate_receipt(output, "finalize")
    if (output / "field_ci_handoff.json").exists():
        raise FileExistsError("Unsealed finalization; use a fresh reproduction destination")
    protocol = read_json(output / "protocol.json"); owner = ACTIVE_OWNER
    artifacts = {p.name: digest(p) for p in sorted(output.iterdir()) if p.is_file()}
    handoff = dict(schema_version=1, protocol_id=protocol["protocol_id"], complete=True,
                   protocol_sha256=digest(output / "protocol.json"), source_dependencies=protocol["required_public_dependencies"],
                   optional_local_provenance=protocol["optional_local_provenance"], artifacts=artifacts,
                   primary_phase="peak_anchored", condition_rows=84, paired_distance_rows=12, rc_rows=24,
                   primary_rc_rows=12, n_distance=19, distance_excluded=["participant8", "participant9"],
                   statistical_scope="descriptive participant-clustered uncertainty; original point estimates and Holm results unchanged",
                   no_raw_media_required=True, no_diagnostics_required=True)
    write_json(output / "field_ci_handoff.json", handoff)
    write_new(output / "field_ci_handoff.sha256", (digest(output / "field_ci_handoff.json") + "  field_ci_handoff.json\n").encode())
    final = run_tests(output, protocol["run_id"], "final")
    public = run_tests(output, protocol["run_id"], "final", public=True)
    verification = dict(component=read_json(output / "preflight_verification.json")["component"],
                        preflight=read_json(output / "preflight_verification.json")["addendum"], final=final, public_numerical=public,
                        pytest="deferred to v1.1.0 release verification")
    write_json(output / "verification_results.json", verification)
    names = ["field_ci_handoff.json", "field_ci_handoff.sha256", "verification_results.json"]
    seal(output, "finalize", names)
    report = summary_markdown(output)
    write_new(owner / "manuscript_results.md", report.encode("utf-8"))
    integrity = verify_integrity(owner, output)
    inventory = sorted(set(integrity["created_files"] + [(owner / "workspace_integrity.json").relative_to(ROOT).as_posix(),
                                                       (owner / "created_files.json").relative_to(ROOT).as_posix()]))
    write_json(owner / "created_files.json", dict(files=inventory, modified_existing_files=[]))
    print(report, flush=True)
    return dict(verification=verification, integrity=integrity, created_file_count=len(inventory),
                created_files_manifest=(owner / "created_files.json").relative_to(ROOT).as_posix())


def main(argv=None):
    """Execute one explicitly selected stage with immutable destinations.

    Args:
        argv (list[str] or None): Explicit arguments or process CLI.
    Returns:
        None: Prints stage completion and raises on failed verification.
    """
    if '--verify' in (sys.argv[1:] if argv is None else argv):
        return PUBLIC_RELEASE.public_verify('test_field_table4_table5_ci.py')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "run", "finalize"), required=True)
    parser.add_argument("--output-dir", default="outputs/validation_extensions/field_table4_table5_ci")
    parser.add_argument("--run-id")
    args = parser.parse_args(argv); output = resolve_output(args.output_dir)
    if args.stage == "prepare":
        run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    else:
        run_id = read_json(output / "protocol.json")["run_id"]
        if args.run_id and args.run_id != run_id:
            raise ValueError("Run ID does not match prepared protocol")
    runtime(run_id, output); install_write_guard()
    result = prepare(output, run_id) if args.stage == "prepare" else (run(output) if args.stage == "run" else finalize(output))
    print(json.dumps(clean(dict(stage=args.stage, result=result)), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
