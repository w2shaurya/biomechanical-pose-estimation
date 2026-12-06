"""Participant-clustered uncertainty and strictly held-out secondary experiments.

Session C reads sealed numerical laboratory, coordinate and smartphone outputs.
It never decodes acquisition files, changes synchronization, or updates an older
artifact. Primary agreement stays raw. The explicitly authorized offset/linear
models are separate transfer experiments trained only on other participants.

Run prepare, run and finalize with the same repository-relative --output-dir.
Numerical receipts are public; local logs, caches and integrity evidence are
optional provenance. All analytical artifacts are exclusively created.
"""
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sys.path.insert(0, str(_PublicPath(__file__).resolve().parents[2]))
from tools.secondary_analysis import assemble_publication_figures as PUBLIC_RELEASE

import argparse
import ast
from collections import defaultdict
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
from scipy.stats import norm, rankdata

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "outputs/validation_extensions/uncertainty"
DIAGNOSTIC_ROOT = ROOT / "diagnostics/validation_extensions_uncertainty"
A_ROOT = ROOT / "outputs/validation_extensions/timing/v3"
B_ROOT = ROOT / "outputs/validation_extensions/coordinates/v2"
QC_ROOT = ROOT / "outputs/secondary_analyses/lab_validation_sync_qc"
FIELD_ROOT = ROOT / "outputs/secondary_analyses/student_cohort"
SUBJECTS = tuple(f"subject{n}" for n in (2, 3, 4, 5, 7, 8, 9, 10, 11))
CAMERAS = dict(Cam0=-70, Cam1=-45, Cam2=0, Cam3=45, Cam4=70)
JOINTS = ("right_knee", "left_knee", "right_hip", "left_hip")
MEASURES = JOINTS + ("trunk_inclination", "squat_depth")
METHODS = ("image_3d_scaled", "image_2d_plane", "world_3d_metric")
METRICS = ("MAE", "RMSE", "signed_bias")
SEED, RESAMPLES = 20261203, 10000
BOOTSTRAP_CACHE = {}
CORE_NAMES = {
    "bootstrap_indices", "cluster_bootstrap", "describe", "balanced", "intervals", "paired_intervals",
    "exact_sign_flips", "signed_rank", "laboratory_uncertainty", "field_uncertainty",
    "paired_rows", "load_inputs", "baseline_parity", "fit_transfer", "error_metrics",
    "calibration_transfer", "summarize_trials", "influence", "azimuth_sensitivity",
    "timing_sensitivity", "original_trial_rows", "field_key",
}


def read_json(path):
    """Read strict JSON without modifying its source.

    Args:
        path (Path): Existing numerical document.
    Returns:
        object: Decoded content; nonstandard constants raise ValueError.
    """
    def reject(value):
        """Reject nonstandard constants rather than accepting fabricated numbers."""
        raise ValueError(value)
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject)


def clean(value):
    """Normalize nested numerical values for strict, unrounded JSON.

    Args:
        value (object): Nested numerical payload.
    Returns:
        object: Serializable copy with unavailable numbers represented by null.
    """
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    return None if isinstance(value, float) and not math.isfinite(value) else value


def encoded(value):
    """Encode reproducible strict JSON bytes.

    Args:
        value (object): Numerical document.
    Returns:
        bytes: Indented UTF-8 JSON with a terminal newline.
    """
    return (json.dumps(clean(value), ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")


def digest(path):
    """Hash a saved file in bounded memory.

    Args:
        path (Path): Existing permitted input.
    Returns:
        str: SHA-256 hex digest.
    """
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def relative(path):
    """Return a resolved path contained in the main repository.

    Args:
        path (Path): Candidate path.
    Returns:
        str: Repository-relative POSIX path; escapes raise ValueError.
    """
    return Path(path).resolve().relative_to(ROOT).as_posix()


def resolve_output(value=None):
    """Resolve an exclusive numerical destination inside the uncertainty tree.

    Args:
        value (str or None): Absolute or repository-relative destination.
    Returns:
        Path: Resolved directory; symlink escapes are refused.
    """
    path = Path(value) if value else OUTPUT_ROOT
    path = (ROOT / path if not path.is_absolute() else path).resolve()
    if not path.is_relative_to(OUTPUT_ROOT.resolve()) or not path.is_relative_to(ROOT):
        raise ValueError("Output must remain inside outputs/validation_extensions/uncertainty")
    return path


def write_new(path, payload):
    """Exclusively create an artifact without replacing existing bytes.

    Args:
        path (Path): Owned numerical or diagnostic destination.
        payload (bytes): Fully rendered payload.
    Returns:
        None: Existing destinations raise FileExistsError.
    """
    path = Path(path).resolve()
    if not (path.is_relative_to(OUTPUT_ROOT.resolve()) or path.is_relative_to(DIAGNOSTIC_ROOT.resolve())):
        raise ValueError("Write outside Session C")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)


def write_json(path, value):
    """Exclusively save a strict numerical document.

    Args:
        path (Path): New artifact path.
        value (object): Numerical payload.
    Returns:
        None: Writes one immutable document.
    """
    write_new(path, encoded(value))


def export_rows(output, name, rows):
    """Save paired CSV/JSON tables while preserving nested evidence.

    Args:
        output (Path): Owned output directory.
        name (str): Extension-free table name.
        rows (list[dict]): Numerical rows.
    Returns:
        list[Path]: Both created artifact paths.
    """
    rows = clean(rows)
    buffer = io.StringIO(newline="")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    writer = __import__("csv").DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v, ensure_ascii=False, allow_nan=False) if isinstance(v, (list, dict)) else v
                         for k, v in row.items()})
    paths = [output / (name + ".json"), output / (name + ".csv")]
    write_json(paths[0], dict(schema_version=1, rows=rows))
    write_new(paths[1], buffer.getvalue().encode("utf-8"))
    return paths


def runtime(run_id):
    """Confine caches and temporary files to a new diagnostic owner.

    Args:
        run_id (str): Existing preparation identifier or fresh reproduction ID.
    Returns:
        Path: Diagnostic owner; historical diagnostic reads are unnecessary.
    """
    if not run_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in run_id):
        raise ValueError("Invalid run identifier")
    owner = (DIAGNOSTIC_ROOT / run_id).resolve()
    if not owner.is_relative_to(DIAGNOSTIC_ROOT.resolve()):
        raise ValueError("Diagnostic escape")
    cache = owner / "runtime"
    cache.mkdir(parents=True, exist_ok=True)
    for name in ("tmp", "mpl"):
        (cache / name).mkdir(exist_ok=True)
    for key in ("TEMP", "TMP", "TMPDIR"):
        os.environ[key] = str(cache / "tmp")
    os.environ.update(MPLBACKEND="Agg", MPLCONFIGDIR=str(cache / "mpl"), PYTHONDONTWRITEBYTECODE="1")
    import tempfile
    tempfile.tempdir = str(cache / "tmp")
    return owner


def statistical_hash():
    """Bind sealed statistical behavior separately from subsequent artwork QA.

    Returns:
        str: Hash of the selected statistical function ASTs and fixed constants.
    """
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    parts = [ast.dump(node, include_attributes=False) for node in tree.body
             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in CORE_NAMES]
    return hashlib.sha256(encoded([SEED, RESAMPLES, SUBJECTS, CAMERAS, MEASURES, METHODS, sorted(CORE_NAMES), parts])).hexdigest()


def install_write_guard(output, owner):
    """Prevent analysis or imported helpers from writing outside owned roots.

    Args:
        output (Path): Exclusively owned numerical destination.
        owner (Path): Fresh diagnostic owner, including its runtime.
    Returns:
        None: Installs a process-local filesystem audit hook.
    """
    roots=(output.resolve(),owner.resolve())
    def allowed(path):
        """Permit descriptors and paths contained in either owned root."""
        if isinstance(path,(str,bytes,os.PathLike)):
            resolved=Path(os.fsdecode(path)).resolve()
            if not any(resolved.is_relative_to(p) for p in roots):
                raise PermissionError("Session C attempted a protected write: "+str(resolved))
    def guard(event,args):
        """Inspect writes, directory mutations and rename destinations."""
        if event=="open":
            mode,flags=args[1],args[2]
            if (mode and any(c in mode for c in "wax+")) or (flags and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)):
                allowed(args[0])
        elif event in {"os.mkdir","os.remove","os.rmdir","os.chmod","os.utime"}:
            allowed(args[0])
        elif event in {"os.rename","os.link","os.symlink"}:
            allowed(args[0]);allowed(args[1])
    sys.addaudithook(guard)


def receipt(output, stage, paths):
    """Seal completed files and implementation provenance for a stage.

    Args:
        output (Path): Numerical root.
        stage (str): Unique completion name.
        paths (list[Path]): Completed artifact files.
    Returns:
        None: Exclusively writes a checksum-bound completion receipt.
    """
    write_json(output / (stage + "_receipt.json"), dict(schema_version=1, stage=stage,
        files={relative(p): digest(p) for p in paths}, statistical_core_sha256=statistical_hash(),
        implementation_sha256={relative(Path(__file__)): digest(Path(__file__)),
            "tools/secondary_analysis/test_uncertainty_holdout.py": digest(ROOT / "tools/secondary_analysis/test_uncertainty_holdout.py")}))


def verify_receipt(output, stage):
    """Reject corrupt checkpoints or a changed statistical core.

    Args:
        output (Path): Numerical root.
        stage (str): Existing completion name.
    Returns:
        dict: Validated receipt.
    """
    document = read_json(output / (stage + "_receipt.json"))
    if document["statistical_core_sha256"] != statistical_hash():
        raise ValueError("Statistical implementation changed after sealing")
    for name, expected in document["files"].items():
        if PUBLIC_RELEASE.verify_binding(name, expected) != expected:
            raise ValueError("Checkpoint checksum mismatch: " + name)
    return document


def verify_sources():
    """Verify every source binding from the distributed sealed protocol.

    Returns:
        dict: Public dependency bindings, with exact local-only exceptions checked.
    """
    document = read_json(OUTPUT_ROOT / 'protocol.json')
    deps = PUBLIC_RELEASE.verify_mappings(document['public_dependencies'])
    return dict(public_dependencies=deps, public_dependency_count=len(deps))



def original_trial_rows(records):
    """Extract six raw trial summaries from saved production metrics.

    Args:
        records (list[dict]): Exact original manifest records.
    Returns:
        list[dict]: Native-unit raw metrics with frames and repetition counts.
    """
    rows = []
    for record in records:
        primary = read_json(ROOT / record["sources"]["metrics.json"])["primary_raw_mediapipe_vs_lab"]
        for measurement in MEASURES:
            m = primary[measurement]
            suffix = "" if measurement == "squat_depth" else "_degrees"
            rows.append(dict(subject=record["subject"], camera=record["camera"], measurement=measurement,
                method="original_2d_vs_3d" if measurement == "trunk_inclination" else "image_3d_scaled",
                MAE=m["MAE" + suffix], RMSE=m["RMSE" + suffix], signed_bias=m["mean_bias" + suffix],
                frame_count=len(record["scored_frame_ids"]), repetitions=len(record["upright_anchors"]),
                finite_pair_count=m.get("frame_count", m.get("repetition_count"))))
    return rows


def load_inputs():
    """Load numerical inputs while preserving frozen identities and units.

    Returns:
        dict: Frame tables, trial metrics, field records and sealed manifests.
    """
    handoff = read_json(A_ROOT / "timing_handoff.json")
    b_handoff = read_json(B_ROOT / "coordinate_handoff.json")
    frozen = handoff["frozen_42_manifest"]
    if frozen != b_handoff["frozen_42_manifest"] or len(frozen) != 42:
        raise ValueError("Frozen manifests differ")
    if handoff["all_45_pairs_cycle_identity_verified"] or handoff["corrected_45_manifest"] is not None:
        raise ValueError("Session C protocol prespecifies the sealed blocked v3 handoff")
    trials = pd.read_csv(B_ROOT / "coordinate_trial_metrics.csv", float_precision="round_trip")
    frames = {}
    for record in frozen:
        table = pd.read_csv(B_ROOT / "coordinate_scoring" / record["subject"] / (record["camera"] + ".csv"), float_precision="round_trip")
        for (measurement, method), group in table.groupby(["measurement", "method"], sort=False):
            if group.frame.astype(int).tolist() != record["scored_frame_ids"]:
                raise ValueError("Changed scoring frame support")
            if not np.isfinite(group[["predicted", "reference"]].to_numpy()).all():
                raise ValueError("Missing shared scored pairs; no support shrink is authorized")
            frames[record["subject"], record["camera"], measurement, method] = group
    original = original_trial_rows(frozen)
    depths = [r for r in original if r["measurement"] == "squat_depth"]
    trials = pd.concat([trials, pd.DataFrame(depths)], ignore_index=True)
    return dict(handoff=handoff, frozen=frozen, trials=trials, frames=frames, original=original,
        originals=read_json(A_ROOT / "original_45_manifest.json")["records"],
        field=read_json(FIELD_ROOT / "paired_condition_deltas.json"),
        azimuth=pd.read_csv(B_ROOT / "camera_gravity_diagnostics.csv", float_precision="round_trip"))


def field_key(row):
    """Return the exact saved field contrast identity.

    Args:
        row (dict): Participant or cohort contrast.
    Returns:
        tuple: Condition, comparison, geometry, phase, measurement and metric.
    """
    return tuple(row[k] for k in ("condition", "comparison", "geometry", "phase_method", "measurement", "metric"))


def baseline_parity(data):
    """Verify raw laboratory and field point estimates before fitting models.

    Args:
        data (dict): Loaded saved numerical inputs.
    Returns:
        dict: Maximum absolute differences, counts and frozen denominators.
    """
    qc = {r["measurement"]: r for r in read_json(QC_ROOT / "lab_agreement_pooled_qc.json")["rows"]
          if r["cohort"] == "camera_balanced_42"}
    trial_delta = 0.0
    index = {(r["subject"], r["camera"], r["measurement"]): r for r in data["original"]}
    for row in data["trials"].to_dict("records"):
        if row["method"] in {"image_3d_scaled", "original_2d_vs_3d"}:
            expected = index[row["subject"], row["camera"], row["measurement"]]
            trial_delta = max(trial_delta, *(abs(row[k] - expected[k]) for k in METRICS))
    overall_delta = 0.0
    for measurement in MEASURES:
        rows = pd.DataFrame([r for r in data["original"] if r["measurement"] == measurement])
        for metric in METRICS:
            expected = qc[measurement]["mean_bias" if metric == "signed_bias" else metric]
            overall_delta = max(overall_delta, abs(balanced(rows, metric) - expected))
    # Table S1 uses participant summaries within each retained nominal camera.
    view_delta = 0.0
    saved_views = read_json(QC_ROOT / "lab_camera_summary_qc.json")["rows"]
    for row in saved_views:
        if row.get("cohort") != "camera_balanced_42" or row["measurement"] not in MEASURES:
            continue
        metric = {"mean_bias": "signed_bias"}.get(row["metric"], row["metric"])
        if metric not in METRICS:
            continue
        values = [r[metric] for r in data["original"] if r["measurement"] == row["measurement"] and r["camera"] == row["camera"]]
        for key in ("mean", "median", "q25", "q75"):
            view_delta = max(view_delta, abs(describe(values)[key] - row[key]))
    field_groups = defaultdict(list)
    for row in data["field"]["participants"]:
        if row["delta"] is not None:
            field_groups[field_key(row)].append(row["delta"])
    field_delta = 0.0
    for row in data["field"]["summaries"]:
        actual = describe(field_groups[field_key(row)])
        assert actual["n"] == row["n"]
        field_delta = max(field_delta, *(abs(actual[k] - row[k]) for k in ("mean", "median", "q25", "q75")))
    publication = read_json(ROOT / "outputs/publication_summary/participant_metrics.json")
    scalar_delta, scalar_count = 0.0, 0
    for participant, record in publication.items():
        source = read_json(ROOT / "outputs/statistical_analysis" / participant / "robustness.json")
        for condition, con in record["environmental_error"].items():
            for phase, measures in con["methods"].items():
                for measurement, item in measures.items():
                    for metric in ("MAE", "RMSE", "outside_baseline_sd_fraction"):
                        a, b = item[metric]["mean"], source["conditions"][condition]["methods"][phase][measurement][metric]["mean"]
                        scalar_count += 1
                        if a is None or b is None:
                            assert a is None and b is None
                        else:
                            scalar_delta = max(scalar_delta, abs(a - b))
    result = dict(passed=max(trial_delta, overall_delta, view_delta, field_delta, scalar_delta) <= 1e-12,
        atol=1e-12, rtol=0, laboratory_trial_max_delta=trial_delta,
        laboratory_camera_balanced_max_delta=overall_delta, laboratory_view_max_delta=view_delta,
        field_summary_max_delta=field_delta, field_publication_scalar_max_delta=scalar_delta,
        field_scalar_comparisons=scalar_count, field_summaries=192,
        pairs=42, participants=9, frames=sum(len(r["scored_frame_ids"]) for r in data["frozen"]),
        repetition_view_windows=sum(len(r["upright_anchors"]) for r in data["frozen"]))
    if not result["passed"]:
        raise ValueError("Baseline parity failed: " + str(result))
    return result


def describe(values):
    """Describe finite participant observations with native-unit quartiles.

    Args:
        values (array-like): Participant values, optionally missing.
    Returns:
        dict: Counts, mean, median, quartiles, spread and sign counts.
    """
    x = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if not len(x):
        return dict(n=0, mean=None, median=None, q25=None, q75=None, min=None, max=None, sd=None, positive_count=0)
    return clean(dict(n=len(x), mean=np.mean(x), median=np.median(x), q25=np.percentile(x, 25),
        q75=np.percentile(x, 75), min=np.min(x), max=np.max(x), sd=np.std(x, ddof=1) if len(x)>1 else None,
        positive_count=np.sum(x > 0), zero_count=np.sum(x == 0)))


def balanced(rows, metric="MAE"):
    """Average participants within cameras and then the five camera means.

    Args:
        rows (DataFrame): One metric record per participant/view.
        metric (str): Native-unit metric column.
    Returns:
        float: Camera-balanced value; incomplete camera coverage returns NaN.
    """
    values = rows.groupby("camera")[metric].mean().reindex(CAMERAS)
    return float(values.mean()) if values.notna().all() else float("nan")


def bootstrap_indices(ids, count=RESAMPLES):
    """Draw reproducible whole-participant clusters with shared substreams.

    Args:
        ids (sequence[str]): Ordered eligible participant IDs.
        count (int): Number of resamples, fixed to 10,000 in the sealed analysis.
    Returns:
        ndarray: Indices including duplicate participant multiplicities.
    """
    key = tuple(ids), count
    if key not in BOOTSTRAP_CACHE:
        seed = int.from_bytes(hashlib.sha256(encoded([SEED, list(ids)])).digest()[:16], "little")
        BOOTSTRAP_CACHE[key] = np.random.Generator(np.random.PCG64(seed)).integers(0, len(ids), size=(count, len(ids)))
    return BOOTSTRAP_CACHE[key]


def intervals(point, samples, jackknife):
    """Compute percentile and participant-jackknife BCa confidence bounds.

    Args:
        point (float): Original estimator.
        samples (array-like): Bootstrap estimators.
        jackknife (array-like): Delete-one-participant estimates.
    Returns:
        dict: Both intervals and an explicit fallback reason when BCa degenerates.
    """
    samples, jack = np.asarray(samples, float), np.asarray(jackknife, float)
    if not np.isfinite(samples).all() or not np.isfinite(jack).all():
        raise ValueError("Undefined bootstrap/jackknife support")
    low, high = np.percentile(samples, [2.5, 97.5])
    reason, bca = None, [None, None]
    centered = jack.mean() - jack
    denominator = 6 * np.sum(centered ** 2) ** 1.5
    proportion = (np.sum(samples < point) + .5 * np.sum(samples == point)) / len(samples)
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
    return clean(dict(point=point, percentile_low=low, percentile_high=high,
        bca_low=bca[0], bca_high=bca[1], ci_low=selected[0], ci_high=selected[1],
        ci_method="percentile_fallback" if reason else "BCa", fallback_reason=reason,
        resamples=len(samples), confidence_level=.95))


def paired_intervals(values, ids):
    """Bootstrap paired participants for both mean and median contrasts.

    Args:
        values (array-like): Finite paired differences.
        ids (sequence[str]): Corresponding ordered participant IDs.
    Returns:
        dict: Mean and median confidence-interval records.
    """
    x = np.asarray(values, float)
    draws = x[bootstrap_indices(ids)]
    return {name: intervals(float(function(x)), function(draws, axis=1),
            [function(np.delete(x, i)) for i in range(len(x))])
            for name, function in (("mean", np.mean), ("median", np.median))}


def cluster_bootstrap(matrix, ids, count=RESAMPLES):
    """Resample complete participants, rejecting whole unsupported draws.

    Args:
        matrix (ndarray): Participants by cameras, retaining missing views as NaN.
        ids (sequence[str]): Matching ordered participant IDs.
        count (int): Number of accepted resamples.
    Returns:
        tuple: Camera-balanced resample estimators and rejected-draw count.
    """
    matrix=np.asarray(matrix,float)
    draws=bootstrap_indices(ids,count).copy()
    finite=np.isfinite(matrix).astype(float)
    if np.any(finite.sum(axis=0)==0):
        raise ValueError("Original sample lacks a required camera")
    rejected=0
    seed=int.from_bytes(hashlib.sha256(encoded([SEED,list(ids),"whole_draw_coverage_rejection",finite.tolist()])).digest()[:16],"little")
    rng=np.random.Generator(np.random.PCG64(seed))
    while True:
        counts=np.stack([(draws==i).sum(axis=1) for i in range(len(ids))],axis=1)
        denominator=counts@finite
        bad=np.flatnonzero(np.any(denominator==0,axis=1))
        if not len(bad):
            break
        rejected+=len(bad)
        draws[bad]=rng.integers(0,len(ids),size=(len(bad),len(ids)))
    return np.mean((counts@np.nan_to_num(matrix))/denominator,axis=1),rejected


def exact_sign_flips(matrix):
    """Enumerate every sign assignment for two-sided paired-mean tests.

    Args:
        matrix (ndarray): Participants by tests; each column has identical IDs.
    Returns:
        list[dict]: Exact tail counts divided by 2**n, without a Monte Carlo +1.
    """
    x = np.asarray(matrix, float)
    if x.ndim == 1:
        x = x[:, None]
    n, tests = x.shape
    if not 1 <= n <= 21 or not np.isfinite(x).all():
        raise ValueError("Exact enumeration requires 1..21 finite participants")
    observed = np.abs(np.sum(x, axis=0))
    tolerance = 8 * np.finfo(float).eps * np.maximum(1., np.sum(np.abs(x), axis=0))
    tails = np.zeros(tests, dtype=np.int64)
    # A bounded batch shares the same sign vectors across all matching tests.
    for start in range(0, 2**n, 4096):
        codes = np.arange(start, min(start + 4096, 2**n), dtype=np.uint32)
        signs = 1. - 2. * ((codes[:, None] >> np.arange(n, dtype=np.uint32)) & 1)
        permuted = np.abs(signs @ x)
        tails += np.sum(permuted >= observed - tolerance, axis=0)
    return [dict(statistic="absolute_paired_mean", statistic_value=float(observed[i]/n),
        n=n, assignments=2**n, extreme_assignments=int(tails[i]), p_value=float(tails[i]/(2**n)),
        comparison_roundoff_tolerance_sum=float(tolerance[i]), monte_carlo_error=0)
        for i in range(tests)]


def signed_rank(values):
    """Calculate an exact conditional signed-rank distribution with tied ranks.

    Args:
        values (array-like): Finite paired differences; zeros are discarded.
    Returns:
        dict: Wilcoxon statistic, exact p-value and explicit degenerate status.
    """
    values = np.asarray(values, float)
    x = values[values != 0]
    if not len(x):
        return dict(statistic=0., p_value=1., n_nonzero=0, zeros=len(values), reason="all_zero_differences")
    weights = np.rint(2 * rankdata(np.abs(x), method="average")).astype(int)
    distribution = np.zeros(int(weights.sum())+1, dtype=np.int64)
    distribution[0] = 1
    for weight in weights:
        distribution[weight:] += distribution[:-weight].copy()
    observed = min(int(weights[x > 0].sum()), int(weights[x < 0].sum()))
    return dict(statistic=observed/2, p_value=min(1., 2*int(distribution[:observed+1].sum())/(2**len(x))),
        n_nonzero=len(x), zeros=int(np.sum(values==0)), tied_absolute_ranks=len(np.unique(np.abs(x)))<len(x),
        reason=None, method="exact_conditional_average_ties_zero_discard")


def paired_rows(trials):
    """Form raw within-participant 0-degree minus oblique MAE differences.

    Args:
        trials (DataFrame): Trial metrics with frozen nominal grouping.
    Returns:
        list[dict]: All available participant-paired differences.
    """
    rows = []
    for (measurement, method), group in trials.groupby(["measurement", "method"], sort=True):
        pivot = group.pivot(index="subject", columns="camera", values="MAE")
        for camera in ("Cam0", "Cam1", "Cam3", "Cam4"):
            for subject in SUBJECTS:
                if subject in pivot.index and pd.notna(pivot.loc[subject, "Cam2"]) and pd.notna(pivot.loc[subject, camera]):
                    rows.append(dict(subject=subject, measurement=measurement, method=method,
                        comparison_camera=camera, comparison_view_degrees=CAMERAS[camera],
                        front_MAE=pivot.loc[subject, "Cam2"], comparison_MAE=pivot.loc[subject, camera],
                        difference=pivot.loc[subject, "Cam2"]-pivot.loc[subject, camera]))
    return clean(rows)


def laboratory_uncertainty(trials):
    """Bootstrap laboratory participants without changing camera weighting.

    Args:
        trials (DataFrame): Fifteen raw outcome/coordinate definitions.
    Returns:
        tuple: Absolute intervals, paired summaries and participant-paired values.
    """
    estimates = []
    for (measurement, method), group in trials.groupby(["measurement", "method"], sort=True):
        for metric in METRICS:
            matrix = group.pivot(index="subject", columns="camera", values=metric).reindex(index=SUBJECTS, columns=CAMERAS).to_numpy()
            samples,rejected=cluster_bootstrap(matrix,SUBJECTS)
            point = balanced(group, metric)
            jack = [balanced(group[group.subject != s], metric) for s in SUBJECTS]
            estimates.append(dict(measurement=measurement, method=method, metric=metric, scope="camera_balanced",
                n=9, pairs=len(group), rejected_whole_support_draws=rejected, frame_count=int(group.frame_count.sum()), repetitions=int(group.repetitions.sum()),
                **intervals(point, samples, jack)))
            for camera in CAMERAS:
                selected = group[group.camera == camera].set_index("subject").reindex([s for s in SUBJECTS if s in set(group[group.camera == camera].subject)])
                x = selected[metric].to_numpy()
                boot = x[bootstrap_indices(selected.index.tolist())].mean(axis=1)
                estimates.append(dict(measurement=measurement, method=method, metric=metric, scope="view",
                    camera=camera, view_angle_degrees=CAMERAS[camera], n=len(x),
                    frame_count=int(selected.frame_count.sum()), repetitions=int(selected.repetitions.sum()),
                    **intervals(float(x.mean()), boot, [np.delete(x,i).mean() for i in range(len(x))])))
    individual = paired_rows(trials)
    paired = []
    for key, group in pd.DataFrame(individual).groupby(["measurement", "method", "comparison_camera"], sort=True):
        group = group.set_index("subject").reindex([s for s in SUBJECTS if s in set(group.subject)])
        x = group.difference.to_numpy()
        paired.append(dict(measurement=key[0], method=key[1], comparison_camera=key[2], comparison_view_degrees=CAMERAS[key[2]],
            **describe(x), intervals=paired_intervals(x, group.index.tolist()),
            sign_flip=exact_sign_flips(x)[0], wilcoxon=signed_rank(x)))
    return estimates, paired, individual


def field_uncertainty(document):
    """Extend saved field contrasts without redefining baseline geometries.

    Args:
        document (dict): Existing participant contrasts and original summaries.
    Returns:
        list[dict]: All primary and uniform-time sensitivity intervals/tests.
    """
    groups = defaultdict(list)
    summaries = {field_key(r): r for r in document["summaries"]}
    for row in document["participants"]:
        if row["delta"] is not None:
            groups[field_key(row)].append(row)
    rows, batches = [], defaultdict(list)
    for key, selected in sorted(groups.items()):
        selected.sort(key=lambda r: int(r["participant"][11:]))
        ids = [r["participant"] for r in selected]
        x = np.array([r["delta"] for r in selected])
        original = summaries[key]
        row = {k: original[k] for k in ("condition", "comparison", "geometry", "phase_method", "measurement", "metric", "unit")}
        row.update(describe(x), intervals=paired_intervals(x, ids), wilcoxon=signed_rank(x),
            preserved_source_test=original["test"], preserved_holm_significant=original["test"].get("p_holm", 1.) < .05,
            participant_ids=ids, review_participant_ids=[r["participant"] for r in selected if r.get("review_flag")],
            analysis_role="primary" if key[3] == "peak_anchored" else "uniform_time_sensitivity")
        rows.append(row)
        batches[tuple(ids)].append((len(rows)-1, x))
    for ids, batch in batches.items():
        tests = exact_sign_flips(np.stack([x for _, x in batch], axis=1))
        for (index, _), result in zip(batch, tests):
            rows[index]["sign_flip"] = result
    return clean(rows)


def error_metrics(predicted, reference):
    """Score fixed held-out pairs without imputing or clipping predictions.

    Args:
        predicted (array-like): Raw or training-only calibrated estimates.
        reference (array-like): Same held-out laboratory samples.
    Returns:
        dict: MAE, RMSE and video-minus-lab signed bias.
    """
    error = np.asarray(predicted, float)-np.asarray(reference, float)
    if not len(error) or not np.isfinite(error).all():
        raise ValueError("Invalid fixed held-out pairs")
    return dict(MAE=float(np.mean(np.abs(error))), RMSE=float(np.sqrt(np.mean(error**2))), signed_bias=float(np.mean(error)))


def fit_transfer(training):
    """Fit offset and linear models with equal total weight per training adult.

    Args:
        training (dict[str, tuple]): Other adults' predicted/reference arrays.
    Returns:
        dict: Raw, offset and weighted OLS coefficients with training identities.
    """
    if len(training) < 2:
        raise ValueError("Insufficient independent training participants")
    biases, x_parts, y_parts, weights = [], [], [], []
    for subject, (x, y) in training.items():
        x, y = np.asarray(x, float), np.asarray(y, float)
        if not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Missing training support")
        biases.append(np.mean(x-y))
        x_parts.append(x); y_parts.append(y)
        # Every adult contributes weight one, irrespective of recording length.
        weights.append(np.full(len(x), 1/len(x)))
    x, y, w = np.concatenate(x_parts), np.concatenate(y_parts), np.concatenate(weights)
    design = np.column_stack([np.ones(len(x)), x])
    coefficients, _, rank, _ = np.linalg.lstsq(design*np.sqrt(w)[:, None], y*np.sqrt(w), rcond=None)
    if rank != 2:
        raise ValueError("Rank-deficient participant-weighted OLS")
    return dict(raw=(0., 1.), offset=(-float(np.mean(biases)), 1.), linear=tuple(coefficients.tolist()),
        training_participants=list(training), training_frame_counts={s:len(v[0]) for s,v in training.items()},
        training_participant_total_weights={s:1. for s in training}, train_mean_bias=float(np.mean(biases)))


def calibration_transfer(data):
    """Evaluate strictly disjoint LOSO transfer on every frozen joint frame.

    Args:
        data (dict): Saved coordinate frame tables and frozen manifests.
    Returns:
        tuple: Held-out metrics, coefficients, unavailable folds and summaries.
    """
    rows, coefficients, unavailable = [], [], []
    for measurement in JOINTS:
        for method in METHODS:
            for camera in CAMERAS:
                available = {s: data["frames"][s,camera,measurement,method] for s in SUBJECTS
                             if (s,camera,measurement,method) in data["frames"]}
                for held_out in SUBJECTS:
                    identity = dict(subject=held_out, camera=camera, measurement=measurement, method=method)
                    if held_out not in available:
                        unavailable.append(dict(identity, status="unavailable_held_out_view"))
                        continue
                    training = {s:(t.predicted.to_numpy(),t.reference.to_numpy()) for s,t in available.items() if s!=held_out}
                    fit = fit_transfer(training)
                    if held_out in fit["training_participants"]:
                        raise AssertionError("Train/test leakage")
                    test = available[held_out]
                    binding = hashlib.sha256(encoded(test.frame.astype(int).tolist())).hexdigest()
                    coefficients.append(dict(identity, **fit, held_out_frame_count=len(test), held_out_frame_ids_sha256=binding))
                    for model in ("raw", "offset", "linear"):
                        a,b = fit[model]
                        rows.append(dict(identity, model=model, **error_metrics(a+b*test.predicted.to_numpy(),test.reference.to_numpy()),
                            frame_count=len(test), held_out_frame_ids_sha256=binding, n_train=len(training)))
    summaries = []
    frame = pd.DataFrame(rows)
    for (measurement,method,model), group in frame.groupby(["measurement","method","model"],sort=True):
        for scope,camera in [("camera_balanced",None)]+[("view",c) for c in CAMERAS]:
            selected = group if camera is None else group[group.camera==camera]
            summaries.append(dict(measurement=measurement,method=method,model=model,scope=scope,camera=camera,
                n_participants=selected.subject.nunique(),pairs=len(selected),frame_count=int(selected.frame_count.sum()),
                **{m:balanced(selected,m) if camera is None else float(selected[m].mean()) for m in METRICS}))
    return clean(rows),clean(coefficients),unavailable,clean(summaries)


def summarize_trials(trials):
    """Describe camera-balanced and nominal-view trial metrics and contrasts.

    Args:
        trials (DataFrame): Trial rows in one explicitly labelled cohort.
    Returns:
        dict: Native-unit metrics, denominators and paired participant contrasts.
    """
    overall, views, pairs = [], [], []
    for (measurement,method), group in trials.groupby(["measurement","method"],sort=True):
        overall.append(dict(measurement=measurement,method=method,pairs=len(group),participants=group.subject.nunique(),
            frame_count=int(group.frame_count.sum()),repetitions=int(group.repetitions.sum()),
            **{m:balanced(group,m) for m in METRICS}))
        for camera, selected in group.groupby("camera",sort=True):
            views.append(dict(measurement=measurement,method=method,camera=camera,view_angle_degrees=CAMERAS[camera],n=len(selected),
                **{m:float(selected[m].mean()) for m in METRICS}))
    individuals=paired_rows(trials)
    for key, group in pd.DataFrame(individuals).groupby(["measurement","method","comparison_camera"],sort=True):
        pairs.append(dict(measurement=key[0],method=key[1],comparison_camera=key[2],**describe(group.difference)))
    return clean(dict(overall=overall,views=views,paired=pairs,paired_values=individuals))


def influence(trials):
    """Measure adult-level influence without changing any scored observation.

    Args:
        trials (DataFrame): Original frozen coordinate/depth trial metrics.
    Returns:
        tuple: Full fold records and min/max ranges with Subject 2/8 values.
    """
    folds, ranges = [], []
    for subject in SUBJECTS:
        summary=summarize_trials(trials[trials.subject!=subject])
        for row in summary["overall"]:
            folds.append(dict(row,omitted_subject=subject,scope="camera_balanced_MAE",value=row["MAE"]))
        for row in summary["paired"]:
            if row["comparison_camera"] in {"Cam0","Cam4"}:
                for stat in ("mean","median"):
                    folds.append(dict(row,omitted_subject=subject,scope="paired_"+stat,value=row[stat]))
    groups=defaultdict(list)
    for row in folds:
        groups[row["measurement"],row["method"],row["scope"],row.get("comparison_camera")].append(row)
    for key, group in groups.items():
        ranges.append(dict(measurement=key[0],method=key[1],scope=key[2],comparison_camera=key[3],
            minimum=min(r["value"] for r in group),maximum=max(r["value"] for r in group),
            omit_subject2=next(r["value"] for r in group if r["omitted_subject"]=="subject2"),
            omit_subject8=next(r["value"] for r in group if r["omitted_subject"]=="subject8")))
    return folds,ranges


def azimuth_sensitivity(trials):
    """Change only Subject 8 nominal group labels for the physical-sign check.

    Args:
        trials (DataFrame): Frozen trial metrics.
    Returns:
        dict: Nominal, swapped and excluded results with native paired values.
    """
    swapped=trials.copy()
    mask=swapped.subject=="subject8"
    swapped.loc[mask,"camera"]=swapped.loc[mask,"camera"].map(dict(Cam0="Cam4",Cam1="Cam3",Cam2="Cam2",Cam3="Cam1",Cam4="Cam0"))
    return {"nominal":summarize_trials(trials),"physical_swap":summarize_trials(swapped),
            "exclude_subject8":summarize_trials(trials[trials.subject!="subject8"])}


def timing_sensitivity(data):
    """Replay saved offsets descriptively without changing Session A eligibility.

    Args:
        data (dict): Sealed handoff, original manifests and numerical sources.
    Returns:
        dict: Three explicit cohorts, support changes and additive effect tables.
    """
    # Import-safe, read-only helpers; never invoke A.configure_runtime or a stage.
    from tools.secondary_analysis import analyze_lab_timing as timing
    audit={(r["subject"],r["camera"]):r for r in data["handoff"]["audit_45"]}
    index={(r["subject"],r["camera"]):r for r in data["originals"]}
    frozen_keys={(r["subject"],r["camera"]) for r in data["frozen"]}
    cohorts={"frozen_42":list(data["original"]),"frozen_42_plus_subject2":list(data["original"]),"all_45_v3_unverified":[]}
    supports=[];max_parity=0.
    for original in data["originals"]:
        key=original["subject"],original["camera"]
        offset=audit[key]["independent_offset_seconds"]
        manifest,primary=timing.rescore(original,offset)
        rows=[]
        for measurement in MEASURES:
            suffix="" if measurement=="squat_depth" else "_degrees"
            rows.append(dict(subject=key[0],camera=key[1],measurement=measurement,
                method="original_2d_vs_3d" if measurement=="trunk_inclination" else "image_3d_scaled",
                MAE=primary[measurement]["MAE"+suffix],RMSE=primary[measurement]["RMSE"+suffix],
                signed_bias=primary[measurement]["mean_bias"+suffix],frame_count=len(manifest["scored_frame_ids"]),
                repetitions=len(manifest["upright_anchors"])))
        cohorts["all_45_v3_unverified"].extend(rows)
        if key not in frozen_keys:
            if key[0]!="subject2" or not audit[key]["cycle_identity_verified"] or not audit[key]["strict_0_10s_precision"]:
                raise ValueError("Addition is not one of Subject 2's independently verified views")
            cohorts["frozen_42_plus_subject2"].extend(rows)
        supports.append(dict(subject=key[0],camera=key[1],saved_offset=original["saved_offset_seconds"],v3_offset=offset,
            original_frame_ids=original["scored_frame_ids"],sensitivity_frame_ids=manifest["scored_frame_ids"],
            original_upright_anchors=original["upright_anchors"],sensitivity_upright_anchors=manifest["upright_anchors"],
            scoring_event_windows=manifest["scoring_event_windows"],source_cycle_identity_verified=audit[key]["cycle_identity_verified"]))
        if key in frozen_keys:
            replay,_primary=timing.rescore(original,original["saved_offset_seconds"])
            if replay["scored_frame_ids"]!=original["scored_frame_ids"]:
                raise ValueError("Frozen timing replay frame mismatch")
            saved=read_json(ROOT/original["sources"]["metrics.json"])["primary_raw_mediapipe_vs_lab"]
            for m in MEASURES:
                for field,value in _primary[m].items():
                    if isinstance(value,(int,float)) and saved[m].get(field) is not None:
                        max_parity=max(max_parity,abs(value-saved[m][field]))
    if max_parity>1e-12:
        raise ValueError("Frozen timing replay differs above 1e-12")
    summaries={name:summarize_trials(pd.DataFrame(rows)) for name,rows in cohorts.items()}
    differences=[]
    for scope in ("overall","paired"):
        for i,row in enumerate(summaries["frozen_42"][scope]):
            two=summaries["frozen_42_plus_subject2"][scope][i];three=summaries["all_45_v3_unverified"][scope][i]
            for metric in (METRICS if scope=="overall" else ("mean","median","q25","q75")):
                differences.append(dict(measurement=row["measurement"],method=row["method"],scope=scope,
                    comparison_camera=row.get("comparison_camera"),metric=metric,frozen_42=row[metric],
                    frozen_42_plus_subject2=two[metric],all_45_v3_unverified=three[metric],
                    subject2_inclusion_effect=two[metric]-row[metric],v3_offset_effect=three[metric]-two[metric]))
    return clean(dict(cohorts=summaries,trial_rows=cohorts,support=supports,effects=differences,
        frozen_replay_max_delta=max_parity,all_45_pairs_cycle_identity_verified=False,
        corrected_45_manifest=None,status="descriptive_only_not_a_verified_corrected_cohort",
        blocking_reason="Subject7 Cam2 cycle3 bottom residual 0.3600000000000021 s; five-view gate propagated"))


def prepare(output, run_id):
    """Seal numerical inputs and prespecified analysis before any model fitting.

    Args:
        output (Path): New numerical root.
        run_id (str): Owned diagnostic identifier.
    Returns:
        dict: Preparation status and parity evidence.
    """
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Prepare requires a fresh output directory")
    owner=runtime(run_id)
    sources=verify_sources();data=load_inputs();parity=baseline_parity(data)
    for path in (Path(__file__),ROOT/"tools/secondary_analysis/test_uncertainty_holdout.py"):
        archived=owner/"provenance"/(path.stem+"_"+digest(path)[:16]+path.suffix)
        if not archived.exists():write_new(archived,path.read_bytes())
    spec=dict(schema_version=1,protocol_id="uncertainty_holdout_v1",run_id=run_id,seed=SEED,bootstrap_resamples=RESAMPLES,
        confidence_level=.95,primary_cohort="frozen_42",field_cohort="original_smartphone_n21",
        participant_ids=list(SUBJECTS),field_participant_ids=[f"participant{i}" for i in range(1,22)],
        estimator="equal participant means within each camera, then equal five-camera means; mean trial RMSE",
        bootstrap="whole participants with multiplicity; stable SHA256(seed, ordered IDs) PCG64 substreams",
        bootstrap_intervals="linear percentile and BCa; delete-participant acceleration; explicit percentile fallback",
        exact_test="exhaustive two-sided absolute paired mean; all 2^n assignments through n=21; no Monte Carlo +1",
        exact_test_tolerance="8*float64_eps*max(1,sum(abs(differences))) on absolute signed sums",
        wilcoxon="exact conditional DP with average tied ranks, zero removal; original field Holm results preserved separately",
        calibration_authorization="Researcher-authorized standalone secondary transfer exception to AGENTS 2.1; primary validation remains raw",
        calibration="per-view/method/outcome training-only mean offset and equal-participant-weight OLS; no clipping",
        missing_view_rule="record unavailable Subject2 Cam1/Cam3/Cam4 folds; no synthetic held-out values",
        timing="three descriptive cohorts; never change sealed A eligibility or issue corrected manifest",
        physical_azimuth="Subject8 Cam0/Cam4 and Cam1/Cam3 swap only; optical-axis yaw is not participant-centered camera azimuth",
        world_trunk="withheld: independent MediaPipe-world gravity registration not established",
        field_contrasts="7 condition-minus-baseline-LOO plus far-minus-near; 6 outcomes x MAE/RMSE x 2 phase methods; no invented angle contrast",
        figure=dict(width_inches=6.11,height_inches=7.60,pixels=[1833,2280],dpi=300,bbox_inches=None,
            layout="3x2",font="DejaVu Sans",tick_pt=9,legend_pt=9,label_pt=10,title_pt=10,
            contrast_statistic="paired median BCa CI; labelled percentile fallback",
            sensitivity="all six baseline MAEs divided by their own Frozen42 MAE; R/L never averaged"),
        public_dependencies=sources["public_dependencies"],
        required_code_dependencies={relative(ROOT/p):digest(ROOT/p) for p in ["tools/secondary_analysis/analyze_lab_timing.py","src/lab_validation/compare_validation_metrics.py"]},
        optional_local_provenance={relative(DIAGNOSTIC_ROOT/run_id):dict(required=False,scope="local_only")},
        software_versions={name:__import__("importlib.metadata",fromlist=["version"]).version(name) for name in ("numpy","pandas","scipy","matplotlib")},
        python_version=sys.version,statistical_core_sha256=statistical_hash(),all_three_subject2_views_verified=True,
        all_45_pairs_cycle_identity_verified=False,corrected_45_manifest=None)
    write_json(output/"protocol.json",spec)
    write_json(output/"input_inventory.json",dict(sources,schemas=dict(timing_handoff=3,audit_pairs=45,coordinate_protocol=2,
        coordinate_trial_rows=588,coordinate_paired_values=462,coordinate_paired_summaries=56,world_csvs=90,
        laboratory_definitions=15,field_summaries=192,primary_field_summaries=96)))
    write_json(output/"baseline_parity.json",parity)
    write_json(output/"frozen_42_manifest.json",dict(records=data["frozen"]))
    receipt(output,"prepare",[output/p for p in ["protocol.json","input_inventory.json","baseline_parity.json","frozen_42_manifest.json"]])
    return dict(stage="prepare",passed=True,parity=parity)


def run(output):
    """Execute sealed numerical analyses after successful preflight receipts.

    Args:
        output (Path): Prepared numerical root.
    Returns:
        dict: Completed analysis counts.
    """
    verify_receipt(output,"prepare")
    preflight=read_json(output/"preflight_test_receipt.json")
    if not preflight["passed"] or preflight["component_tests"]["tests_run"]!=62:
        raise ValueError("Component/preflight checks required before fitting")
    if (output/"run_receipt.json").exists():
        verify_receipt(output,"run")
        return dict(stage="run",resumed=True)
    data=load_inputs();paths=[]
    if not (output/"uncertainty_receipt.json").exists():
        absolute,paired,individual=laboratory_uncertainty(data["trials"])
        completed=[]
        for name,rows in [("laboratory_uncertainty",absolute),("laboratory_paired_contrasts",paired),("laboratory_paired_values",individual),
                          ("field_condition_uncertainty",field_uncertainty(data["field"]))]:
            completed+=export_rows(output,name,rows)
        receipt(output,"uncertainty",completed)
    checkpoint=verify_receipt(output,"uncertainty")
    paths += [ROOT/p for p in checkpoint["files"]]+[output/"uncertainty_receipt.json"]
    print("Uncertainty and exhaustive paired tests completed",flush=True)
    if not (output/"holdout_receipt.json").exists():
        transfer,coefficients,unavailable,summary=calibration_transfer(data)
        folds,ranges=influence(data["trials"]);completed=[]
        for name,rows in [("loso_transfer_trials",transfer),("loso_coefficients",coefficients),("loso_unavailable_folds",unavailable),
                          ("loso_transfer_summary",summary),("loso_influence_folds",folds),("loso_influence_ranges",ranges)]:
            completed+=export_rows(output,name,rows)
        azimuth=azimuth_sensitivity(data["trials"])
        write_json(output/"subject8_azimuth_sensitivity.json",azimuth);completed.append(output/"subject8_azimuth_sensitivity.json")
        for component in ("overall","views","paired","paired_values"):
            completed+=export_rows(output,"subject8_"+component,[dict(r,scenario=scenario) for scenario,s in azimuth.items() for r in s[component]])
        receipt(output,"holdout",completed)
    checkpoint=verify_receipt(output,"holdout")
    paths += [ROOT/p for p in checkpoint["files"]]+[output/"holdout_receipt.json"]
    print("LOSO and physical-azimuth sensitivities completed",flush=True)
    if not (output/"timing_receipt.json").exists():
        timing=timing_sensitivity(data);completed=[]
        write_json(output/"timing_sensitivity.json",timing);completed.append(output/"timing_sensitivity.json")
        for component in ("overall","views","paired","paired_values"):
            completed+=export_rows(output,"timing_"+component,[dict(r,cohort=cohort) for cohort,s in timing["cohorts"].items() for r in s[component]])
        completed+=export_rows(output,"timing_effects",timing["effects"])
        completed+=export_rows(output,"timing_scoring_support",timing["support"])
        receipt(output,"timing",completed)
    checkpoint=verify_receipt(output,"timing")
    paths += [ROOT/p for p in checkpoint["files"]]+[output/"timing_receipt.json"]
    receipt(output,"run",paths)
    return dict(stage="run",passed=True,laboratory_intervals=270,paired_contrasts=60,field_contrasts=192,
                transfer_trial_rows=1512,evaluable_fold_contexts=504,unavailable_fold_contexts=36)


def text_geometry(fig):
    """Measure actual visible text at the final publication resolution.

    Args:
        fig (Figure): Fully drawn 300-DPI figure.
    Returns:
        dict: Text bounds, minimum font, clipping and positive-area overlaps.
    """
    from matplotlib.text import Text
    fig.canvas.draw();renderer=fig.canvas.get_renderer();hidden=set();items=[]
    for axis in fig.axes:
        for coordinate,limits in ((axis.xaxis,axis.get_xlim()),(axis.yaxis,axis.get_ylim())):
            lo,hi=sorted(limits)
            for tick in coordinate.get_major_ticks()+coordinate.get_minor_ticks():
                if not lo-1e-12<=tick.get_loc()<=hi+1e-12:
                    hidden.update((id(tick.label1),id(tick.label2)))
    for artist in fig.findobj(Text):
        if id(artist) in hidden or not artist.get_visible() or not artist.get_text().strip():
            continue
        box=artist.get_window_extent(renderer)
        if box.width>0 and box.height>0:
            items.append(dict(text=artist.get_text(),fontsize=float(artist.get_fontsize()),
                bounds=[float(box.x0),float(box.y0),float(box.x1),float(box.y1)]))
    width,height=fig.canvas.get_width_height()
    clipped=[r for r in items if r["bounds"][0]<0 or r["bounds"][1]<0 or r["bounds"][2]>width or r["bounds"][3]>height]
    overlap=[]
    for i,a in enumerate(items):
        x0,y0,x1,y1=a["bounds"]
        for b in items[i+1:]:
            u0,v0,u1,v1=b["bounds"]
            if min(x1,u1)-max(x0,u0)>.15 and min(y1,v1)-max(y0,v0)>.15:
                overlap.append([a["text"],b["text"]])
    return dict(minimum_font_points=min(r["fontsize"] for r in items),text_artists=items,
        clipped_text=clipped,text_overlaps=overlap,zero_clipping=not clipped,zero_text_overlap=not overlap)


def publication_figure(paired, transfer, timing, azimuth):
    """Render the approved bilateral 3-by-2 artwork entirely in memory.

    Args:
        paired (list[dict]): Frozen participant-paired median intervals.
        transfer (list[dict]): Camera-balanced held-out transfer metrics.
        timing (dict): Three descriptive timing cohorts.
        azimuth (dict): Nominal, physical-swap and excluded Subject 8 results.
    Returns:
        tuple: Figure, geometry evidence, exact plotted data and rendered PNG bytes.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    plotted=[];fallbacks=[]
    view_colors={"Cam0":"#0072B2","Cam4":"#D55E00"}
    model_colors={"raw":"#555555","offset":"#009E73","linear":"#CC79A7"}
    method_labels=["Image 3D","Image 2D","World 3D"]
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":9,"axes.labelsize":10,"axes.titlesize":10,
                         "xtick.labelsize":9,"ytick.labelsize":9,"legend.fontsize":9,"savefig.bbox":None}):
        fig=plt.figure(figsize=(6.11,7.60),dpi=300,layout=None)
        axes=[[fig.add_axes([.18,b,.29,.18]),fig.add_axes([.675,b,.30,.18])] for b in (.715,.425,.135)]
        for row,base in enumerate(("knee","hip")):
            left,right=axes[row]
            labels=method_labels.copy()
            for mi,method in enumerate(METHODS):
                for si,side in enumerate(("right","left")):
                    measure=side+"_"+base;marker="o" if side=="right" else "s"
                    for vi,camera in enumerate(("Cam0","Cam4")):
                        source=next(r for r in paired if r["measurement"]==measure and r["method"]==method and r["comparison_camera"]==camera)
                        interval=source["intervals"]["median"];x=source["median"];y=mi+(-.27,-.09,.09,.27)[si*2+vi]
                        left.plot([interval["ci_low"],interval["ci_high"]],[y,y],color=view_colors[camera],lw=1)
                        left.plot(x,y,marker=marker,color=view_colors[camera],ms=3.5,ls="none")
                        if interval["fallback_reason"]:
                            labels[mi]=method_labels[mi]+"†";fallbacks.append([measure,method,camera])
                        plotted.append(dict(panel="ABCDEF"[row*2],kind="contrast",measurement=measure,method=method,
                            comparison_camera=camera,x=x,y=y,ci_low=interval["ci_low"],ci_high=interval["ci_high"],
                            ci_method=interval["ci_method"],statistic="median"))
                    for model_index,model in enumerate(("raw","offset","linear")):
                        source=next(r for r in transfer if r["measurement"]==measure and r["method"]==method and r["model"]==model and r["scope"]=="camera_balanced")
                        y=mi+(-.32,-.192,-.064,.064,.192,.32)[si*3+model_index]
                        right.plot(source["MAE"],y,marker=marker,color=model_colors[model],ms=3.5,ls="none")
                        plotted.append(dict(panel="ABCDEF"[row*2+1],kind="transfer",measurement=measure,method=method,
                            model=model,x=source["MAE"],y=y))
            left.set_yticks(range(3),labels);right.set_yticks(range(3),method_labels)
            for axis in (left,right):
                axis.set_ylim(2.6,-.6)
            left.set_xlabel("0° minus oblique MAE (°)")
            right.set_xlabel("Held-out MAE (°)")
            left.set_title(("A  Knee contrasts" if row==0 else "C  Geometric hip proxies"),loc="left",pad=8)
            right.set_title(("B  Knees: LOSO transfer" if row==0 else "D  Hip proxies: LOSO"),loc="left",pad=8)
            left.axvline(0,color=".65",lw=.7,ls="--",zorder=0)
        trunk=axes[2][0];trunk_labels=["Original\n3D-lab","Orthographic\n2D"]
        for mi,method in enumerate(("original_2d_vs_3d","orthographic_camera_plane")):
            for vi,camera in enumerate(("Cam0","Cam4")):
                source=next(r for r in paired if r["measurement"]=="trunk_inclination" and r["method"]==method and r["comparison_camera"]==camera)
                interval=source["intervals"]["median"];y=mi+(-.12,.12)[vi]
                trunk.plot([interval["ci_low"],interval["ci_high"]],[y,y],color=view_colors[camera],lw=1)
                trunk.plot(source["median"],y,"o",color=view_colors[camera],ms=3.5)
                if interval["fallback_reason"]:
                    if "†" not in trunk_labels[mi]:trunk_labels[mi]=trunk_labels[mi].replace("\n","†\n",1)
                    fallbacks.append(["trunk_inclination",method,camera])
                plotted.append(dict(panel="E",kind="contrast",measurement="trunk_inclination",method=method,
                    comparison_camera=camera,x=source["median"],y=y,ci_low=interval["ci_low"],ci_high=interval["ci_high"],
                    ci_method=interval["ci_method"],statistic="median"))
        trunk.set_yticks([0,1],trunk_labels);trunk.set_ylim(1.55,-.55)
        trunk.axvline(0,color=".65",lw=.7,ls="--",zorder=0)
        trunk.set_xlabel("0° minus oblique MAE (°)");trunk.set_title("E  Trunk contrasts",loc="left",pad=8)
        sensitivity=axes[2][1]
        baselines={r["measurement"]:r["MAE"] for r in timing["cohorts"]["frozen_42"]["overall"]}
        scenarios=[("+S2 views",timing["cohorts"]["frozen_42_plus_subject2"]["overall"],"#0072B2","o"),
                   ("All 45 v3*",timing["cohorts"]["all_45_v3_unverified"]["overall"],"#D55E00","s"),
                   ("S8 swap",azimuth["physical_swap"]["overall"],"#009E73","^")]
        for scenario_index,(scenario,records,color,marker) in enumerate(scenarios):
            for mi,measurement in enumerate(MEASURES):
                method="original_2d_vs_3d" if measurement=="trunk_inclination" else "image_3d_scaled"
                source=next(r for r in records if r["measurement"]==measurement and r["method"]==method)
                ratio=source["MAE"]/baselines[measurement];y=mi+(-.2,0,.2)[scenario_index]
                sensitivity.plot(ratio,y,color=color,marker=marker,ms=3.5,ls="none")
                plotted.append(dict(panel="F",kind="sensitivity",scenario=scenario,measurement=measurement,method=method,
                    native_MAE=source["MAE"],baseline_MAE=baselines[measurement],x=ratio,y=y))
        sensitivity.axvline(1,color=".5",lw=.8,ls="--")
        sensitivity.set_yticks(range(6),["R knee","L knee","R hip proxy","L hip proxy","Trunk","Depth"])
        sensitivity.set_ylim(5.6,-.6);sensitivity.set_xlabel("MAE / Frozen 42 MAE")
        sensitivity.set_title("F  Descriptive sensitivity",loc="left",pad=8)
        for pair in axes:
            for axis in pair:
                axis.xaxis.set_major_locator(MaxNLocator(3))
                axis.tick_params(length=3,pad=3)
                axis.spines[["top","right"]].set_visible(False)
                axis.grid(axis="x",color=".92",lw=.5,zorder=0)
        fig.legend([Line2D([],[],color=view_colors[c],lw=1,marker="o",ms=3.5) for c in ("Cam0","Cam4")],
            ["−70°","+70°"],loc="upper center",bbox_to_anchor=(.315,.998),ncol=2,frameon=False,borderpad=.2,columnspacing=1.)
        fig.legend([Line2D([],[],color=model_colors[m],marker="o",ms=3.5,ls="none") for m in ("raw","offset","linear")],
            ["Raw","Offset","Linear"],loc="upper center",bbox_to_anchor=(.80,.998),ncol=3,frameon=False,borderpad=.2,
            handletextpad=.3,columnspacing=.65,handlelength=.8)
        fig.legend([Line2D([],[],color=".2",marker=m,ms=4,ls="none") for m in ("o","s")],
            ["Right","Left"],loc="center",bbox_to_anchor=(.5,.949),ncol=2,frameon=False,handlelength=1.)
        legend=[Line2D([],[],color=".5",ls="--",lw=.8)]+[Line2D([],[],color=c,marker=m,ms=3.5,ls="none") for _,_,c,m in scenarios]
        fig.legend(legend,["Frozen 42"]+[s[0] for s in scenarios],loc="center",bbox_to_anchor=(.80,.043),
            ncol=2,frameon=False,columnspacing=.8,handletextpad=.4,handlelength=1.)
        fig.text(.16,.058,"Median; 95% CI",fontsize=9)
        fig.text(.16,.035,"† Percentile fallback",fontsize=9)
        fig.text(.16,.007,"* Unverified timing cohort",fontsize=9,va="bottom")
        geometry=text_geometry(fig)
        geometry.update(width_inches=6.11,height_inches=7.60,pixels=list(fig.canvas.get_width_height()),dpi=300,
            bbox_inches=None,layout="3x2",contrast_statistic="paired median",fallback_points=fallbacks,
            sensitivity_scale="native camera-balanced MAE divided by its own Frozen42 MAE")
        buffer=io.BytesIO();fig.savefig(buffer,format="png",dpi=300,bbox_inches=None)
        return fig,geometry,clean(plotted),buffer.getvalue()


def manuscript_report(output, verification):
    """Build complete native-unit results tables from sealed numerical artifacts.

    Args:
        output (Path): Completed numerical root.
        verification (dict): Actual final and public numerical test counts.
    Returns:
        str: Manuscript-ready Markdown with all primary requested results.
    """
    def rows(name):
        """Read a numerical output table."""
        return read_json(output/(name+".json"))["rows"]
    def number(value):
        """Format readable results; unrounded values remain in CSV/JSON."""
        return "NA" if value is None else f"{value:.6g}" if isinstance(value,(float,int)) else str(value)
    def ci(item):
        """Format an estimator and its selected confidence interval."""
        return f"{number(item['point'])} [{number(item['ci_low'])}, {number(item['ci_high'])}]"+("†" if item["fallback_reason"] else "")
    def quartile(item):
        """Format a paired descriptive median and IQR with its exact n."""
        return f"{number(item['median'])} [{number(item['q25'])}, {number(item['q75'])}]; n={item['n']}"
    lines=["# Session C: uncertainty, holdout and descriptive sensitivities","",
        "All primary validation remains raw. Offset and linear models are an explicitly authorized standalone secondary LOSO transfer experiment. "
        "Geometric hip proxies are not anatomical joint-coordinate-system hip angles. Depth has normalized-length units; other outcomes are degrees.","",
        "The frozen cohort has nine adults, 42 pairs, 22,860 frames and 131 repetition-view windows. "
        "Session A remains blocked: all_three_subject2_views_verified=true, all_45_pairs_cycle_identity_verified=false, corrected_45_manifest=null. "
        "The root failure is Subject 7 Cam2 Cycle 3 (0.3600000000000021 s); its five-view gate propagates to all Subject 7 views.","",
        "Camera-balanced estimators average participants within each camera and then the five camera means; RMSE is a mean of trial RMSEs. "
        "Bootstrap resamples whole participants (seed 20261203; B=10,000). Bounds are BCa unless marked † for an explicitly recorded percentile fallback. "
        "Exact sign-flip tests use the paired mean, not the plotted median. Absolute errors receive CIs without a null-zero hypothesis test. "
        "Small convenience-sample bounds and p-values are descriptive; they do not establish population or causal significance.","",
        "## Baseline parity","", "```json",json.dumps(read_json(output/"baseline_parity.json"),indent=2),"```",""]
    def table(title,headers,values):
        """Append a rectangular Markdown table without changing numeric sources."""
        lines.extend(["## "+title,"","| "+" | ".join(headers)+" |","|"+"---|"*len(headers)])
        lines.extend("| "+" | ".join(str(v) for v in row)+" |" for row in values);lines.append("")
    absolute=[r for r in rows("laboratory_uncertainty") if r["scope"]=="camera_balanced"]
    absolute_index={(r["measurement"],r["method"],r["metric"]):r for r in absolute}
    identities=sorted(set((r["measurement"],r["method"]) for r in absolute))
    table("Laboratory camera-balanced estimates and participant-clustered 95% CIs",
          ["Outcome","Method","MAE [95% CI]","RMSE [95% CI]","Bias [95% CI]"],
          [[m,method]+[ci(absolute_index[m,method,k]) for k in METRICS] for m,method in identities])
    paired=rows("laboratory_paired_contrasts")
    table("Principal 0° minus oblique MAE contrasts",["Outcome","Method","View","Mean [95% CI]","Median [95% CI]","n","Exact sign-flip p","Exact Wilcoxon p"],
        [[r["measurement"],r["method"],CAMERAS[r["comparison_camera"]],ci(r["intervals"]["mean"]),ci(r["intervals"]["median"]),r["n"],
          number(r["sign_flip"]["p_value"]),number(r["wilcoxon"]["p_value"])] for r in paired if r["comparison_camera"] in {"Cam0","Cam4"}])
    field=[r for r in rows("field_condition_uncertainty") if r["analysis_role"]=="primary"]
    table("Primary peak-anchored field contrasts",["Condition","Outcome","Metric","Mean [95% CI]","Median [95% CI]","n","Exact sign-flip p","Preserved Wilcoxon Holm p","Holm <0.05"],
        [[r["condition"],r["measurement"],r["metric"],ci(r["intervals"]["mean"]),ci(r["intervals"]["median"]),r["n"],
          number(r["sign_flip"]["p_value"]),number(r["preserved_source_test"].get("p_holm")),r["preserved_holm_significant"]] for r in field])
    lines.extend(["The field cohort is participant1–participant21. Baggy pairs have n=20; other primary contrasts have n=21. "
        "Seven condition-minus-baseline-LOO comparisons and far-minus-near distance are retained. Straight-on and 45° baseline geometries are distinct. "
        "No separate field angle contrast is invented. Original Holm corrections belong to the saved exact Wilcoxon families, not the new sign-flip tests. "
        "All 96 uniform-time sensitivity results, review flags and participant IDs remain in the numerical tables.",""])
    ranges=rows("loso_influence_ranges")
    table("LOSO influence ranges (camera-balanced MAE)",["Outcome","Method","Minimum","Maximum","Omit Subject 2","Omit Subject 8"],
        [[r["measurement"],r["method"]]+[number(r[k]) for k in ["minimum","maximum","omit_subject2","omit_subject8"]]
         for r in ranges if r["scope"]=="camera_balanced_MAE"])
    table("LOSO principal paired-median ranges",["Outcome","Method","View","Minimum","Maximum","Omit Subject 2","Omit Subject 8"],
        [[r["measurement"],r["method"],CAMERAS[r["comparison_camera"]]]+[number(r[k]) for k in ["minimum","maximum","omit_subject2","omit_subject8"]]
         for r in ranges if r["scope"]=="paired_median"])
    az=read_json(output/"subject8_azimuth_sensitivity.json")
    table("Subject 8 physical-azimuth sensitivity: camera-balanced MAE",["Outcome","Method","Nominal (42 pairs)","Physically swapped (42)","Excluded (37)"],
        [[m,method]+[number(next(r["MAE"] for r in az[s]["overall"] if (r["measurement"],r["method"])==(m,method)))
         for s in ["nominal","physical_swap","exclude_subject8"]] for m,method in identities])
    table("Subject 8 sensitivity: principal paired contrasts",["Outcome","Method","View","Nominal median [IQR]; n","Swapped","Excluded"],
        [[r["measurement"],r["method"],CAMERAS[r["comparison_camera"]]]+[quartile(next(x for x in az[s]["paired"]
           if (x["measurement"],x["method"],x["comparison_camera"])==(r["measurement"],r["method"],r["comparison_camera"])))
          for s in ["nominal","physical_swap","exclude_subject8"]]
         for r in az["nominal"]["paired"] if r["comparison_camera"] in {"Cam0","Cam4"}])
    lines.extend(["Subject 8 optical-axis yaw reverses camera order; the sensitivity changes only grouping. Optical-axis yaw is not camera-location azimuth about the participant. "
        "World 3D trunk agreement remains withheld because its gravity registration is independently unverified.",""])
    transfer=rows("loso_transfer_summary")
    def transfer_mae(m,method,model,scope,camera):
        """Look up one prespecified held-out aggregation."""
        return next(r["MAE"] for r in transfer if (r["measurement"],r["method"],r["model"],r["scope"],r["camera"])==(m,method,model,scope,camera))
    table("Strict LOSO transfer MAE: Raw / Offset / Linear",["Outcome","Method","Camera-balanced","0°","−70°"],
        [[m,method]+[" / ".join(number(transfer_mae(m,method,model,scope,camera)) for model in ("raw","offset","linear"))
         for scope,camera in [("camera_balanced",None),("view","Cam2"),("view","Cam0")]] for m in JOINTS for method in METHODS])
    verdict=[]
    for m in JOINTS:
        for scope,camera in [("camera_balanced",None),("view","Cam2"),("view","Cam0")]:
            world=transfer_mae(m,"world_3d_metric","raw",scope,camera)
            comparators=[transfer_mae(m,method,model,scope,camera) for method in METHODS[:2] for model in ("raw","offset","linear")]
            verdict.append([m,"balanced" if camera is None else str(CAMERAS[camera])+"°",number(world),number(min(comparators)),world<min(comparators)])
    table("Does raw World 3D beat every prespecified image transfer variant?",["Outcome","Scope","World raw MAE","Lowest image variant MAE","World strictly lower"],verdict)
    lines.extend(["Comparing the lowest observed variant is descriptive, not nested model selection or a claim about a selected deployed calibration. "
        "No calibration uses the held-out participant. There are 504 evaluable view/method/outcome fold contexts and 36 explicitly unavailable Subject 2 contexts. "
        "All 1,512 held-out model rows preserve the exact frozen scored frames; RMSE, bias, coefficients and training identities are in the numerical tables.",""])
    timing=read_json(output/"timing_sensitivity.json");names=["frozen_42","frozen_42_plus_subject2","all_45_v3_unverified"]
    table("Descriptive timing sensitivity: native-unit camera-balanced MAE",["Outcome","Frozen 42","Frozen 42 + verified S2 views","All 45 v3 UNVERIFIED","Inclusion (2−1)","Offset (3−2)"],
        [[r["measurement"]]+[number(r[k]) for k in ["frozen_42","frozen_42_plus_subject2","all_45_v3_unverified","subject2_inclusion_effect","v3_offset_effect"]]
         for r in timing["effects"] if r["scope"]=="overall" and r["metric"]=="MAE"])
    table("Timing cohort denominators",["Cohort","Pairs","Participants","Scored frames","Repetition-view windows"],
        [[name]+[timing["cohorts"][name]["overall"][0][k] for k in ["pairs","participants","frame_count","repetitions"]] for name in names])
    table("Descriptive timing: principal paired contrasts",["Outcome","View","Frozen median [IQR]; n","S2 inclusion","All 45 v3 UNVERIFIED","Median inclusion shift","Median offset shift"],
        [[r["measurement"],CAMERAS[r["comparison_camera"]]]+[quartile(timing["cohorts"][name]["paired"][i]) for name in names]+
         [number(timing["cohorts"][names[1]]["paired"][i]["median"]-r["median"]),
          number(timing["cohorts"][names[2]]["paired"][i]["median"]-timing["cohorts"][names[1]]["paired"][i]["median"])]
         for i,r in enumerate(timing["cohorts"][names[0]]["paired"]) if r["comparison_camera"] in {"Cam0","Cam4"}])
    all_intervals=[r for r in rows("laboratory_uncertainty")]+[v for r in paired+rows("field_condition_uncertainty") for v in r["intervals"].values()]
    reasons=defaultdict(int)
    for item in all_intervals:
        if item["fallback_reason"]:reasons[item["fallback_reason"]]+=1
    lines.extend(["## BCa fallback accounting","",json.dumps(dict(reasons),sort_keys=True),"",
        "## Artwork and verification","", "```json",json.dumps({"figure":{k:v for k,v in read_json(output/"figure_verification.json").items() if k not in {"text_artists","fallback_points"}},
            "tests":verification},indent=2),"```","",
        "Complete native-unit CSV/JSON tables retain both sides and every oblique view. Full pytest is deferred to v1.1.0 release verification.",""])
    return "\n".join(lines)


def finalize(output):
    """Seal artwork, handoff, actual verification results and complete report.

    Args:
        output (Path): Completed numerical run.
    Returns:
        dict: Final completion and test status.
    """
    import subprocess
    from PIL import Image
    if (output/"finalize_receipt.json").exists():
        verify_receipt(output,"finalize")
        return dict(stage="finalize",resumed=True)
    verify_receipt(output,"prepare");verify_receipt(output,"run")
    spec=read_json(output/"protocol.json")
    def rows(name):
        """Load a completed numerical result table."""
        return read_json(output/(name+".json"))["rows"]
    if (output/"artwork_receipt.json").exists():
        verify_receipt(output,"artwork")
    else:
        fig,geometry,plotted,png=publication_figure(rows("laboratory_paired_contrasts"),rows("loso_transfer_summary"),
            read_json(output/"timing_sensitivity.json"),read_json(output/"subject8_azimuth_sensitivity.json"))
        import matplotlib.pyplot as plt
        plt.close(fig)
        if geometry["minimum_font_points"]<9 or not geometry["zero_clipping"] or not geometry["zero_text_overlap"]:
            print(json.dumps(geometry,ensure_ascii=False),flush=True)
            raise ValueError("Publication geometry failed before any artwork writes")
        with Image.open(io.BytesIO(png)) as image:
            if image.size!=(1833,2280) or any(abs(d-300)>.01 for d in image.info["dpi"]):
                raise ValueError("Unexpected PNG geometry")
            geometry["png_dpi_metadata"]=list(image.info["dpi"])
        write_new(output/"lab_uncertainty_holdout_publication.png",png)
        write_json(output/"figure_verification.json",geometry)
        write_json(output/"figure_data.json",dict(rows=plotted))
        receipt(output,"artwork",[output/p for p in ["lab_uncertainty_holdout_publication.png","figure_verification.json","figure_data.json"]])
    if not (output/"uncertainty_handoff.json").exists():
        dependencies={relative(p):digest(p) for p in output.iterdir() if p.is_file()}
        handoff=dict(schema_version=1,protocol_id=spec["protocol_id"],status="complete_secondary_analysis",
            primary_cohort="frozen_42",all_three_subject2_views_verified=True,all_45_pairs_cycle_identity_verified=False,
            corrected_45_manifest=None,timing_sensitivity_status="descriptive_unverified_not_a_corrected_cohort",
            public_dependencies=dependencies,optional_local_provenance=spec["optional_local_provenance"],
            statistical_core_sha256=statistical_hash(),calibration_scope="authorized secondary LOSO only; primary raw unchanged")
        write_json(output/"uncertainty_handoff.json",handoff)
        write_new(output/"uncertainty_handoff.sha256",(digest(output/"uncertainty_handoff.json")+"  uncertainty_handoff.json\n").encode())
    results={}
    for public in (False,True):
        command=[sys.executable,"-B",str(ROOT/"tools/secondary_analysis/test_uncertainty_holdout.py"),"--phase","final","--output-dir",str(output)]
        if public:command.append("--public-numerical")
        proc=subprocess.run(command,cwd=ROOT,text=True,capture_output=True)
        if proc.returncode:
            print(proc.stdout,proc.stderr,flush=True)
            raise ValueError("Final numerical test failure")
        result=json.loads(proc.stdout.strip().splitlines()[-1]);results["public_numerical" if public else "final"]=result
    results["component"]=read_json(output/"component_test_receipt.json")
    results["preflight"]=read_json(output/"preflight_test_receipt.json")
    results["pytest"]="deferred to v1.1.0 release verification"
    write_json(output/"verification_results.json",results)
    write_new(output/"manuscript_results.md",manuscript_report(output,results).encode("utf-8"))
    files={relative(p):digest(p) for p in output.iterdir() if p.is_file()}
    write_json(output/"verification_receipt.json",dict(schema_version=1,files=files,statistical_core_sha256=statistical_hash()))
    write_new(output/"verification_receipt.sha256",(digest(output/"verification_receipt.json")+"  verification_receipt.json\n").encode())
    receipt(output,"finalize",list(output.iterdir()))
    return dict(stage="finalize",passed=True,tests=results,publication_figure=relative(output/"lab_uncertainty_holdout_publication.png"))


def main(argv=None):
    """Dispatch only the requested exclusively written Session C stage.

    Args:
        argv (list[str] or None): CLI arguments or process arguments.
    Returns:
        None: Prints compact stage status, raising on failed checks/collisions.
    """
    if '--verify' in (sys.argv[1:] if argv is None else argv):
        return PUBLIC_RELEASE.public_verify('test_uncertainty_holdout.py')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("prepare","run","finalize"),required=True)
    parser.add_argument("--output-dir",default="outputs/validation_extensions/uncertainty")
    parser.add_argument("--run-id")
    args=parser.parse_args(argv);output=resolve_output(args.output_dir)
    run_id=args.run_id or (read_json(output/"protocol.json")["run_id"] if args.stage!="prepare" else datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    owner=runtime(run_id)
    install_write_guard(output,owner)
    if str(ROOT) not in sys.path:
        sys.path.insert(0,str(ROOT))
    result=prepare(output,run_id) if args.stage=="prepare" else run(output) if args.stage=="run" else finalize(output)
    print(json.dumps(clean(result),ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
