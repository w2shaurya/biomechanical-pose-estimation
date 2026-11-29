"""Shared numerical and isolation utilities for secondary analyses only."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode = True
OUT = Path("outputs/secondary_analyses")
RUNTIME = OUT / "_runtime"
RUNTIME.mkdir(parents=True, exist_ok=True)
for _name in ("tmp", "mpl"):
    (RUNTIME / _name).mkdir(exist_ok=True)
for _key in ("TMP", "TEMP", "TMPDIR"):
    os.environ[_key] = str((RUNTIME / "tmp").resolve())
tempfile.tempdir = str((RUNTIME / "tmp").resolve())
os.environ["MPLCONFIGDIR"] = str((RUNTIME / "mpl").resolve())
os.environ["MPLBACKEND"] = "Agg"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"


def permitted(path):
    if isinstance(path, int) or path is None:
        return
    resolved = Path(path).resolve()
    roots = (Path("tools/secondary_analysis").resolve(), OUT.resolve())
    if not any(resolved.is_relative_to(root) for root in roots):
        raise PermissionError("Secondary analysis attempted a write outside permitted trees")


def _audit(event, args):
    if event == "open":
        path, mode, flags = args
        if (mode and any(c in mode for c in "wax+")) or (flags and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)):
            permitted(path)
    elif event in {"os.mkdir", "os.remove", "os.rmdir", "os.chmod", "os.utime"}:
        permitted(args[0])
    elif event in {"os.rename", "os.link", "os.symlink"}:
        permitted(args[0]); permitted(args[1])


sys.addaudithook(_audit)

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.smartphone_experiments.analysis_common import (
    ALL_TRIALS, BASELINE_GROUPS, MEASUREMENTS, METHODS, PHASE_GRID,
    icc_a1, load_participant, normalize_repetition, peak_value,
    waveform_distribution, waveform_error,
)
from src.lab_validation.compare_validation_metrics import (
    TIME_SERIES_MEASUREMENTS, PEAK_FLEXION_MEASUREMENTS, _metrics,
    detect_depth_repetitions, calculate_peak_flexion_metrics, calculate_squat_depth_metrics,
)

STUDENT = Path("outputs/raw_smartphone_kinematics/segmentation_v3")
RAW = Path("outputs/raw_smartphone_kinematics")
REPORTS = Path("outputs/statistical_analysis")
LAB = Path("outputs/lab_validation/v4/squats1")
PARTICIPANTS = [f"participant{i}" for i in range(1, 22)]
CAMERAS = {"Cam0": -70, "Cam1": -45, "Cam2": 0, "Cam3": 45, "Cam4": 70}
PERTURBATIONS = [c for c in ALL_TRIALS if not c.startswith("Base")]
FILTERS = {"unsmoothed": None, "savgol_w7_p2": 7, "savgol_w11_p2_locked": 11, "savgol_w15_p2": 15}
_WRITTEN_THIS_PROCESS = set()


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [safe(v) for v in value]
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, Path):
        if value.is_absolute():
            raise ValueError("Absolute paths cannot be exported")
        return value.as_posix()
    if isinstance(value, str):
        if re.search(r"\b[A-Za-z]:[\\/]", value) or value.startswith(("/", "\\\\")):
            raise ValueError("Absolute source paths cannot be exported")
        return value
    raise TypeError(f"Unsupported export type: {type(value).__name__}")


def read_json(path):
    def invalid(token):
        raise ValueError(f"Non-finite JSON token: {token}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=invalid)


def write_bytes(path, content):
    path = Path(path); permitted(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() == content:
            return
        mutable_run_state = path == OUT / "verification/run_state.json" and path.resolve() in _WRITTEN_THIS_PROCESS
        if not mutable_run_state and os.environ.get("SECONDARY_RESUME") != "1":
            raise FileExistsError(f"Refusing existing artifact: {path.as_posix()}")
    with path.open("wb" if path.exists() else "xb") as handle:
        handle.write(content)
    _WRITTEN_THIS_PROCESS.add(path.resolve())


def write_json(path, value):
    write_bytes(path, (json.dumps(safe(value), allow_nan=False, indent=2) + "\n").encode("utf-8"))


def csv_rows(path, rows):
    rows = [safe(r) for r in rows]
    fields = list(dict.fromkeys(key for row in rows for key in row))
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v, allow_nan=False) if isinstance(v, (dict, list)) else v for k, v in row.items()})
    write_bytes(path, buf.getvalue().encode("utf-8"))


def export(folder, name, payload, rows=None):
    write_json(OUT / folder / f"{name}.json", {"schema_version": 1, "analysis": name, **payload})
    if rows is not None:
        csv_rows(OUT / folder / f"{name}.csv", rows)


def finite(values):
    return np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)


def describe(values):
    x = finite(values)
    if not len(x):
        return dict(n=0, mean=None, median=None, q25=None, q75=None, min=None, max=None, sd=None)
    return safe(dict(n=len(x), mean=np.mean(x), median=np.median(x), q25=np.percentile(x, 25),
                     q75=np.percentile(x, 75), min=np.min(x), max=np.max(x),
                     sd=np.std(x, ddof=1) if len(x) > 1 else None))


def signed_rank(values):
    """Exact conditional signed-rank test in O(n * sum(ranks)) using integer DP."""
    all_x = finite(values); x = all_x[all_x != 0]
    result = dict(method="exact_signed_rank_DP_average_ties_zero_discard", n_pairs=len(all_x),
                  n_nonzero=len(x), zeros=int(np.sum(all_x == 0)), tied_absolute_ranks=False,
                  statistic=None, p_value=None, reason=None)
    if len(all_x) >= 5 and not len(x):
        return {**result, "statistic": 0., "p_value": 1., "reason": "all paired differences are zero"}
    if len(x) < 5:
        return {**result, "reason": "fewer than five informative pairs"}
    weights = np.rint(2 * rankdata(np.abs(x), method="average")).astype(int)
    result["tied_absolute_ranks"] = len(np.unique(np.abs(x))) < len(x)
    distribution = np.zeros(int(weights.sum()) + 1, dtype=np.int64); distribution[0] = 1
    for weight in weights:
        distribution[weight:] += distribution[:-weight].copy()
    observed = min(int(weights[x > 0].sum()), int(weights[x < 0].sum()))
    result.update(statistic=observed / 2., p_value=min(1., 2 * int(distribution[:observed + 1].sum()) / (2 ** len(x))))
    return safe(result)


def paired(values):
    x = finite(values)
    return {**describe(x), "n_total": len(x), "n_increased": int(np.sum(x > 0)),
            "n_decreased": int(np.sum(x < 0)), "n_tied": int(np.sum(x == 0)), "test": signed_rank(x)}


def holm(records, fields):
    groups = {}
    for record in records:
        if record.get("test", {}).get("p_value") is not None:
            groups.setdefault(tuple(record[k] for k in fields), []).append(record)
    for group in groups.values():
        ordered = sorted(group, key=lambda r: r["test"]["p_value"]); previous = 0.
        for index, record in enumerate(ordered):
            previous = max(previous, min(1., (len(ordered) - index) * record["test"]["p_value"]))
            record["test"].update(p_holm=previous, family_size=len(ordered), family_fields=fields)


def pooled_sw(groups):
    groups = [finite(g) for g in groups]; groups = [g for g in groups if len(g) >= 2]
    df = sum(len(g) - 1 for g in groups)
    return float(np.sqrt(sum(np.sum((g - g.mean()) ** 2) for g in groups) / df)) if df else None


def loo(ids, estimator):
    full = estimator(set())
    rows = [{"omitted": name, "estimate": estimator({name})} for name in ids]
    available = [r for r in rows if r["estimate"] is not None and np.isfinite(r["estimate"])]
    influence = max((abs(r["estimate"] - full) for r in available), default=None) if full is not None else None
    most = [r["omitted"] for r in available if influence is not None and abs(r["estimate"] - full) == influence]
    return {"estimate": full, "loo": rows, "loo_distribution": describe([r["estimate"] for r in rows]),
            "max_absolute_shift": influence, "most_influential_participants": most}


def mean(values):
    x = finite(values)
    return float(x.mean()) if len(x) else None


def common_interval(tables):
    if not tables or any(t.empty for t in tables):
        return None
    lo = max(float(t.lab_time.min()) for t in tables); hi = min(float(t.lab_time.max()) for t in tables)
    return (lo, hi) if lo <= hi else None


def linear_runs(x, y, target, frames=None, detected=None):
    x, y, target = np.asarray(x, float), np.asarray(y, float), np.asarray(target, float)
    valid = np.isfinite(x) & np.isfinite(y)
    if detected is not None:
        valid &= np.asarray(detected, bool)
    positions = np.flatnonzero(valid); result = np.full(target.shape, np.nan)
    if not len(positions):
        return result
    breaks = np.flatnonzero(np.diff(positions) != 1)
    if frames is not None:
        breaks = np.union1d(breaks, np.flatnonzero(np.diff(np.asarray(frames)[positions]) != 1))
    for run in np.split(positions, breaks + 1):
        if len(run) == 1:
            result[np.isclose(target, x[run[0]], atol=1e-12, rtol=0)] = y[run[0]]
        else:
            if np.any(np.diff(x[run]) <= 0):
                raise ValueError("Interpolation times must increase")
            mask = (target >= x[run[0]]) & (target <= x[run[-1]])
            result[mask] = np.interp(target[mask], x[run], y[run])
    return result


def numeric_compare(saved, replayed, prefix=""):
    deltas = []
    if isinstance(saved, dict):
        if saved.keys() != replayed.keys():
            raise AssertionError(f"Replay keys differ at {prefix}")
        for key in saved:
            deltas.extend(numeric_compare(saved[key], replayed[key], f"{prefix}.{key}"))
    elif isinstance(saved, list):
        if len(saved) != len(replayed):
            raise AssertionError(f"Replay lengths differ at {prefix}")
        for i, (left, right) in enumerate(zip(saved, replayed)):
            deltas.extend(numeric_compare(left, right, f"{prefix}[{i}]"))
    elif isinstance(saved, (int, float)) and not isinstance(saved, bool):
        if replayed is None:
            raise AssertionError(f"Replay null differs at {prefix}")
        deltas.append((abs(float(saved) - float(replayed)), prefix))
    elif saved != replayed:
        raise AssertionError(f"Replay value differs at {prefix}")
    return deltas


def trial_metrics(table, events, rejected):
    result = {}
    for name, (pred, ref, _) in TIME_SERIES_MEASUREMENTS.items():
        result[name] = _metrics(table[pred], table[ref])
        if name in PEAK_FLEXION_MEASUREMENTS:
            result[name]["peak_flexion_error"] = calculate_peak_flexion_metrics(table, name, events)
    result["squat_depth"] = calculate_squat_depth_metrics(table, events, rejected)
    return result


def student_inputs():
    reports = {}; trials = {}
    for participant in PARTICIPANTS:
        reports[participant] = {kind: read_json(REPORTS / participant / f"{kind}.json") for kind in ("repeatability", "robustness")}
        for kind, doc in reports[participant].items():
            if doc["schema_version"] != 1 or doc["participant"] != participant:
                raise ValueError(f"Invalid saved report: {participant}/{kind}")
        trials[participant] = load_participant(STUDENT, participant)
        for condition, trial in trials[participant].items():
            if trial["status"] not in {"available", "missing"}:
                raise ValueError(f"Invalid trial: {participant}/{condition}: {trial['status']}")
    return reports, trials


def lab_inputs():
    trials = []
    for path in sorted(LAB.glob("subject*/Cam*/metrics.json"), key=lambda p: (int(p.parent.parent.name[7:]), p.parent.name)):
        saved = read_json(path); folder = path.parent
        if saved["schema_version"] != 4 or saved["movement"] != "squats1":
            raise ValueError("Unexpected laboratory schema or movement")
        table = pd.read_csv(folder / "synchronized_biomechanical_scoring.csv")
        if table.frame.duplicated().any() or not table.time.is_monotonic_increasing:
            raise ValueError("Invalid laboratory scoring timeline")
        events, rejected = detect_depth_repetitions(table)
        deltas = numeric_compare(saved["primary_raw_mediapipe_vs_lab"], trial_metrics(table, events, rejected))
        maximum = max((x[0] for x in deltas), default=0.)
        if maximum > 1e-10:
            raise AssertionError(f"Saved laboratory scoring reconstruction mismatch: {folder.as_posix()}")
        trials.append(dict(subject=saved["subject"], camera=saved["camera"], folder=folder, saved=saved,
                           table=table, events=events, rejected=rejected, reconstruction_max_delta=maximum,
                           synchronization=read_json(folder / "synchronization.json")))
    if len(trials) != 45 or len({t["subject"] for t in trials}) != 9:
        raise ValueError("Expected exactly 45 laboratory trials from nine subjects")
    return trials


SECONDARY_FIGURE_NAMES = frozenset({
    "lab_paired_camera_errors.png", "lab_paired_camera_errors_companion.png",
    "lab_straight_on_vs_oblique_curves.png", "lab_depth_bias_and_range.png",
    "student_signed_phase_deviations.png", "student_signed_phase_deviations_overview.png",
    "smoothing_sensitivity_comparison.png",
})


def camera_view_label(angle):
    """Format camera legends consistently, including unsigned zero."""
    return (f"{angle:+d}°" if angle else "0°").replace("-", "−")


def save_figure(fig, name, *, overwrite=False):
    """Save a canonical figure; replacement requires an explicit opt-in."""
    if fig.get_layout_engine() is None:
        fig.set_layout_engine("constrained")
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=300, facecolor="white")
    path = OUT / "figures" / name
    if overwrite:
        if name not in SECONDARY_FIGURE_NAMES:
            raise ValueError("Figure overwrite is restricted to the seven canonical PNGs")
        permitted(path); path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            handle.write(buf.getvalue())
    else:
        write_bytes(path, buf.getvalue())
    plt.close(fig)


def correlation(x, y, method="pearson"):
    from scipy.stats import spearmanr
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None and np.isfinite(a) and np.isfinite(b)]
    if len(pairs) < 3:
        return None
    a, b = np.asarray(pairs).T
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1]) if method == "pearson" else float(spearmanr(a, b).statistic)
