"""Isolated synchronization-QC summaries of frozen laboratory artifacts.

Run from the repository root with Python -B. No extraction, synchronization fit,
laboratory processing, or primary-output writer is called. Public commands verify bundled values or reproduce into a fresh external output directory.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import types
import uuid
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
sys.path.insert(0, ".")
ROOT = Path("outputs/secondary_analyses/lab_validation_sync_qc")
RUNTIME = ROOT / "_runtime"
LAB = Path("outputs/lab_validation/v4/squats1")
SECONDARY = Path("outputs/secondary_analyses")
CODE = (Path("tools/secondary_analysis/analyze_lab_sync_qc.py"),
        Path("tools/secondary_analysis/test_lab_sync_qc.py"))
EXCLUDED = frozenset(("subject2", c) for c in ("Cam1", "Cam3", "Cam4"))
CAMERAS = {"Cam0": -70, "Cam1": -45, "Cam2": 0, "Cam3": 45, "Cam4": 70}
MEASURES = ("right_knee", "left_knee", "right_hip", "left_hip", "trunk_inclination", "squat_depth")
JOINTS = MEASURES[:4]
FIELDS = ("MAE", "RMSE", "nRMSE_percent", "correlation", "ICC", "mean_bias", "lower_loa_95", "upper_loa_95")
CAMERA_FIELDS = FIELDS[:6]
FILTERS = ("unsmoothed", "savgol_w7_p2", "savgol_w11_p2_locked", "savgol_w15_p2")
LOCKED = FILTERS[2]
SCHEMES = ("complete_5view_n8", "camera_balanced_42")
OMIT_DIRS = {".git", ".venv", "venv", "env", ".idea", ".vscode", ".vs", "node_modules"}
FIGURES = ("lab_paired_camera_errors_qc.png", "lab_paired_camera_errors_companion_qc.png",
           "lab_depth_bias_and_range_qc.png", "smoothing_sensitivity_comparison_qc.png")
ARTIFACTS = frozenset([
    "qc_exclusion_manifest.json", "lab_agreement_pooled_qc.json", "lab_agreement_pooled_qc.csv",
    "lab_camera_summary_qc.json", "lab_camera_summary_qc.csv", "paired_camera_errors_qc.json",
    "paired_camera_errors_qc.csv", "phase_and_common_time_qc.json", "depth_bias_and_ranges_qc.json",
    "depth_bias_and_ranges_qc.csv", "lab_loo_influence_qc.json", "lab_smoothing_sensitivity_qc.json",
    "lab_smoothing_sensitivity_qc.csv", "reproduction_report.json", "LAB_SYNC_QC_SUMMARY.md",
] + ["figures/" + name for name in FIGURES])
C = None
np = None
_GUARD = False


def read_json(path):
    def invalid(value):
        raise ValueError("Nonstandard JSON numeric token: " + value)
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=invalid)


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [safe(v) for v in value]
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        if value.is_absolute() or ".." in value.parts:
            raise ValueError("Exported paths must be repository relative")
        return value.as_posix()
    if isinstance(value, str):
        if re.search(r"\b[A-Za-z]:[\\/]", value) or value.startswith(("/", "\\\\")):
            raise ValueError("Absolute path in export")
        return value
    if hasattr(value, "tolist"):
        return safe(value.tolist())
    raise TypeError("Unsupported export value: " + type(value).__name__)


def encoded(value):
    return (json.dumps(safe(value), allow_nan=False, indent=2) + "\n").encode("utf-8")





def write_new(path, content):
    path = require_owned(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(content)


def write_json(path, value):
    write_new(path, encoded(value))


def csv_bytes(rows):
    rows = [safe(r) for r in rows]
    fields = list(dict.fromkeys(k for r in rows for k in r))
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v, allow_nan=False) if isinstance(v, (dict, list)) else v for k, v in row.items()})
    return buf.getvalue().encode("utf-8")


def export(name, payload, rows=None):
    write_json(ROOT / (name + ".json"), dict(schema_version=1, analysis=name, **payload))
    if rows is not None:
        write_new(ROOT / (name + ".csv"), csv_bytes(rows))








def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()





def compare_inventory(before, after):
    return dict(added=sorted(after.keys() - before.keys()), removed=sorted(before.keys() - after.keys()),
                changed=sorted(p for p in before.keys() & after.keys() if before[p] != after[p]))


def subjects(trials):
    return sorted({t["subject"] for t in trials}, key=lambda s: int(s[7:]))


def retained(trials):
    return [t for t in trials if (t["subject"], t["camera"]) not in EXCLUDED]


def complete(trials):
    ids = {s for s in subjects(trials) if {t["camera"] for t in trials if t["subject"] == s} == set(CAMERAS)}
    return [t for t in trials if t["subject"] in ids]


def source_key(measurement, field):
    if field in {"MAE", "RMSE", "mean_bias", "lower_loa_95", "upper_loa_95"} and measurement != "squat_depth":
        return field + "_degrees"
    return field


def values(trial):
    if "_qc_values" in trial:
        return trial["_qc_values"]
    result = {}
    for m in MEASURES:
        block = trial["saved"]["primary_raw_mediapipe_vs_lab"][m]
        result[m] = {k: block[source_key(m, k)] for k in FIELDS}
        if m in JOINTS:
            result[m + "_peak_flexion"] = {k: block["peak_flexion_error"][k + "_degrees"] for k in ("MAE", "RMSE")}
    block = trial["saved"]["supplementary_mediapipe_vs_lab"]["lumbar_flexion_proxy"]["metrics"]
    result["lumbar_flexion_proxy"] = {k: block[source_key("lumbar", k)] for k in ("MAE", "RMSE", "correlation")}
    trial["_qc_values"] = result
    return result


def average(items):
    finite = [float(v) for v in items if v is not None and math.isfinite(v)]
    return statistics.fmean(finite) if finite else None


def describe(items, *, canonical_mean=False):
    d = C.describe(items)
    d["iqr"] = d["q75"] - d["q25"] if d["n"] else None
    if canonical_mean:
        d["mean"] = average(items)
    return d


def delta(a, b):
    return a - b if a is not None and b is not None else None


def stat_deltas(a, b):
    return {k: delta(a[k], b[k]) for k in ("n", "mean", "median", "q25", "q75", "min", "max", "sd", "iqr") if k in a and k in b}


def pooled(trials, grouping):
    groups = subjects(trials) if grouping == "subject" else list(CAMERAS)
    field = "subject" if grouping == "subject" else "camera"
    data = [(t, values(t)) for t in trials]
    rows = []
    for m, fields in data[0][1].items():
        components = []
        for group in groups:
            selected = [(t, v) for t, v in data if t[field] == group]
            components.append(dict(group=group, trial_count=len(selected), subjects=subjects([t for t, v in selected]),
                **{k: average([v[m][k] for t, v in selected]) for k in fields}))
        rows.append(dict(measurement=m, unit="normalized_length_ratio" if m == "squat_depth" else "degrees",
            subject_count=len(subjects(trials)), trial_count=len(trials), components=components,
            **{k: average([c[k] for c in components]) for k in fields}))
    return rows


def camera_stats(trials):
    data = [(t, values(t)) for t in trials]
    rows = []
    for camera in CAMERAS:
        selected = [(t, v) for t, v in data if t["camera"] == camera]
        for m, fields in selected[0][1].items():
            for k in fields:
                if m in MEASURES and k not in CAMERA_FIELDS:
                    continue
                rows.append(dict(camera=camera, angle_degrees=CAMERAS[camera], measurement=m, metric=k,
                    subjects=subjects([t for t, v in selected]), **describe([v[m][k] for t, v in selected], canonical_mean=True)))
    return rows


def counts(trials):
    continuous = {}
    peaks = {}
    for m in MEASURES[:-1]:
        n = [t["saved"]["primary_raw_mediapipe_vs_lab"][m]["frame_count"] for t in trials]
        continuous[m] = dict(total_paired_frames=sum(n), min_frames_per_trial=min(n), max_frames_per_trial=max(n))
        if m in JOINTS:
            peaks[m] = sum(t["saved"]["primary_raw_mediapipe_vs_lab"][m]["peak_flexion_error"]["repetition_count"] for t in trials)
    rejected = [dict(subject=t["subject"], camera=t["camera"], **r) for t in trials
                for r in t["saved"]["primary_raw_mediapipe_vs_lab"]["squat_depth"]["rejected_repetitions"]]
    return dict(subject_count=len(subjects(trials)), trial_count=len(trials), continuous=continuous,
        matched_repetition_view_pairs=sum(t["saved"]["primary_raw_mediapipe_vs_lab"]["squat_depth"]["repetition_count"] for t in trials),
        joint_peak_repetition_counts=peaks, excluded_lab_bottom_detection_count=len(rejected), excluded_lab_bottom_detections=rejected,
        supplementary_lumbar_paired_frames=sum(t["saved"]["supplementary_mediapipe_vs_lab"]["lumbar_flexion_proxy"]["metrics"]["frame_count"] for t in trials))


def load_trials():
    trials = []
    for p in LAB.glob("subject*/Cam*/metrics.json"):
        saved = read_json(p)
        assert saved["schema_version"] == 4 and saved["movement"] == "squats1"
        sync = read_json(p.parent / "synchronization.json")
        assert sync == saved["synchronization"] and sync["fit_fraction"] == .3 and not sync["lab_extrapolation_used"]
        assert sync["score_time_range_seconds"][0] > sync["fit_time_range_seconds"][1]
        table = C.pd.read_csv(p.parent / "synchronized_biomechanical_scoring.csv")
        assert not table.frame.duplicated().any() and table.time.is_monotonic_increasing
        assert len(table) == sync["score_frame_count"]
        assert table.time.min() > sync["fit_time_range_seconds"][1]
        for measurement, (pred, ref, _) in C.TIME_SERIES_MEASUREMENTS.items():
            paired_count = int((np.isfinite(table[pred]) & np.isfinite(table[ref])).sum())
            assert paired_count == saved["primary_raw_mediapipe_vs_lab"][measurement]["frame_count"]
        trials.append(dict(subject=saved["subject"], camera=saved["camera"], folder=p.parent, saved=saved, synchronization=sync))
    trials.sort(key=lambda t: (int(t["subject"][7:]), t["camera"]))
    assert len(trials) == 45 and len(subjects(trials)) == 9
    assert len({(t["subject"], t["camera"]) for t in trials}) == 45
    return trials


def make_manifest(all_trials, kept, full):
    sync_rows = []
    for t in all_trials:
        sync = t["synchronization"]
        row = dict(subject=t["subject"], camera=t["camera"], angle_degrees=CAMERAS[t["camera"]],
            saved_offset_seconds=sync["best_offset_seconds"], candidate_fit_frame_count=sync["fit_frame_count"], excluded=(t["subject"], t["camera"]) in EXCLUDED)
        if t["subject"] == "subject2":
            mp = C.pd.read_csv(t["folder"] / "mediapipe_knee_angles.csv").dropna(subset=["time", "right_knee_angle"]).sort_values("time")
            lab = C.pd.read_csv(t["folder"] / "lab_knee_angles.csv").dropna(subset=["time", "right_knee_angle"]).sort_values("time")
            fit = mp.iloc[:math.ceil(.3 * len(mp))]
            target = fit.time.to_numpy() + sync["best_offset_seconds"]
            row["finite_overlapping_fit_pairs"] = int(((target >= lab.time.iloc[0]) & (target <= lab.time.iloc[-1])).sum())
            assert row["candidate_fit_frame_count"] == len(fit) == 142
        sync_rows.append(row)
    spans = [dict(subject=s, offset_span_seconds=max(t["synchronization"]["best_offset_seconds"] for t in all_trials if t["subject"] == s)
                   - min(t["synchronization"]["best_offset_seconds"] for t in all_trials if t["subject"] == s)) for s in subjects(all_trials)]
    assert abs(spans[0]["offset_span_seconds"] - 1.43) < 1e-12
    assert [r["finite_overlapping_fit_pairs"] for r in sync_rows if r["subject"] == "subject2"] == [142, 61, 142, 59, 64]
    return dict(exclusion_rule="Researcher-specified locked synchronization audit; fixed trial IDs, no outcome-based threshold or refitting",
        excluded_trials=[r for r in sync_rows if r["excluded"]], subject2_fitting_support=[r for r in sync_rows if r["subject"] == "subject2"],
        synchronization_by_trial=sync_rows, inter_camera_offset_spans=spans,
        other_subject_span_range_seconds=[min(r["offset_span_seconds"] for r in spans[1:]), max(r["offset_span_seconds"] for r in spans[1:])],
        retained_trials=[dict(subject=t["subject"], camera=t["camera"]) for t in kept], complete_subjects=subjects(full),
        camera_denominators={c: len([t for t in kept if t["camera"] == c]) for c in CAMERAS},
        denominators={"unfiltered_45": counts(all_trials), SCHEMES[0]: counts(full), SCHEMES[1]: counts(kept)},
        notes=["Candidate fitting frames and finite overlapping fitting pairs are distinct counts.",
               "Signed camera angles are researcher-supplied. No source acquisition-video contents are opened.",
               "The original locked 45-trial analysis and its artifacts remain intact."])


def paired_analysis(kept, legacy):
    index = {(t["subject"], t["camera"]): values(t) for t in kept}
    pairs, summaries = [], []
    for m in MEASURES:
        for camera in (c for c in CAMERAS if c != "Cam2"):
            rows = []
            for s in subjects(kept):
                if (s, camera) not in index:
                    continue
                a, b = index[s, "Cam2"][m]["MAE"], index[s, camera][m]["MAE"]
                rows.append(dict(subject=s, reference_camera="Cam2", comparison_camera=camera, measurement=m, metric="MAE", delta=delta(a, b)))
            pairs.extend(rows)
            old = next(r for r in legacy["paired_summaries"] if r["measurement"] == m and r["comparison_camera"] == camera
                       and r["metric"] == source_key(m, "MAE"))
            stats = C.paired([r["delta"] for r in rows]); stats["iqr"] = stats["q75"] - stats["q25"]
            summaries.append(dict(reference_camera="Cam2", comparison_camera=camera, measurement=m, metric="MAE",
                subjects=[r["subject"] for r in rows], **stats, unfiltered=old, delta_vs_unfiltered=stat_deltas(stats, old)))
    return dict(paired_subjects=pairs, paired_summaries=summaries)


def phase_common_analysis(kept, full, phase, common):
    keys = {(t["subject"], t["camera"]) for t in kept}
    phase_rows = [r for r in phase["subjects"] if (r["subject"], r["camera"]) in keys]
    phase_summaries = []
    for camera in ("Cam0", "Cam2", "Cam4"):
        for m in JOINTS:
            rows = [r for r in phase_rows if (r["camera"], r["measurement"]) == (camera, m)]
            stats = dict(baseline_shift=C.describe([r["baseline_shift_degrees"] for r in rows]),
                bottom_minus_standing=C.describe([r["bottom_minus_standing_error_degrees"] for r in rows]),
                error_flexion_correlation=C.describe([r["error_vs_lab_flexion"]["correlation"] if r["error_vs_lab_flexion"] else None for r in rows]),
                error_flexion_slope=C.describe([r["error_vs_lab_flexion"]["signed_error_per_degree_lab_flexion"] if r["error_vs_lab_flexion"] else None for r in rows]))
            old = next(r for r in phase["summaries"] if (r["camera"], r["measurement"]) == (camera, m))
            phase_summaries.append(dict(camera=camera, measurement=m, subjects=[r["subject"] for r in rows], **stats,
                unfiltered=old, delta_vs_unfiltered={k: stat_deltas(v, old[k]) for k, v in stats.items()}))
    cases = {"all_five_views": (subjects(full), list(CAMERAS)), "zero_vs_minus70": (subjects(kept), ["Cam2", "Cam0"]),
             "zero_vs_plus70": (subjects(full), ["Cam2", "Cam4"])}
    metrics, intervals, rankings, directions = [], [], [], []
    for case, (ids, cameras) in cases.items():
        case_rows = [r for r in common["metrics"] if r["comparison"] == case and r["subject"] in ids]
        metrics.extend(case_rows)
        intervals.extend(r for r in common["intervals"] if r["comparison"] == case and r["subject"] in ids)
        for m in MEASURES:
            selected = [r for r in case_rows if r["measurement"] == m and r["metric"] == source_key(m, "MAE")]
            by_key = {(r["subject"], r["camera"]): r for r in selected}
            full_means = {c: C.mean([by_key[s, c]["full_scored_value"] for s in ids]) for c in cameras}
            overlap_means = {c: C.mean([by_key[s, c]["value"] for s in ids]) for c in cameras}
            rank = lambda v: sorted(v, key=lambda c: (v[c] is None, v[c] if v[c] is not None else 0))
            old = next(r for r in common["rankings"] if (r["comparison"], r["measurement"], r["metric"]) == (case, m, source_key(m, "MAE")))
            rankings.append(dict(comparison=case, measurement=m, metric="MAE", subjects=ids, n=len(ids), full_view_means=full_means,
                overlap_view_means=overlap_means, full_ranking_ascending=rank(full_means), overlap_ranking_ascending=rank(overlap_means),
                identical_ranking=rank(full_means) == rank(overlap_means), unfiltered=old,
                delta_vs_unfiltered=dict(full_view_means={c: delta(full_means[c], old["full_view_means"][c]) for c in cameras},
                    overlap_view_means={c: delta(overlap_means[c], old["overlap_view_means"][c]) for c in cameras})))
            for camera in (c for c in cameras if c != "Cam2"):
                records = []
                for s in ids:
                    a, b = by_key[s, "Cam2"], by_key[s, camera]
                    fd, od = delta(a["full_scored_value"], b["full_scored_value"]), delta(a["value"], b["value"])
                    records.append(dict(subject=s, full_delta=fd, overlap_delta=od,
                        direction_preserved=bool(np.sign(fd) == np.sign(od)) if fd is not None and od is not None else None))
                old_direction = next(r for r in common["paired_directions"] if (r["comparison"], r["comparison_camera"], r["measurement"], r["metric"]) == (case, camera, m, source_key(m, "MAE")))
                a, b = C.paired([r["full_delta"] for r in records]), C.paired([r["overlap_delta"] for r in records])
                directions.append(dict(comparison=case, comparison_camera=camera, measurement=m, n=len(ids), subjects=records,
                    full_paired=a, overlap_paired=b, preserved_count=sum(r["direction_preserved"] is True for r in records),
                    unfiltered=old_direction, delta_vs_unfiltered=dict(full=stat_deltas(a, old_direction["full_paired"]), overlap=stat_deltas(b, old_direction["overlap_paired"]))))
    return dict(phase_subjects=phase_rows, phase_summaries=phase_summaries, common_time_metrics=metrics, common_time_intervals=intervals,
        common_time_rankings=rankings, common_time_paired_directions=directions,
        notes=["Saved phase diagnostics are filtered before cohort summarization.",
            "Common intervals retain each camera's saved timestamp grid; no refitting or new interpolation is performed.",
            "Peak/depth common-time records contain only fully contained original events and original pre-descent anchors."])


def depth_analysis(kept, full, legacy):
    result = dict(trials=[], repetitions=[], summaries=[], subject_averages=[])
    for cohort, trials in zip(SCHEMES, (full, kept)):
        keys = {(t["subject"], t["camera"]) for t in trials}
        ds = [r for r in legacy["trials"] if (r["subject"], r["camera"]) in keys]
        reps = [r for r in legacy["repetitions"] if (r["subject"], r["camera"]) in keys]
        result["trials"].extend(dict(cohort=cohort, **r) for r in ds)
        result["repetitions"].extend(dict(cohort=cohort, **r) for r in reps)
        for s in subjects(trials):
            rows = [r for r in ds if r["subject"] == s]
            result["subject_averages"].append(dict(cohort=cohort, subject=s, trial_count=len(rows),
                mean_signed_bias=average([r["mean_bias"] for r in rows])))
        for camera in ("all_views", *CAMERAS):
            selected = [r for r in ds if camera == "all_views" or r["camera"] == camera]
            selected_reps = [r for r in reps if camera == "all_views" or r["camera"] == camera]
            stats = {k: describe([r[k] for r in selected]) for k in ("mean_bias", "MAE", "RMSE", "nRMSE_percent", "laboratory_range")}
            old_rows = [r for r in legacy["trials"] if camera == "all_views" or r["camera"] == camera]
            old_reps = [r for r in legacy["repetitions"] if camera == "all_views" or r["camera"] == camera]
            old_stats = {k: describe([r[k] for r in old_rows]) for k in stats}
            rho = C.correlation([r["laboratory_range"] for r in selected], [r["nRMSE_percent"] for r in selected], "spearman")
            old_rho = C.correlation([r["laboratory_range"] for r in old_rows], [r["nRMSE_percent"] for r in old_rows], "spearman")
            result["summaries"].append(dict(cohort=cohort, camera=camera, trial_count=len(selected), repetition_count=len(selected_reps),
                subject_count=len({r["subject"] for r in selected}),
                trial_direction_counts={d: sum(r["direction"] == d for r in selected) for d in ("underestimate", "overestimate", "tie")},
                repetition_direction_counts={d: sum(r["direction"] == d for r in selected_reps) for d in ("underestimate", "overestimate", "tie")},
                **stats, range_nRMSE_spearman=rho, unfiltered=old_stats,
                unfiltered_trial_direction_counts={d: sum(r["direction"] == d for r in old_rows) for d in ("underestimate", "overestimate", "tie")},
                unfiltered_repetition_direction_counts={d: sum(r["direction"] == d for r in old_reps) for d in ("underestimate", "overestimate", "tie")},
                delta_vs_unfiltered={**{k: stat_deltas(v, old_stats[k]) for k, v in stats.items()}, "range_nRMSE_spearman": delta(rho, old_rho)}))
    result["overestimated_trials"] = [r for r in result["trials"] if r["direction"] == "overestimate"]
    result["overestimated_repetitions"] = [r for r in result["repetitions"] if r["direction"] == "overestimate"]
    result["notes"] = ["L4 distributions weight retained trial observations equally; Table II separately declares its balanced weighting.",
        "Subject direction counts use the mean of each subject's retained trial mean biases.",
        "Spearman associations are descriptive repeated-subject observations, without independent-observation p-values.",
        "The saved unfiltered lowest-quartile range flag is retained as historical metadata, not used for exclusion."]
    return result


def loo_analysis(kept, full, paired, legacy):
    records = []
    for camera in ("Cam0", "Cam4"):
        for m in MEASURES:
            rows = [r for r in paired["paired_subjects"] if r["comparison_camera"] == camera and r["measurement"] == m]
            ids = sorted({r["subject"] for r in rows}, key=lambda s: int(s[7:]))
            for statistic in ("mean", "median"):
                record = dict(analysis="Cam2_minus_" + camera, measurement=m, metric="MAE", statistic=statistic, subjects=ids,
                    **C.loo(ids, lambda omitted: C.describe([r["delta"] for r in rows if r["subject"] not in omitted])[statistic]))
                if camera == "Cam0":
                    old = next(r for r in legacy["records"] if r["analysis"] == "Cam2_minus_Cam0" and r["measurement"] == m
                               and r["metric"] == source_key(m, "MAE") and r["statistic"] == statistic)
                    record["unfiltered"] = old
                else:
                    all_pairs = read_json(SECONDARY / "lab_validation/paired_camera_errors.json")["paired_subjects"]
                    old_rows = [r for r in all_pairs if r["comparison_camera"] == camera and r["measurement"] == m and r["metric"] == source_key(m, "MAE")]
                    record["unfiltered"] = C.loo(sorted({r["subject"] for r in old_rows}, key=lambda s: int(s[7:])),
                        lambda omitted: C.describe([r["delta"] for r in old_rows if r["subject"] not in omitted])[statistic])
                record["delta_vs_unfiltered"] = {k: delta(record[k], record["unfiltered"][k]) for k in ("estimate", "max_absolute_shift")}
                record["delta_vs_unfiltered"].update({"loo_" + k: delta(record["loo_distribution"][k], record["unfiltered"]["loo_distribution"][k]) for k in ("min", "max")})
                records.append(record)
    ids = subjects(full)
    all_trials = load_trials()
    old_pool = {r["measurement"]: r for r in pooled(all_trials, "subject")}
    for row in pooled(full, "subject"):
        m = row["measurement"]
        for metric in (k for k in FIELDS if k in row):
            def estimate(omitted, m=m, metric=metric):
                subset = [t for t in full if t["subject"] not in omitted]
                return next(r[metric] for r in pooled(subset, "subject") if r["measurement"] == m)
            rec = dict(analysis="pooled_complete_5view_n8", measurement=m, metric=metric, statistic="mean", subjects=ids, **C.loo(ids, estimate))
            old = C.loo(subjects(all_trials), lambda omitted, m=m, metric=metric: next(r[metric] for r in pooled(
                [t for t in all_trials if t["subject"] not in omitted], "subject") if r["measurement"] == m))
            rec.update(unfiltered=old, delta_vs_unfiltered={k: delta(rec[k], old[k]) for k in ("estimate", "max_absolute_shift")})
            rec["delta_vs_unfiltered"].update({"loo_" + k: delta(rec["loo_distribution"][k], old["loo_distribution"][k]) for k in ("min", "max")})
            records.append(rec)
    return dict(records=records, unit_of_omission="One subject and all of that subject's eligible views; balance recomputed after omission")


def smoothing_analysis(kept, full, document):
    from tools.secondary_analysis.analyze_lab_extensions import scalar_values
    source = document["trials"]
    scalars = {(r["subject"], r["camera"], r["filter"], r["measurement"], r["metric"]): r for r in document["trial_scalars"]}
    replayed = []
    # The current frozen document has all fields. This path only replays missing
    # trial/filter metrics and never changes locked event indices or lab rows.
    detail_index = {(r["subject"], r["camera"], r["filter"]): r for r in source}
    phase = read_json(SECONDARY / "lab_validation/straight_on_phase_diagnostics.json")
    for t in kept:
        for f in FILTERS:
            needed = [(m, source_key(m, "MAE")) for m in MEASURES] + [(m, "peak_MAE_degrees") for m in JOINTS]
            if all((t["subject"], t["camera"], f, m, k) in scalars and scalars[t["subject"], t["camera"], f, m, k]["value"] is not None for m, k in needed):
                continue
            from tools.secondary_analysis.analyze_smoothing_sensitivity import geometry, lab_replay
            event = next(r for r in phase["events"] if (r["subject"], r["camera"]) == (t["subject"], t["camera"]))
            trial = dict(t, table=C.pd.read_csv(t["folder"] / "synchronized_biomechanical_scoring.csv"), events=event["events"], rejected=event["rejected"])
            primary = lab_replay(trial, geometry(t["folder"], C.FILTERS[f]))
            for r in scalar_values(primary):
                scalars[t["subject"], t["camera"], f, r["measurement"], r["metric"]] = dict(subject=t["subject"], camera=t["camera"], filter=f, **r)
            replayed.append(dict(subject=t["subject"], camera=t["camera"], filter=f))
    kept_keys = {(t["subject"], t["camera"]) for t in kept}
    full_keys = {(t["subject"], t["camera"]) for t in full}
    rows = [r for r in scalars.values() if (r["subject"], r["camera"]) in kept_keys and
            (r["metric"] == source_key(r["measurement"], "MAE") or r["metric"] == "peak_MAE_degrees")]
    summaries, camera_rows = [], []
    combinations = [(m, source_key(m, "MAE")) for m in MEASURES] + [(m, "peak_MAE_degrees") for m in JOINTS]
    old_index = {(r["filter"], r["measurement"], r["metric"]): r for r in document["all_view_subject_balanced"]}
    for f in FILTERS:
        for m, metric in combinations:
            selected = [r for r in rows if (r["filter"], r["measurement"], r["metric"]) == (f, m, metric)]
            for c in CAMERAS:
                rs = [r for r in selected if r["camera"] == c]
                stats = describe([r["value"] for r in rs])
                old = next(r for r in document["camera_summaries"] if (r["filter"], r["measurement"], r["metric"], r["camera"]) == (f, m, metric, c))
                camera_rows.append(dict(camera=c, angle_degrees=CAMERAS[c], filter=f, measurement=m, metric=metric,
                    subjects=[r["subject"] for r in rs], **stats, unfiltered_mean=old["mean"], delta_vs_unfiltered=delta(stats["mean"], old["mean"])))
            old_mean = old_index[f, m, metric]["mean"]
            for cohort in SCHEMES:
                use = [r for r in selected if cohort == SCHEMES[1] or (r["subject"], r["camera"]) in full_keys]
                grouping, groups = ("subject", subjects(full)) if cohort == SCHEMES[0] else ("camera", list(CAMERAS))
                components = [dict(group=g, n=len([r for r in use if r[grouping] == g]),
                    mean=C.mean([r["value"] for r in use if r[grouping] == g])) for g in groups]
                estimate = C.mean([r["mean"] for r in components])
                summaries.append(dict(cohort=cohort, filter=f, measurement=m, metric=metric, subject_count=len(subjects(full if cohort == SCHEMES[0] else kept)),
                    trial_count=len(use), mean=estimate, components=components, unfiltered_mean=old_mean, delta_vs_unfiltered=delta(estimate, old_mean)))
    shifts = []
    for camera in CAMERAS:
        for m, metric in combinations:
            rs = [r for r in camera_rows if (r["camera"], r["measurement"], r["metric"]) == (camera, m, metric)]
            lo, hi = min(rs, key=lambda r: r["mean"]), max(rs, key=lambda r: r["mean"])
            locked = next(r["mean"] for r in rs if r["filter"] == LOCKED)
            far = max(rs, key=lambda r: abs(r["mean"] - locked))
            shifts.append(dict(camera=camera, measurement=m, metric=metric, n=lo["n"], lower_filter=lo["filter"], upper_filter=hi["filter"],
                lower_value=lo["mean"], upper_value=hi["mean"], full_grid_span=hi["mean"] - lo["mean"], locked_value=locked,
                max_absolute_delta_from_locked=abs(far["mean"] - locked), furthest_filter=far["filter"],
                unfiltered_full_grid_span=max(r["unfiltered_mean"] for r in rs) - min(r["unfiltered_mean"] for r in rs),
                unfiltered_max_absolute_delta_from_locked=max(abs(r["unfiltered_mean"] - next(x["unfiltered_mean"] for x in rs if x["filter"] == LOCKED)) for r in rs)))
    angular = [r for r in shifts if r["metric"] == "MAE_degrees"]
    peak = [r for r in shifts if r["metric"] == "peak_MAE_degrees"]
    maxima = {label: {definition: max(group, key=lambda r: r[definition]) for definition in ("full_grid_span", "max_absolute_delta_from_locked")}
              for label, group in (("waveform_angular_MAE", angular), ("repetition_peak_MAE", peak))}
    return dict(filters=document["filters"], trial_scalars=rows, pooled_summaries=summaries, camera_summaries=camera_rows,
        camera_filter_shifts=shifts, maxima=maxima, memory_only_replayed=replayed,
        notes=["Continuous angular waveform MAE and repetition-level peak MAE are distinct outcomes.",
            "Squat depth is matched-repetition peak-depth MAE, never a continuous waveform MAE.",
            "Full-grid span is max minus min; delta from locked is the largest absolute difference from window 11.",
            "Saved locked-filter replay values are retained at their original precision."])


def build():
    bootstrap()
    from tools.secondary_analysis.analyze_lab_extensions import scalar_values
    all_trials = load_trials(); kept = retained(all_trials); full = complete(kept)
    assert len(kept) == 42 and len(full) == 40 and subjects(full) == ["subject3", "subject4", "subject5", "subject7", "subject8", "subject9", "subject10", "subject11"]
    docs = {name: read_json(SECONDARY / "lab_validation" / (name + ".json")) for name in
            ("paired_camera_errors", "straight_on_phase_diagnostics", "common_scored_time_check", "depth_bias_and_ranges", "participant_spread_and_loo")}
    saved_index = {(r["subject"], r["camera"], r["measurement"], r["metric"]): r for r in docs["paired_camera_errors"]["trials"]}
    for t in all_trials:
        for r in scalar_values(t["saved"]["primary_raw_mediapipe_vs_lab"]):
            assert r["value"] == saved_index[t["subject"], t["camera"], r["measurement"], r["metric"]]["value"]
    print("Validated 45 saved laboratory trials and secondary scalar records", flush=True)
    old_pool = {r["measurement"]: r for r in pooled(all_trials, "subject")}
    pool_rows = []
    for cohort, ts, group in ((SCHEMES[0], full, "subject"), (SCHEMES[1], kept, "camera")):
        for r in pooled(ts, group):
            fields = [k for k in FIELDS if k in r]
            old = {k: old_pool[r["measurement"]][k] for k in fields}
            pool_rows.append(dict(cohort=cohort, **r, unfiltered_values=old, delta_vs_unfiltered={k: delta(r[k], old[k]) for k in fields}))
    unfiltered_cameras = camera_stats(all_trials)
    camera_rows = []
    for cohort, ts in ((SCHEMES[0], full), (SCHEMES[1], kept)):
        for r in camera_stats(ts):
            old = next(x for x in unfiltered_cameras if (x["camera"], x["measurement"], x["metric"]) == (r["camera"], r["measurement"], r["metric"]))
            camera_rows.append(dict(cohort=cohort, **r, unfiltered=old, delta_vs_unfiltered=stat_deltas(r, old)))
    paired = paired_analysis(kept, docs["paired_camera_errors"])
    bundle = dict(manifest=make_manifest(all_trials, kept, full),
        pooled=dict(rows=pool_rows, weighting={SCHEMES[0]: "mean of eight subject means, each containing exactly five views", SCHEMES[1]: "mean of five camera means, each containing eight or nine subjects"},
            notes=["Trial statistics are averaged; correlations, ICC(A,1), RMSE, nRMSE and LoA are not recomputed by concatenating frames.",
                "Lumbar flexion proxy is supplementary and is excluded from the six primary measurement rows."]),
        cameras=dict(rows=camera_rows), paired=paired,
        phase_common=phase_common_analysis(kept, full, docs["straight_on_phase_diagnostics"], docs["common_scored_time_check"]),
        depth=depth_analysis(kept, full, docs["depth_bias_and_ranges"]),
        loo=loo_analysis(kept, full, paired, docs["participant_spread_and_loo"]),
        smoothing=smoothing_analysis(kept, full, read_json(SECONDARY / "smoothing_sensitivity/lab_smoothing_sensitivity.json")))
    return bundle


def numerical_checks(bundle):
    checks = {}
    manifest = bundle["manifest"]
    for scheme, frames, reps, trials in ((SCHEMES[0], 22202, 125, 40), (SCHEMES[1], 22860, 131, 42)):
        d = manifest["denominators"][scheme]
        assert d["trial_count"] == trials and d["matched_repetition_view_pairs"] == reps
        assert all(r["total_paired_frames"] == frames for r in d["continuous"].values())
        assert d["excluded_lab_bottom_detection_count"] == 2
    canonical = read_json(Path("outputs/lab_validation/v4/batches/squats1_camera_grouped_summary.json"))
    deltas = []
    for r in bundle["cameras"]["rows"]:
        if r["cohort"] == SCHEMES[1] and r["camera"] in ("Cam0", "Cam2"):
            old = next(x for x in canonical["by_camera"][r["camera"]]["measurements"] if x["measurement"] == r["measurement"])
            deltas.append(abs(r["mean"] - old["mean_subject_" + r["metric"]]))
            assert all(v == 0 for v in r["delta_vs_unfiltered"].values() if v is not None)
    checks["unchanged_camera_canonical_max_absolute_delta"] = max(deltas)
    assert max(deltas) <= 1e-12
    phase_deltas = []
    for r in bundle["phase_common"]["phase_summaries"]:
        if r["camera"] in ("Cam0", "Cam2"):
            phase_deltas.extend(abs(v) for stats in r["delta_vs_unfiltered"].values() for v in stats.values() if v is not None)
    checks["unchanged_phase_max_absolute_delta"] = max(phase_deltas)
    assert max(phase_deltas) == 0
    for r in bundle["paired"]["paired_summaries"]:
        if r["comparison_camera"] == "Cam0":
            assert all(abs(v) <= 1e-12 for v in r["delta_vs_unfiltered"].values() if v is not None)
    for m, expected in (("right_knee", 47.89399942747798), ("left_knee", 45.76826911125479)):
        r = next(r for r in bundle["paired"]["paired_summaries"] if (r["measurement"], r["comparison_camera"]) == (m, "Cam0"))
        assert r["median"] == expected and r["n_increased"] == r["n_total"] == 9
    for cohort, under_trials, under_reps, nsub in ((SCHEMES[0], 39, 122, 8), (SCHEMES[1], 41, 128, 9)):
        d = next(r for r in bundle["depth"]["summaries"] if (r["cohort"], r["camera"]) == (cohort, "all_views"))
        assert d["trial_direction_counts"]["underestimate"] == under_trials
        assert d["repetition_direction_counts"]["underestimate"] == under_reps
        assert sum(r["mean_signed_bias"] < 0 for r in bundle["depth"]["subject_averages"] if r["cohort"] == cohort) == nsub
    for r in bundle["loo"]["records"]:
        if r["analysis"] == "Cam2_minus_Cam0":
            for key in ("estimate", "loo", "loo_distribution", "max_absolute_shift", "most_influential_participants"):
                assert r[key] == r["unfiltered"][key]
    common_deltas = [abs(v) for r in bundle["phase_common"]["common_time_rankings"] if r["comparison"] == "zero_vs_minus70"
                     for stats in r["delta_vs_unfiltered"].values() for v in stats.values() if v is not None]
    assert max(common_deltas) == 0
    checks["unchanged_common_time_max_absolute_delta"] = max(common_deltas)
    smooth_deltas = [abs(r["delta_vs_unfiltered"]) for r in bundle["smoothing"]["camera_summaries"] if r["camera"] in ("Cam0", "Cam2")]
    assert max(smooth_deltas) <= 1e-12
    checks["unchanged_smoothing_camera_max_absolute_delta"] = max(smooth_deltas)
    checks.update(denominators_passed=True, exact_exclusions_passed=True, no_subject2_overweighting=True,
        unchanged_paired_and_loo=True, all_output_values_strict_json=True)
    encoded(bundle)
    return checks


def view_label(camera):
    angle = CAMERAS[camera]
    return (f"{angle:+d}°" if angle else "0°").replace("-", "−")


def subject_label(subject):
    return "subject2 (−70°, 0° only)" if subject == "subject2" else subject


def masked_profile(rows, subject, field, *, measurement=None):
    lookup = {r["camera"]: r for r in rows if r["subject"] == subject and (measurement is None or r.get("measurement") == measurement)}
    return [float("nan") if (subject, c) in EXCLUDED or c not in lookup else lookup[c][field] for c in CAMERAS]


def save_plot(fig, filename):
    fig.canvas.draw()
    bounds = fig.bbox
    outside = []
    undrawn_ticks = set()
    for ax in fig.axes:
        for axis, limits in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = sorted(limits)
            for tick in [*axis.get_major_ticks(), *axis.get_minor_ticks()]:
                if not ax.axison or not axis.get_visible() or not lo - 1e-10 <= tick.get_loc() <= hi + 1e-10:
                    undrawn_ticks.update((id(tick.label1), id(tick.label2)))
    for text in fig.findobj(C.matplotlib.text.Text):
        if id(text) not in undrawn_ticks and text.get_visible() and text.get_text():
            b = text.get_window_extent(fig.canvas.get_renderer())
            if b.width and b.height and (b.x0 < bounds.x0 - 1 or b.y0 < bounds.y0 - 1 or b.x1 > bounds.x1 + 1 or b.y1 > bounds.y1 + 1):
                outside.append(text.get_text())
    assert not outside, "Text outside figure: " + repr(outside)
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=300, facecolor="white")
    write_new(ROOT / "figures" / filename, buf.getvalue())
    C.plt.close(fig)
    return dict(filename=filename, dpi=300, text_outside_canvas=outside)


def render(bundle):
    plots = []; ids = ["subject2", *bundle["manifest"]["complete_subjects"]]
    kept = retained(load_trials())
    trial_rows = [dict(subject=t["subject"], camera=t["camera"], measurement=m, value=values(t)[m]["MAE"]) for t in kept for m in MEASURES]
    for companion in (False, True):
        names = MEASURES[2:] if companion else ("left_knee", "right_knee")
        fig = C.plt.figure(figsize=(15.5, 8.6) if companion else (15.5, 4.8), layout="constrained")
        grid = fig.add_gridspec(2 if companion else 1, 3, width_ratios=(1, 1, .57))
        axes = [fig.add_subplot(grid[i // 2, i % 2]) for i in range(len(names))]
        legend_ax = fig.add_subplot(grid[:, 2]); legend_ax.axis("off")
        for ax, m in zip(axes, names):
            for i, s in enumerate(ids):
                ax.plot(list(CAMERAS.values()), masked_profile(trial_rows, s, "value", measurement=m), marker="o", lw=1.1, ms=3.5,
                    color=C.plt.get_cmap("tab10")(i), label=subject_label(s))
            ax.set(title=m.replace("_", " ").title(), xlabel="Camera view (degrees)",
                ylabel="Peak-depth MAE (ratio)" if m == "squat_depth" else "Frame MAE (degrees)", xticks=list(CAMERAS.values()))
            if "knee" in m: ax.set_ylim(5, 70)
            if "hip" in m: ax.set_ylim(5, 44)
            ax.grid(alpha=.15)
        legend_ax.legend(*axes[0].get_legend_handles_labels(), loc="center", fontsize=9, title="Subject")
        plots.append(save_plot(fig, FIGURES[1 if companion else 0]))
    depths = [r for r in bundle["depth"]["trials"] if r["cohort"] == SCHEMES[1]]
    fig = C.plt.figure(figsize=(18, 5.2), layout="constrained")
    grid = fig.add_gridspec(1, 4, width_ratios=(1, 1, .67, 1.05))
    axes = [fig.add_subplot(grid[0, i]) for i in (0, 1, 3)]
    legend_ax = fig.add_subplot(grid[0, 2]); legend_ax.axis("off")
    for i, s in enumerate(ids):
        for ax, key in zip(axes[:2], ("mean_bias", "laboratory_range")):
            ax.plot(list(CAMERAS.values()), masked_profile(depths, s, key), marker="o", lw=1, ms=3.5,
                    color=C.plt.get_cmap("tab10")(i), label=subject_label(s))
    for camera in CAMERAS:
        selected = [r for r in depths if r["camera"] == camera]
        axes[2].scatter([r["laboratory_range"] for r in selected], [r["nRMSE_percent"] for r in selected], s=28, label=view_label(camera))
    axes[0].axhline(0, color="black", lw=.6)
    axes[0].set(title="Signed peak-depth bias", ylabel="MediaPipe − lab (ratio)")
    axes[1].set(title="Laboratory peak-depth range", ylabel="Reference range (ratio)")
    for ax in axes[:2]: ax.set(xlabel="Camera view (degrees)", xticks=list(CAMERAS.values())); ax.grid(alpha=.15)
    axes[2].set(title="Range and normalized error", xlabel="Laboratory peak-depth range (ratio)", ylabel="nRMSE (%)")
    axes[2].legend(fontsize=9, title="View")
    legend_ax.legend(*axes[0].get_legend_handles_labels(), loc="center", fontsize=9, title="Subject")
    result = save_plot(fig, FIGURES[2]); result["scatter_observations"] = len(depths); plots.append(result)
    student = read_json(SECONDARY / "smoothing_sensitivity/student_smoothing_sensitivity.json")
    fig = C.plt.figure(figsize=(15, 10.5), layout="constrained")
    grid = fig.add_gridspec(4, 3, height_ratios=(.13, 1, .19, 1))
    axes = np.asarray([[fig.add_subplot(grid[row, col]) for col in range(3)] for row in (1, 3)])
    for ax, m in zip(axes[0], ("right_knee", "right_hip", "squat_depth")):
        for camera in CAMERAS:
            ys = [next(r["mean"] for r in bundle["smoothing"]["camera_summaries"] if
                (r["camera"], r["filter"], r["measurement"], r["metric"]) == (camera, f, m, source_key(m, "MAE"))) for f in FILTERS]
            ax.plot(range(4), ys, marker="o", label=f"{view_label(camera)} (n={bundle['manifest']['camera_denominators'][camera]})")
        ax.set(title="Lab " + m.replace("_", " ") + " (n=8–9 per view)",
            ylabel="Peak-depth MAE (ratio)" if m == "squat_depth" else "Subject-balanced MAE (degrees)")
    student_coordinates = []
    for ax, group in zip(axes[1, :2], C.BASELINE_GROUPS):
        for m in C.MEASUREMENTS:
            ys = [next(r["ICC_A1"] for r in student["fixed_window_cohort_icc"] if (r["filter"], r["geometry"], r["measurement"]) == (f, group, m)) for f in FILTERS]
            student_coordinates.append(dict(geometry=group, measurement=m, values=ys))
            ax.plot(range(4), ys, marker="o", label=m.replace("_", " ").capitalize())
        n = next(r["n"] for r in student["fixed_window_cohort_icc"] if r["geometry"] == group)
        ax.set(title=f"Student {group.replace('_', ' ')} (n={n})", ylabel="Fixed-window peak ICC(A,1)")
    totals = student["accepted_totals"]
    axes[1, 2].bar(range(4), list(totals.values()), color=["#999999", "#4D9FAD", "#176B87", "#C58E46"])
    for i, v in enumerate(totals.values()): axes[1, 2].text(i, v + 8, str(v), ha="center", va="bottom", fontsize=10)
    axes[1, 2].set(title="Student segmentation replay", ylabel="Accepted repetitions", ylim=(0, 590))
    for ax in axes.flat:
        ax.set_xticks(range(4), ["Raw", "w7", "w11 locked", "w15"]); ax.set_xlabel("Landmark filter"); ax.grid(axis="y", alpha=.15)
    fig.add_subfigure(grid[0, :]).legend(*axes[0, 0].get_legend_handles_labels(), fontsize=10, ncol=5, loc="center")
    fig.add_subfigure(grid[2, :2]).legend(*axes[1, 0].get_legend_handles_labels(), fontsize=10, ncol=3, loc="center")
    result = save_plot(fig, FIGURES[3]); result.update(student_coordinates=student_coordinates, student_accepted_totals=totals,
        laboratory_camera_denominators=bundle["manifest"]["camera_denominators"]); plots.append(result)
    return plots


def sanitized(output):
    output = output.replace(str(Path(".").resolve()), "<repo>").replace(Path(".").resolve().as_posix(), "<repo>")
    output = re.sub(r"\b[A-Za-z]:[\\/][^\s\"<>]+", "<external-path>", output)
    return output





def markdown_table(headers, rows):
    def cell(value): return str(value).replace("|", "/").replace("\n", " ")
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"] +
        ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]) + "\n\n"


def fmt(value, digits=3):
    return "NA" if value is None else f"{value:.{digits}f}"


def interval(d):
    return f"{fmt(d['median'])} [{fmt(d['q25'])}, {fmt(d['q75'])}]"





def write_analysis(bundle):
    write_json(ROOT / "qc_exclusion_manifest.json", bundle["manifest"])
    export("lab_agreement_pooled_qc", bundle["pooled"], bundle["pooled"]["rows"])
    export("lab_camera_summary_qc", bundle["cameras"], bundle["cameras"]["rows"])
    export("paired_camera_errors_qc", bundle["paired"], [dict(record_type="subject", **r) for r in bundle["paired"]["paired_subjects"]] + [dict(record_type="summary", **r) for r in bundle["paired"]["paired_summaries"]])
    export("phase_and_common_time_qc", bundle["phase_common"])
    export("depth_bias_and_ranges_qc", bundle["depth"], [dict(record_type="trial", **r) for r in bundle["depth"]["trials"]] + [dict(record_type="repetition", **r) for r in bundle["depth"]["repetitions"]] + [dict(record_type="summary", **r) for r in bundle["depth"]["summaries"]])
    export("lab_loo_influence_qc", bundle["loo"])
    export("lab_smoothing_sensitivity_qc", bundle["smoothing"], [dict(record_type="pooled", **r) for r in bundle["smoothing"]["pooled_summaries"]] + [dict(record_type="camera", **r) for r in bundle["smoothing"]["camera_summaries"]])










import argparse,ast,csv,hashlib,io,json,os,re,shutil,sys,tempfile,types
from pathlib import Path
PUBLIC_ROOT=Path(__file__).resolve().parents[2]
BUNDLED=PUBLIC_ROOT/'outputs/secondary_analyses'
EXTERNAL_SKIPS={'test_trc_parser_reads_repository_validation_file','test_mot_biomechanical_extraction_reads_confirmed_columns'}
_RUNTIME_OWNER=None
_ALLOW_OUTPUT=False

def configure(output=None):
    global ROOT,RUNTIME,_RUNTIME_OWNER,_ALLOW_OUTPUT
    if C is not None: raise RuntimeError('Configure before importing analysis helpers')
    os.chdir(PUBLIC_ROOT)
    if output is None:
        _RUNTIME_OWNER=tempfile.TemporaryDirectory(prefix='biomech-public-')
        scratch=Path(_RUNTIME_OWNER.name)
        ROOT=Path('outputs/secondary_analyses/lab_validation_sync_qc')
        shared=scratch
        _ALLOW_OUTPUT=False
    else:
        output=Path(output).resolve()
        main=PUBLIC_ROOT.parent/'Biomechanical Pose Estimation'
        if output==PUBLIC_ROOT or output.is_relative_to(PUBLIC_ROOT) or output==main or output.is_relative_to(main):
            raise ValueError('Reproduction destination must be outside both protected repositories')
        if output.exists(): raise FileExistsError('Refusing existing reproduction destination')
        ROOT=output;shared=output;_ALLOW_OUTPUT=True
    RUNTIME=shared/'_runtime'
    return shared

def require_owned(path):
    p=Path(path);resolved=p.resolve()
    if not any(resolved.is_relative_to(root.resolve()) for root in (ROOT,RUNTIME)):
        raise PermissionError('Write outside owned output/runtime rejected')
    return p

def _audit(event,args):
    def permitted(p):
        roots=(RUNTIME.resolve().parent,ROOT.resolve()) if _ALLOW_OUTPUT else (RUNTIME.resolve().parent,)
        if isinstance(p,int) or p is None:return
        if not any(Path(p).resolve().is_relative_to(r) for r in roots):raise PermissionError('Write outside reproduction/runtime rejected')
    if event=='open':
        p,mode,flags=args
        if isinstance(p,int) or p is None:return
        writing=(mode and any(v in mode for v in 'wax+')) or (flags and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if writing:permitted(p)
        elif Path(p).suffix.lower() in {'.avi','.mov','.mp4','.m4v','.mkv','.webm','.wmv','.mts'}:
            raise PermissionError('Video content access prohibited')
    elif event in {'os.mkdir','os.remove','os.rmdir','os.chmod','os.utime'}:permitted(args[0])
    elif event in {'os.rename','os.link','os.symlink'}:permitted(args[0]);permitted(args[1])

def bootstrap(shared=None):
    global C,np,_GUARD,RUNTIME
    if C is not None:return C
    if shared is None:shared=configure()
    RUNTIME=Path(shared)/'_runtime'
    os.environ.update(PYTHONDONTWRITEBYTECODE='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',MPLBACKEND='Agg')
    sys.addaudithook(_audit);_GUARD=True
    source=PUBLIC_ROOT/'tools/secondary_analysis/_common.py'
    tree=ast.parse(source.read_text(encoding='utf-8'),filename='tools/secondary_analysis/_common.py')
    functions=[ast.dump(n) for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))]
    replaced=0
    for n in tree.body:
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='OUT' for t in n.targets):
            n.value=ast.Call(func=ast.Name(id='Path',ctx=ast.Load()),args=[ast.Constant(str(shared))],keywords=[]);replaced+=1
    assert replaced==1
    assert functions==[ast.dump(n) for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))]
    name='tools.secondary_analysis._common';module=types.ModuleType(name)
    module.__file__='tools/secondary_analysis/_common.py';module.__package__='tools.secondary_analysis';sys.modules[name]=module
    exec(compile(ast.fix_missing_locations(tree),module.__file__,'exec'),module.__dict__)
    C,np=module,module.np
    return C

def cleanup():
    if C is not None:C.plt.close('all')
    if RUNTIME.exists():shutil.rmtree(RUNTIME)
    if _RUNTIME_OWNER is not None:_RUNTIME_OWNER.cleanup()

def comparable_export(value):
    """Key only the set-derived maxima collection; preserve every other order."""
    if isinstance(value,dict):
        result={k:comparable_export(v) for k,v in value.items()}
        if 'maximum_median_shifts' in result:
            rows=result['maximum_median_shifts']
            keys=[(r['unit'],r['metric'],r['phase_method']) for r in rows]
            if len(set(keys))!=len(keys):raise AssertionError('Duplicate maximum-summary identity')
            result['maximum_median_shifts']=sorted(rows,key=lambda r:(r['unit'],r['metric'],r['phase_method']))
        return result
    if isinstance(value,list):return [comparable_export(v) for v in value]
    return value


def compare_exports(destination,groups):
    checks=[]
    for group in groups:
        for original in sorted((BUNDLED/group).iterdir()):
            if original.suffix not in {'.json','.csv'}:continue
            generated=Path(destination)/group/original.name
            if not generated.is_file():raise AssertionError('Missing regenerated artifact: '+original.name)
            if original.suffix=='.json':
                differences=C.numeric_compare(comparable_export(read_json(original)),comparable_export(read_json(generated)))
                maximum=max((x[0] for x in differences),default=0.)
                if maximum>1e-10:raise AssertionError('Analytical mismatch: '+original.name)
            else:
                # Every numeric CSV field is also checked, including embedded JSON.
                with original.open(newline='',encoding='utf-8') as f:a=list(csv.DictReader(f))
                with generated.open(newline='',encoding='utf-8') as f:b=list(csv.DictReader(f))
                def decoded(rows):
                    result=[]
                    for row in rows:
                        item={}
                        for k,v in row.items():
                            try:item[k]=json.loads(v)
                            except (ValueError,TypeError):item[k]=v
                        result.append(item)
                    return result
                maximum=max((x[0] for x in C.numeric_compare(decoded(a),decoded(b))),default=0.)
                if maximum>1e-10:raise AssertionError('CSV mismatch: '+original.name)
            checks.append(dict(path=(Path(group)/original.name).as_posix(),max_absolute_delta=maximum))
    return checks

def run_pytest(target):
    bootstrap()
    import pytest
    class Results:
        def __init__(self):self.passed=0;self.skipped=[];self.failed=[]
        def pytest_runtest_logreport(self,report):
            if report.when=='call' and report.passed:self.passed+=1
            if report.skipped:self.skipped.append(report.nodeid)
            if report.failed:self.failed.append(report.nodeid)
    result=Results()
    sys.modules.setdefault('tools.secondary_analysis.analyze_lab_sync_qc',sys.modules[__name__])
    status=pytest.main(['-p','no:cacheprovider','--basetemp',str(RUNTIME/'pytest'),'--log-file',str(RUNTIME/'pytest.log'),'-q',target],plugins=[result])
    if status or result.failed:raise AssertionError('Test suite failed')
    if any(node.rsplit('::',1)[-1] not in EXTERNAL_SKIPS for node in result.skipped):raise AssertionError('Unexpected skipped test')
    print(json.dumps(dict(suite=target,passed=result.passed,skipped=result.skipped,failed=result.failed),allow_nan=False))

def public_summary(source):
    text=Path(source).read_text(encoding='utf-8')
    return text

def csv_values(path):
    with Path(path).open(newline='',encoding='utf-8') as handle:rows=list(csv.DictReader(handle))
    result=[]
    for row in rows:
        decoded={}
        for key,value in row.items():
            try:decoded[key]=json.loads(value)
            except (ValueError,TypeError):decoded[key]=value
        result.append(decoded)
    return result


def main():
    parser=argparse.ArgumentParser(description='Public read-only-input synchronization-QC reproduction')
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--verify',action='store_true');group.add_argument('--output-dir',type=Path);group.add_argument('--pytest-target')
    args=parser.parse_args();output=args.output_dir.resolve() if args.output_dir else None
    try:
        shared=configure(output);bootstrap(shared)
        if args.pytest_target:run_pytest(args.pytest_target);return
        if args.verify:
            global ROOT,_ALLOW_OUTPUT
            ROOT=RUNTIME.parent/'qc-reproduction';_ALLOW_OUTPUT=True
        bundle=build();checks=numerical_checks(bundle);write_analysis(bundle);figures=render(bundle)
        write_new(ROOT/'LAB_SYNC_QC_SUMMARY.md',public_summary(BUNDLED/'lab_validation_sync_qc/LAB_SYNC_QC_SUMMARY.md').encode('utf-8'))
        comparisons=[]
        for original in sorted((BUNDLED/'lab_validation_sync_qc').iterdir()):
            if original.suffix not in {'.json','.csv'}:continue
            loader=read_json if original.suffix=='.json' else csv_values
            differences=C.numeric_compare(loader(original),loader(ROOT/original.name))
            maximum=max((v[0] for v in differences),default=0.)
            assert maximum<=1e-10,original.name
            comparisons.append(dict(path=original.name,max_absolute_delta=maximum))
        report=dict(status='passed',analysis='laboratory_sync_qc',numerical_checks=checks,comparisons=comparisons,figures=figures,
                    note='Public numeric inputs only; bundled results unchanged.')
        write_json(ROOT/'reproduction_report.json',report)
        print(json.dumps(report,allow_nan=False,indent=2))
    finally:cleanup()

if __name__ == "__main__":
    main()
