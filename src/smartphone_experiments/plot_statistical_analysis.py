"""Plot saved smartphone repeatability and robustness statistics.

Run after both analysis scripts, for example::

    python -m src.smartphone_experiments.plot_statistical_analysis \
        --participants participant1 participant2

The JSON supplies each baseline mean and SD. Individual traces use the same
peak-anchored normalizer as the analysis scripts; no statistics are changed.


Pipeline role:
    Reads participant repeatability.json and robustness.json alongside their
    matching versioned repetition CSVs. Draws saved baseline means/SDs with
    accepted peak-anchored repetitions, producing four figures per geometry
    and perturbation (36 per participant) under the participant plots folder.

Notes:
    Reference bands are descriptive variation, not laboratory truth or
    acceptance limits. JSON identity, phase grid, and input root are checked
    before plotting. No statistics or decisions are rewritten; existing PNGs
    are skipped and unsupported waveforms remain visibly unavailable.
"""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.smartphone_experiments.analysis_common import (
    BASELINE_GROUPS, DEFAULT_STATISTICAL_ROOT, MEASUREMENTS, PERTURBATIONS,
    PHASE_GRID, baseline_repetitions, load_participant, normalize_repetition,
    participant_names,
)
from src.smartphone_experiments.resegment_saved_kinematics import DEFAULT_VERSIONED_ROOT


FIGURES = {
    "knees": (("left_knee", "Left knee"), ("right_knee", "Right knee")),
    "hips": (("left_hip", "Left hip"), ("right_hip", "Right hip")),
    "trunk_inclination": (("trunk_inclination", "Trunk inclination"),),
    "squat_depth": (("squat_depth", "Squat depth"),),
}


def _read_analysis(path: Path, participant: str, analysis_type: str,
                   input_root: Path) -> dict:
    """Require statistical JSON to match the plotted participant and source tree.

    Args:
        path (pathlib.Path): Saved participant analysis JSON.
        participant (str): Expected participant identifier.
        analysis_type (str): Expected repeatability or robustness analysis_type value.
        input_root (pathlib.Path): Versioned source root used for repetition overlays.

    Returns:
        dict: Validated saved report.

    Raises:
        FileNotFoundError: Report does not exist.
        ValueError: Identity, phase normalization/grid, or input-root provenance
            differs.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Missing statistical JSON: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("participant") != participant or payload.get("analysis_type") != analysis_type:
        raise ValueError(f"Participant or analysis type mismatch: {path}")
    if payload.get("primary_normalization") != "peak_anchored":
        raise ValueError(f"Expected peak-anchored primary normalization: {path}")
    if not np.array_equal(payload.get("phase_percent"), PHASE_GRID):
        raise ValueError(f"Expected 101 cycle points from 0 to 100%: {path}")
    saved_input_root = Path(payload.get("input_root", ""))
    if not saved_input_root.is_absolute():
        # Public provenance is relative to this checkout, never the caller's cwd.
        saved_input_root = Path(__file__).resolve().parents[2] / saved_input_root
    if saved_input_root.resolve() != input_root.resolve():
        raise ValueError(f"JSON input root differs from plotting input root: {path}")
    return payload


def _curve(values: list | None) -> np.ndarray:
    """Turn JSON nulls into gaps; a wholly absent curve stays empty.

    Restore JSON nulls as visible gaps on the fixed phase grid.

    Args:
        values (list or None): Saved 101-point curve or an absent curve.

    Returns:
        numpy.ndarray: Float curve of length 101 with non-finite values as NaN.

    Raises:
        ValueError: A provided curve has the wrong number of phase points.
    """
    if values is None:
        return np.full(len(PHASE_GRID), np.nan)
    if len(values) != len(PHASE_GRID):
        raise ValueError("Statistical waveform must contain 101 phase points")
    curve = np.asarray([np.nan if value is None else float(value) for value in values])
    curve[~np.isfinite(curve)] = np.nan
    return curve


def _axis_label(measurement: str) -> str:
    """Keep included-knee, flexion-positive, posture, and depth units explicit.

    Args:
        measurement (str): Registered measurement key.

    Returns:
        str: Axis label describing the implemented construct and units.
    """
    unit = MEASUREMENTS[measurement][1]
    if measurement.endswith("knee"):
        return "Knee included angle (degrees; straight = 180)"
    if measurement.endswith("hip"):
        return "Hip flexion (degrees)"
    if measurement == "trunk_inclination":
        return "Trunk inclination (degrees from image vertical)"
    if unit == "normalized_length_ratio":
        return "Normalized squat depth (length ratio)"
    return unit


def _draw_axis(ax, measurement: str, subtitle: str, baseline: dict,
               traces: list[tuple[str, dict]], overlay_kind: str) -> None:
    """Draw one measured signal without connecting missing phase points.

    Overlay accepted cycles on saved descriptive baseline curves.

    Args:
        ax (matplotlib.axes.Axes): Target signal panel.
        measurement (str): Registered measurement key.
        subtitle (str): Panel title.
        baseline (dict): Saved mean/SD arrays for the matching geometry.
        traces (list[tuple[str, dict]]): Labels and loaded accepted repetitions.
        overlay_kind (str): 'baseline' for repeatability styling, otherwise perturbation
            styling.

    Returns:
        None. Draws curves, units, gaps, and availability notices on ax.
    """
    mean = _curve(baseline.get("mean"))
    sd = _curve(baseline.get("sd"))
    # A missing SD is unknown variability, not zero variability; shade only
    # phase points where both the saved mean and sample SD are available.
    valid_band = np.isfinite(mean) & np.isfinite(sd)
    if np.any(valid_band):
        ax.fill_between(
            PHASE_GRID, mean - sd, mean + sd, where=valid_band,
            color="tab:blue", alpha=0.18, label="Observed baseline ±1 SD",
        )
    if np.any(np.isfinite(mean)):
        ax.plot(PHASE_GRID, mean, color="tab:blue", linewidth=2.4,
                label="Baseline mean", zorder=3)
    else:
        ax.text(0.5, 0.55, "Baseline waveform unavailable", transform=ax.transAxes,
                ha="center", va="center", color="firebrick")

    plotted = 0
    for index, (label, repetition) in enumerate(traces):
        wave = normalize_repetition(repetition, measurement, "peak_anchored")
        if not np.any(np.isfinite(wave)):
            continue
        if overlay_kind == "baseline":
            color = "0.40"
            linestyle = "-"
            alpha = 0.48
            linewidth = 1.1
        else:
            color = ("tab:orange", "tab:green")[index % 2]
            linestyle = "--"
            alpha = 0.9
            linewidth = 1.8
        ax.plot(PHASE_GRID, wave, color=color, linestyle=linestyle,
                alpha=alpha, linewidth=linewidth, label=label)
        plotted += 1
    if not plotted:
        ax.text(0.5, 0.42, "No valid repetition waveform", transform=ax.transAxes,
                ha="center", va="center", color="0.40")

    ax.set_title(subtitle)
    ax.set_xlabel("Squat cycle (%) — knee-flexion peak at 50%")
    ax.set_ylabel(_axis_label(measurement))
    ax.set_xlim(0, 100)
    ax.axvline(50, color="0.75", linestyle=":", linewidth=1)
    ax.grid(alpha=0.25)
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="best", fontsize=8)


def _save_new_figure(path: Path, title: str, measurements: tuple,
                     baseline_by_measurement: dict,
                     traces: list[tuple[str, dict]], overlay_kind: str,
                     review_flag: bool, review_reason: str | None) -> bool:
    """Render a 300-dpi PNG only when no earlier file occupies the path.

    Render a review-aware figure without replacing an earlier PNG.

    Args:
        path (pathlib.Path): Target figure path.
        title (str): Participant/geometry/condition title.
        measurements (tuple): Measurement-key and subtitle pairs, one per panel.
        baseline_by_measurement (dict): Saved baseline mean/SD and review metadata by
            key.
        traces (list[tuple[str, dict]]): Labelled accepted repetitions.
        overlay_kind (str): Baseline or perturbation styling mode.
        review_flag (bool): Whether the figure needs a review notice.
        review_reason (str or None): Saved explanatory text for the review notice.

    Returns:
        bool: True for a newly written 300-dpi figure, False for a preserved
            destination.
    """
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, len(measurements),
                               figsize=(6.4 * len(measurements), 5.5), squeeze=False)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        for ax, (measurement, subtitle) in zip(axes[0], measurements):
            baseline = baseline_by_measurement.get(measurement, {})
            _draw_axis(ax, measurement, subtitle, baseline, traces, overlay_kind)
            if baseline.get("review_flag"):
                review_flag = True
        figure.suptitle(title + ("  |  REVIEW REQUIRED" if review_flag else ""),
                         color="firebrick" if review_flag else "black")
        if review_flag and review_reason:
            figure.text(0.5, 0.01, review_reason, ha="center", va="bottom",
                        fontsize=8, color="firebrick", wrap=True)
        figure.tight_layout(rect=(0, 0.04 if review_flag else 0, 1, 0.94))
        figure.savefig(temporary, format="png", dpi=300, bbox_inches="tight")
        if path.exists():
            return False
        temporary.rename(path)
        return True
    finally:
        plt.close(figure)
        temporary.unlink(missing_ok=True)


def plot_participant(input_root: Path, analysis_root: Path, participant: str) -> dict:
    """Create four baseline plots per geometry and four per perturbation.

    Render geometry-matched baseline and perturbation panels from saved results.

    Args:
        input_root (pathlib.Path): Versioned repetition root matching saved report
            provenance.
        analysis_root (pathlib.Path): Participant statistical JSON and plot root.
        participant (str): Participant directory name.

    Returns:
        dict: Participant identity and generated/skipped/expected figure counts.

    Raises:
        ValueError: Reports, phase grids, or perturbation baseline geometry disagree.
        OSError: Required input or figure output is inaccessible.
    """
    destination = analysis_root / participant
    repeatability = _read_analysis(destination / "repeatability.json", participant,
                                   "intrasession_repeatability", input_root)
    robustness = _read_analysis(destination / "robustness.json", participant,
                                "environmental_robustness", input_root)
    trials = load_participant(input_root, participant)
    generated = skipped = 0

    for group in BASELINE_GROUPS:
        summary = repeatability["baseline_groups"][group]
        baseline = {
            name: {
                **item["baseline_distribution"],
                "review_flag": item.get("review_flag", False),
            }
            for name, item in summary["waveforms"]["peak_anchored"].items()
        }
        traces = [(f"{stem} rep {rep['id']}", rep)
                  for stem, rep in baseline_repetitions(trials, group)]
        for slug, measurements in FIGURES.items():
            path = destination / "plots" / "repeatability" / group / f"{slug}.png"
            created = _save_new_figure(
                path, f"{participant} — {group.replace('_', ' ')} baseline (n={len(traces)})",
                measurements, baseline, traces, "baseline",
                summary["review_flag"], summary.get("review_reason"),
            )
            generated += int(created)
            skipped += int(not created)

    for condition in PERTURBATIONS:
        summary = robustness["conditions"][condition]
        group = summary["baseline_group"]
        if group != trials[condition]["baseline_group"]:
            raise ValueError(f"Baseline geometry mismatch for {participant}/{condition}")
        baseline = robustness["baseline_references"][group]["methods"]["peak_anchored"]
        traces = [(f"{condition} rep {rep['id']}", rep)
                  for rep in trials[condition]["repetitions"]]
        for slug, measurements in FIGURES.items():
            measurement_review = any(
                summary["methods"]["peak_anchored"].get(name, {}).get("review_flag", False)
                for name, _ in measurements
            )
            path = destination / "plots" / "robustness" / condition / f"{slug}.png"
            created = _save_new_figure(
                path, f"{participant} — {condition} vs {group.replace('_', ' ')} baseline",
                measurements, baseline, traces, "perturbation",
                summary["review_flag"] or measurement_review,
                summary.get("review_reason") or (
                    "Measurement has insufficient valid phase points" if measurement_review else None
                ),
            )
            generated += int(created)
            skipped += int(not created)
    return {"participant": participant, "generated": generated,
            "skipped_existing": skipped, "expected": 4 * (len(BASELINE_GROUPS) + len(PERTURBATIONS))}


def main(argv: list[str] | None = None) -> int:
    """Resolve selected participants and render their statistical inspection figures.

    Args:
        argv (list[str] or None): CLI options; None reads process arguments.

    Returns:
        int: Zero after all selected participants are handled.

    Raises:
        SystemExit: Participant discovery, report validation, or figure I/O fails.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-root", type=Path, default=DEFAULT_STATISTICAL_ROOT)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_VERSIONED_ROOT)
    parser.add_argument("--participants", nargs="+", metavar="PARTICIPANT")
    args = parser.parse_args(argv)
    try:
        selected = participant_names(args.input_root, args.participants)
        for participant in selected:
            outcome = plot_participant(args.input_root, args.analysis_root, participant)
            print(f"{participant}: {outcome['generated']} plots written, "
                  f"{outcome['skipped_existing']} existing plots preserved")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
