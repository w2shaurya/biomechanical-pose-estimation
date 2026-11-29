"""Plot existing smartphone-only kinematics without rerunning pose extraction.

From the repository root::

    python -m src.smartphone_experiments.plot_smartphone_kinematics \
        --participants participant1 participant2

Each trial receives full-video and accepted-repetition views. The stored CSV
values and repetition decisions are used as-is: plotting never smooths,
interpolates, or changes the measurement files.


Pipeline role:
    Inspection-only consumer of full-frame kinematics.csv, repetitions.json,
    and metadata.json. Produces six full-video and six accepted-repetition
    300-dpi PNGs per trial, with accepted/rejected event annotations and review
    notices. Batch mode records every trial outcome in a plotting manifest.

Notes:
    Included knee angles remain straight-equals-180 degrees; depth is a
    unitless normalized ratio. Existing plots are preserved. Missing depth or
    zero accepted repetitions produces an explicit unavailable annotation,
    rather than an invented zero waveform.
"""

from __future__ import annotations

import argparse
import json
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.smartphone_experiments.run_smartphone_extraction import (
    DEFAULT_OUTPUT_ROOT,
    discover_participants,
)


ANGLE_PLOTS = (
    ("right_knee", "right_knee_angle", "Knee angle (degrees; straight = 180)"),
    ("left_knee", "left_knee_angle", "Knee angle (degrees; straight = 180)"),
    ("right_hip", "right_hip_angle", "Hip flexion (degrees)"),
    ("left_hip", "left_hip_angle", "Hip flexion (degrees)"),
    ("trunk_inclination", "trunk_inclination", "Trunk inclination (degrees from image vertical)"),
)
PLOT_NAMES = tuple(item[0] for item in ANGLE_PLOTS) + ("squat_depth",)
FULL_FOLDER = "plots_full_video"
REPETITIONS_FOLDER = "plots_repetitions"


def _load_trial(folder: Path) -> tuple[pd.DataFrame, dict, dict]:
    """Validate saved timeline and decision consistency before rendering.

    Args:
        folder (pathlib.Path): Existing participant/trial folder.

    Returns:
        tuple[pandas.DataFrame, dict, dict]: Full trajectory, repetition summary, and
            metadata.

    Raises:
        FileNotFoundError: Required saved files are absent.
        ValueError: Timeline, schema, repetition IDs, counts, or review flags disagree.
    """
    for name in ("kinematics.csv", "repetitions.json", "metadata.json"):
        if not (folder / name).is_file():
            raise FileNotFoundError(f"Missing {folder / name}")
    data = pd.read_csv(folder / "kinematics.csv", dtype={"rep_id": "Int64", "in_repetition": "boolean"})
    summary = json.loads((folder / "repetitions.json").read_text(encoding="utf-8"))
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    required = {"frame", "time", "rep_id", "in_repetition", "squat_depth"}
    required.update(column for _, column, _ in ANGLE_PLOTS)
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"{folder}: missing kinematic columns {sorted(missing)}")
    if data.empty or data["frame"].duplicated().any() or not data["frame"].is_monotonic_increasing:
        raise ValueError(f"{folder}: frame timeline is empty or unordered")
    times = data["time"].to_numpy(dtype=float)
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError(f"{folder}: video times must be finite and increasing")
    accepted = [item for item in summary["candidates"] if item["accepted"]]
    if len(accepted) != summary["accepted_repetitions"]:
        raise ValueError(f"{folder}: accepted candidate count differs from summary")
    if set(data["rep_id"].dropna().astype(int)) != {item["rep_id"] for item in accepted}:
        raise ValueError(f"{folder}: repetition IDs differ from the decision record")
    if bool(metadata["review_required"]) != bool(summary["review_required"]):
        raise ValueError(f"{folder}: review flags differ")
    return data, summary, metadata


def _title(folder: Path, measurement: str, summary: dict) -> str:
    """Expose trial identity and review status in the figure title.

    Args:
        folder (pathlib.Path): Participant/trial folder.
        measurement (str): Human-readable measurement name.
        summary (dict): Repetition counts and review_required flag.

    Returns:
        str: Figure title with a review/count suffix when required.
    """
    title = f"{folder.parent.name} {folder.name}: {measurement} — smartphone MediaPipe"
    if summary["review_required"]:
        title += f" | Review required ({summary['accepted_repetitions']}/2 reps accepted)"
    return title


def _decorate(ax, folder: Path, measurement: str, ylabel: str, summary: dict) -> None:
    """Apply consistent units, timing labels, and a visible review notice.

    Args:
        ax (matplotlib.axes.Axes): Axes to decorate.
        folder (pathlib.Path): Participant/trial folder.
        measurement (str): Measurement title.
        ylabel (str): Measurement axis label and units.
        summary (dict): Saved repetition decisions and review_required flag.

    Returns:
        None. Modifies only the supplied axes.
    """
    ax.set_title(_title(folder, measurement, summary))
    ax.set_xlabel("Video time (seconds)")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    if summary["review_required"]:
        ax.text(0.99, 0.97, "REVIEW REQUIRED", transform=ax.transAxes,
                ha="right", va="top", color="firebrick", weight="bold")


def _rep_mask(data: pd.DataFrame, rep_id: int) -> np.ndarray:
    """Select a saved repetition while treating unassigned IDs as false.

    Args:
        data (pandas.DataFrame): Full trajectory with nullable rep_id.
        rep_id (int): Accepted repetition identifier.

    Returns:
        numpy.ndarray: Boolean row mask for the requested repetition.
    """
    return data["rep_id"].eq(rep_id).fillna(False).to_numpy(dtype=bool)


def _full_video_plot(
    ax, data: pd.DataFrame, summary: dict, folder: Path,
    label: str, column: str, ylabel: str,
) -> None:
    """Show measured trajectories and saved accepted/rejected candidate context.

    Args:
        ax (matplotlib.axes.Axes): Target axes to draw on.
        data (pandas.DataFrame): Saved full-frame kinematics; NaNs remain gaps.
        summary (dict): Saved repetition decisions and review status.
        folder (pathlib.Path): Participant/trial folder used for labels.
        label (str): Human-readable measurement title.
        column (str): Saved kinematic column to plot without modification.
        ylabel (str): Axis label including measurement units.

    Returns:
        None. Draws the original video timeline on ax.
    """
    times = data["time"].to_numpy(dtype=float)
    values = data[column].to_numpy(dtype=float)
    # Depth exists only in accepted windows with valid upright anchors;
    # drawing an all-video depth line would imply unsupported measurements.
    if column != "squat_depth":
        ax.plot(times, values, color="0.65", linewidth=1.3, label="All video frames")
    accepted = [item for item in summary["candidates"] if item["accepted"]]
    for number, item in enumerate(accepted):
        mask = _rep_mask(data, item["rep_id"])
        ax.axvspan(item["start_time"], item["end_time"], color="tab:orange", alpha=0.10)
        ax.plot(times[mask], values[mask], color="tab:orange", linewidth=2,
                label="Accepted repetition" if number == 0 else None)
    rejected = [item for item in summary["candidates"] if not item["accepted"]]
    for number, item in enumerate(rejected):
        ax.axvline(item["peak_time"], color="firebrick", linestyle="--", alpha=0.7,
                   label="Rejected candidate peak" if number == 0 else None)
    if column == "squat_depth" and not accepted:
        ax.text(0.5, 0.5, "Depth unavailable: no accepted repetitions",
                transform=ax.transAxes, ha="center", va="center")
    _decorate(ax, folder, label, ylabel, summary)
    ax.set_xlim(times[0], times[-1])
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="best")


def _repetition_plot(
    ax, data: pd.DataFrame, summary: dict, folder: Path,
    label: str, column: str, ylabel: str,
) -> None:
    """Draw each accepted repetition separately so idle intervals stay disconnected.

    Args:
        ax (matplotlib.axes.Axes): Target axes to draw on.
        data (pandas.DataFrame): Saved full-frame kinematics; NaNs remain gaps.
        summary (dict): Saved repetition decisions and review status.
        folder (pathlib.Path): Participant/trial folder used for labels.
        label (str): Human-readable measurement title.
        column (str): Saved kinematic column to plot without modification.
        ylabel (str): Axis label including measurement units.

    Returns:
        None. Draws accepted trajectories and review labels on ax.
    """
    times = data["time"].to_numpy(dtype=float)
    values = data[column].to_numpy(dtype=float)
    accepted = sorted((item for item in summary["candidates"] if item["accepted"]),
                      key=lambda item: item["rep_id"])
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for number, item in enumerate(accepted):
        mask = _rep_mask(data, item["rep_id"])
        # Each repetition is a separate line, so idle gaps are never connected.
        ax.plot(times[mask], values[mask], color=colors[number % len(colors)],
                linewidth=2, label=f"Rep {item['rep_id']}")
    if not accepted:
        ax.text(0.5, 0.5, "No accepted repetitions", transform=ax.transAxes,
                ha="center", va="center")
    _decorate(ax, folder, label, ylabel, summary)
    if accepted:
        ax.set_xlim(accepted[0]["start_time"], accepted[-1]["end_time"])
        ax.legend(loc="best")


def _depth_by_repetition(ax, data: pd.DataFrame, summary: dict, folder: Path) -> None:
    """Display measured peak normalized depth for each accepted repetition.

    Args:
        ax (matplotlib.axes.Axes): Target axes to draw on.
        data (pandas.DataFrame): Saved full-frame kinematics; NaNs remain gaps.
        summary (dict): Saved repetition decisions and review status.
        folder (pathlib.Path): Participant/trial folder used for labels.

    Returns:
        None. Draws peak depth values or an explicit no-repetition notice.

    Raises:
        ValueError: An accepted repetition has no finite saved depth.
    """
    accepted = sorted((item for item in summary["candidates"] if item["accepted"]),
                      key=lambda item: item["rep_id"])
    depths = []
    for item in accepted:
        depth = data.loc[_rep_mask(data, item["rep_id"]), "squat_depth"].to_numpy(dtype=float)
        finite = depth[np.isfinite(depth)]
        if not len(finite):
            raise ValueError(f"{folder}: accepted rep {item['rep_id']} has no finite depth")
        depths.append(float(np.max(finite)))
    if depths:
        x = np.arange(1, len(depths) + 1)
        ax.plot(x, depths, marker="o", color="tab:orange", linewidth=2,
                label="MediaPipe peak depth")
        ax.set_xticks(x, [f"Rep {item['rep_id']}" for item in accepted])
        ax.set_xlim(0.7, len(depths) + 0.3)
        ax.legend(loc="best")
    else:
        ax.text(0.5, 0.5, "No accepted repetitions", transform=ax.transAxes,
                ha="center", va="center")
        ax.set_xticks([])
    ax.set_title(_title(folder, "Peak squat depth by repetition", summary))
    ax.set_ylabel("Normalized squat depth (length ratio)")
    ax.grid(True, alpha=0.3)
    if summary["review_required"]:
        ax.text(0.99, 0.97, "REVIEW REQUIRED", transform=ax.transAxes,
                ha="right", va="top", color="firebrick", weight="bold")


def _save_new_plot(path: Path, painter) -> bool:
    """Write an absent PNG; leave every pre-existing plot untouched.

    Render through a temporary file while preserving earlier destination plots.

    Args:
        path (pathlib.Path): Target PNG path; an existing file is skipped.
        painter (Callable): Callback receiving one axes and drawing its content.

    Returns:
        bool: True if a new 300-dpi PNG was published; False if already present.
    """
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    # Inspection rendering is additive: an earlier figure must not be
    # regenerated over the preserved research artifact.
    figure, ax = plt.subplots(figsize=(12, 6))
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        painter(ax)
        figure.tight_layout()
        figure.savefig(temporary, format="png", dpi=300, bbox_inches="tight")
        if path.exists():
            return False
        temporary.rename(path)
        return True
    finally:
        plt.close(figure)
        temporary.unlink(missing_ok=True)


def plot_trial(folder: Path) -> dict:
    """Create two sets of six plots for one existing trial folder.

    Render the twelve inspection figures from validated saved measurements.

    Args:
        folder (pathlib.Path): Existing participant/trial folder.

    Returns:
        dict: Trial status, generated/skipped counts, review status, and accepted count.

    Raises:
        ValueError: Saved identity, timeline, or depth data are inconsistent.
        OSError: Required input or figure output cannot be accessed.
    """
    data, summary, metadata = _load_trial(folder)
    if metadata["participant"].lower() != folder.parent.name.lower():
        raise ValueError(f"{folder}: participant metadata does not match its folder")
    generated = skipped = 0
    for slug, column, ylabel in ANGLE_PLOTS:
        label = slug.replace("_", " ").title()
        full_path = folder / FULL_FOLDER / f"{slug}.png"
        rep_path = folder / REPETITIONS_FOLDER / f"{slug}.png"
        generated += _save_new_plot(
            full_path,
            lambda ax, label=label, column=column, ylabel=ylabel:
                _full_video_plot(ax, data, summary, folder, label, column, ylabel),
        )
        generated += _save_new_plot(
            rep_path,
            lambda ax, label=label, column=column, ylabel=ylabel:
                _repetition_plot(ax, data, summary, folder, label, column, ylabel),
        )
    generated += _save_new_plot(
        folder / FULL_FOLDER / "squat_depth.png",
        lambda ax: _full_video_plot(ax, data, summary, folder, "Squat depth", "squat_depth",
                                    "Normalized squat depth (length ratio)"),
    )
    generated += _save_new_plot(
        folder / REPETITIONS_FOLDER / "squat_depth.png",
        lambda ax: _depth_by_repetition(ax, data, summary, folder),
    )
    skipped = 2 * len(PLOT_NAMES) - generated
    return {"participant": folder.parent.name, "trial": folder.name,
            "status": "complete", "generated": generated, "skipped_existing": skipped,
            "review_required": summary["review_required"],
            "accepted_repetitions": summary["accepted_repetitions"]}


def plot_batch(input_root: str | Path = DEFAULT_OUTPUT_ROOT,
               participants: list[str] | None = None) -> dict:
    """Plot every trial in selected participant folders and write a manifest.

    Process selected saved trials and retain failed plot outcomes in a manifest.

    Args:
        input_root (str or pathlib.Path): Absolute extracted/versioned participant root.
        participants (list[str] or None): Participant filter passed to folder discovery.

    Returns:
        dict: Input root and trial outcome list; also writes a timestamped manifest.

    Raises:
        OSError: Root discovery or manifest output fails.
        ValueError: Participant selection or root specification is invalid.
    """
    folders = discover_participants(input_root, participants)
    report = {"input_root": str(Path(input_root).absolute()), "trials": []}
    for participant in folders:
        for trial in sorted((path for path in participant.iterdir() if path.is_dir()),
                            key=lambda path: path.name.lower()):
            try:
                result = plot_trial(trial)
            except Exception as exc:
                result = {"participant": participant.name, "trial": trial.name,
                          "status": "failed", "error": str(exc),
                          "traceback": traceback.format_exc()}
            report["trials"].append(result)
            print(f"{participant.name}/{trial.name}: {result['status']}" +
                  (f" ({result['error']})" if "error" in result else ""))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    manifest = Path(input_root) / f"plot_manifest_{stamp}.json"
    manifest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Plot manifest: {manifest}")
    return report


def main(argv: list[str] | None = None) -> int:
    """Route inspection plotting options and expose any trial failure as nonzero.

    Args:
        argv (list[str] or None): CLI options, or process arguments when None.

    Returns:
        int: Zero if all trial outcomes succeeded, otherwise one.

    Raises:
        SystemExit: CLI or root validation fails.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", default=str(DEFAULT_OUTPUT_ROOT),
                        help="Absolute local root of extracted smartphone trials")
    parser.add_argument("--participants", nargs="+", metavar="PARTICIPANT",
                        help="Only plot these participant folders")
    args = parser.parse_args(argv)
    try:
        report = plot_batch(args.input_root, args.participants)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return int(any(item["status"] == "failed" for item in report["trials"]))


if __name__ == "__main__":
    raise SystemExit(main())
