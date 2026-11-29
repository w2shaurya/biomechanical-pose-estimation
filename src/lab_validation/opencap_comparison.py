"""Supplementary OpenCap comparison, isolated from primary validation outputs.

Pipeline role:
    Isolated supplementary knee comparison. Reads OpenSim MOT flexion values,
    converts to included angles, independently synchronizes them against the
    laboratory, and restricts three-way plots to the shared scored overlap.
    Writes supplementary CSVs, metrics, and plots under the OpenCap output tree.

Notes:
    These outputs do not enter primary MediaPipe validity aggregates. The
    retained payload label mentioning a MediaPipe hip midpoint is historical;
    active shared knee geometry uses same-side hips. The supplementary metrics
    and JSON writer retain their existing non-strict handling of undefined
    correlation; documentation does not change that behavior.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.lab_validation.mot_angle_extraction import extract_opencap_knee_angles
from src.lab_validation.sync_knee_angles import synchronize_knee_angles


@dataclass(frozen=True)
class MeasurementSpec:
    """Column contract for one supplementary OpenCap measurement family.

    Attributes:
        name (str): Supplementary measurement family identifier.
        predicted_columns (tuple[str, ...]): Ordered supplementary output columns.
        reference_columns (tuple[str, ...]): Laboratory columns paired in order.
        ylabel (str): Explicit angle convention and units for the plot axis.

    Notes:
        Frozen metadata only; this contract neither calculates nor transforms values.
    """

    name: str
    predicted_columns: tuple[str, ...]
    reference_columns: tuple[str, ...]
    ylabel: str


KNEE_SPEC = MeasurementSpec(
    name="knee",
    predicted_columns=("right_knee_angle_opencap", "left_knee_angle_opencap"),
    reference_columns=("right_knee_angle_lab", "left_knee_angle_lab"),
    ylabel="Knee angle (degrees; straight = 180)",
)


def _metrics(predicted, reference):
    """Compute the existing supplementary error/correlation summary.

    Args:
        predicted (array-like): Raw MediaPipe measurements on the already matched
            time/repetition support.
        reference (array-like): Corresponding laboratory measurements in the same units.

    Returns:
        dict: MAE/RMSE degrees, correlation, and count; below three pairs all statistics
            are None and constant-signal correlation may be NaN.
    """
    values = pd.DataFrame({"predicted": predicted, "reference": reference}).dropna()
    if len(values) < 3:
        return {"MAE_degrees": None, "RMSE_degrees": None, "correlation": None, "frame_count": int(len(values))}
    error = values["predicted"] - values["reference"]
    correlation = np.nan if values["predicted"].std() == 0 or values["reference"].std() == 0 else float(
        np.corrcoef(values["predicted"], values["reference"])[0, 1]
    )
    return {"MAE_degrees": float(np.mean(np.abs(error))), "RMSE_degrees": float(np.sqrt(np.mean(error ** 2))),
            "correlation": correlation, "frame_count": int(len(values))}


def _build_common_window(mediapipe_synced, opencap_synced, specifications=(KNEE_SPEC,)):
    """Return a shared, non-extrapolated scoring window for registered specs.

    Restrict primary scored times to the supplementary scored lab-time range.

    Args:
        mediapipe_synced (str or pathlib.Path): Primary held-out synchronized knee CSV.
        opencap_synced (str or pathlib.Path): Independently synchronized OpenCap CSV.
        specifications (tuple[MeasurementSpec]): Registered supplementary column
            contracts.

    Returns:
        pandas.DataFrame: Shared finite three-way scoring rows with interpolated OpenCap
            columns.

    Raises:
        ValueError: Required fields or at least three common scored rows are absent.
    """
    mp = pd.read_csv(mediapipe_synced).sort_values("lab_time").copy()
    oc = pd.read_csv(opencap_synced).sort_values("lab_time").copy()
    required_mp = {"time", "lab_time", "right_knee_angle_mediapipe", "left_knee_angle_mediapipe",
                   "right_knee_angle_lab", "left_knee_angle_lab"}
    required_oc = {"lab_time"}
    for spec in specifications:
        required_oc.update(spec.predicted_columns)
    if required_mp - set(mp.columns) or required_oc - set(oc.columns):
        raise ValueError("Supplementary synchronization artifacts lack required comparison columns.")
    # Bound the common target times before interpolation; default numpy
    # endpoint filling must not become outside-range reference values.
    valid = mp["lab_time"].between(oc["lab_time"].min(), oc["lab_time"].max())
    common = mp.loc[valid].copy()
    if len(common) < 3:
        raise ValueError("Fewer than three common scored frames remain for MediaPipe-vs-OpenCap.")
    for spec in specifications:
        for column in spec.predicted_columns:
            common[column] = np.interp(common["lab_time"], oc["lab_time"], oc[column])
    return common.dropna()


def _per_column_metrics(data, predicted_columns, reference_columns):
    """Apply supplementary summaries to registered bilateral column pairs.

    Args:
        data (pandas.DataFrame): Shared or independently scored source/reference values.
        predicted_columns (tuple[str]): Supplementary predicted column names.
        reference_columns (tuple[str]): Laboratory columns paired in the same order.

    Returns:
        dict: Per-column supplementary metrics keyed by normalized side/measurement
            name.
    """
    return {
        predicted.replace("_angle_opencap", ""): _metrics(data[predicted], data[reference])
        for predicted, reference in zip(predicted_columns, reference_columns)
    }


def _plot_three_way(data, leg, output_path, subject, camera, movement):
    """Render laboratory, raw MediaPipe, and supplementary OpenCap on common support.

    Args:
        data (pandas.DataFrame): Common held-out finite knee values.
        leg (str): 'right' or 'left'.
        output_path (str or pathlib.Path): Destination 300-dpi PNG.
        subject (str): Laboratory subject folder, for example subject2.
        camera (str): Laboratory camera folder, for example Cam4.
        movement (str): Trial stem; default reporting uses squats1 only.

    Returns:
        None. Saves and closes the supplementary figure.
    """
    plt.figure(figsize=(12, 6))
    plt.plot(data["time"], data[f"{leg}_knee_angle_lab"], label="Laboratory reference", linewidth=2)
    plt.plot(data["time"], data[f"{leg}_knee_angle_mediapipe"], label="Raw MediaPipe primary output", alpha=0.85)
    plt.plot(data["time"], data[f"{leg}_knee_angle_opencap"], label="OpenCap supplementary output", alpha=0.85)
    plt.xlabel("Video time (seconds; common held-out scoring window)")
    plt.ylabel(KNEE_SPEC.ylabel)
    plt.title(f"{subject} {camera} {movement}: {leg.title()} knee supplementary comparison")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def compare_trial(mot_file, mediapipe_synced_csv, lab_angles_csv, output_dir, subject, camera, movement="squats1"):
    """Create isolated supplementary knee artifacts using the reusable spec contract.

    Create independently synchronized supplementary artifacts for one primary trial.

    Args:
        mot_file (str or pathlib.Path): Source OpenCap MOT.
        mediapipe_synced_csv (str or pathlib.Path): Completed primary held-out knee CSV.
        lab_angles_csv (str or pathlib.Path): Laboratory included-knee-angle table.
        output_dir (str or pathlib.Path): Supplementary destination directory.
        subject (str): Laboratory subject folder, for example subject2.
        camera (str): Laboratory camera folder, for example Cam4.
        movement (str): Trial stem; default reporting uses squats1 only.

    Returns:
        pathlib.Path: Written metrics_opencap.json.

    Raises:
        ValueError: Parsing, independent synchronization, or common-overlap validation
            fails.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    opencap_csv = output_dir / "opencap_knee_angles.csv"
    opencap_input = output_dir / "opencap_included_angles.csv"
    opencap_synced = output_dir / "opencap_synchronized_scoring_angles.csv"
    common_csv = output_dir / "mediapipe_opencap_scoring_angles.csv"
    metrics_path = output_dir / "metrics_opencap.json"

    extract_opencap_knee_angles(mot_file, opencap_csv)
    opencap = pd.read_csv(opencap_csv)
    pd.DataFrame({
        "frame": opencap["frame"], "time": opencap["time"],
        "right_knee_angle": 180.0 - opencap["right_knee_flexion_opencap"],
        "left_knee_angle": 180.0 - opencap["left_knee_flexion_opencap"],
    }).to_csv(opencap_input, index=False)
    _, sync_info = synchronize_knee_angles(opencap_input, lab_angles_csv, opencap_synced)
    synced = pd.read_csv(opencap_synced).rename(columns={
        "time": "opencap_time", "right_knee_angle_mediapipe": "right_knee_angle_opencap",
        "left_knee_angle_mediapipe": "left_knee_angle_opencap",
    })
    synced.to_csv(opencap_synced, index=False)
    common = _build_common_window(mediapipe_synced_csv, opencap_synced)
    common.to_csv(common_csv, index=False)
    payload = {
        "subject": subject, "camera": camera, "movement": movement,
        "system": "OpenCap full pipeline (OpenPose_highAccuracy, 2-cameras, OpenSim IK)",
        "registered_measurements": [KNEE_SPEC.name],
        "angle_conventions": {
            "lab": "included hip-knee-ankle angle; approximately 180 degrees at extension",
            # Historical emitted label retained under the code lock. Active v4
            # MediaPipe knee geometry uses the corresponding same-side hip.
            "mediapipe": "included hip-midpoint-knee-ankle angle; approximately 180 degrees at extension",
            "opencap_mot": "OpenSim flexion-positive degrees; approximately 0 degrees at extension",
            "opencap_conversion": "180 - flexion_positive, applied before synchronization",
        },
        "opencap_synchronization": sync_info,
        "opencap_full_pipeline_vs_lab": _per_column_metrics(
            synced, KNEE_SPEC.predicted_columns, KNEE_SPEC.reference_columns
        ),
        "common_scoring_window": {"frame_count": int(len(common)), "lab_time_range_seconds": [
            float(common.lab_time.min()), float(common.lab_time.max())
        ]},
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for leg in ("right", "left"):
        _plot_three_way(common, leg, output_dir / f"{leg}_knee_opencap_comparison.png", subject, camera, movement)
    return metrics_path


def run_comparisons(movement="squats1", subjects=None, cameras=None, force=False):
    """Run isolated supplementary comparisons for completed primary trials.

    Process completed primary trials with separately recorded supplementary status.

    Args:
        movement (str): Trial stem; default reporting uses squats1 only.
        subjects (Iterable[str] or None): Subject filter; falsey selects the
            available/default cohort.
        cameras (Iterable[str] or None): Camera filter; falsey selects available/default
            cameras.
        force (bool): Recompute existing supplementary reports when True.

    Returns:
        pathlib.Path: Supplementary comparison manifest including failures and preserved
            completions.
    """
    primary_root = PROJECT_ROOT / "outputs" / "lab_validation" / "v4" / movement
    output_root = PROJECT_ROOT / "outputs" / "lab_validation" / "opencap" / movement
    chosen_subjects = set(subjects) if subjects else None
    chosen_cameras = set(cameras) if cameras else None
    records = []
    for metrics in sorted(primary_root.glob("subject*/Cam*/metrics.json")):
        subject, camera = metrics.parent.parent.name, metrics.parent.name
        if (chosen_subjects and subject not in chosen_subjects) or (chosen_cameras and camera not in chosen_cameras):
            continue
        output_dir = output_root / subject / camera
        supplementary_metrics = output_dir / "metrics_opencap.json"
        result = {"subject": subject, "camera": camera}
        if supplementary_metrics.exists() and not force:
            try:
                if "opencap_full_pipeline_vs_lab" in json.loads(supplementary_metrics.read_text(encoding="utf-8")):
                    records.append({**result, "status": "already_complete", "metrics": str(supplementary_metrics)})
                    continue
            except json.JSONDecodeError:
                pass
        mot = (PROJECT_ROOT / "LabValidation_withVideos" / subject / "OpenSimData" / "Video" /
               "OpenPose_highAccuracy" / "2-cameras" / "IK" / f"{movement}.mot")
        try:
            result.update({"status": "complete", "metrics": str(compare_trial(
                mot, metrics.parent / "synchronized_scoring_angles.csv", metrics.parent / "lab_knee_angles.csv",
                output_dir, subject, camera, movement
            ))})
        except Exception as error:
            output_dir.mkdir(parents=True, exist_ok=True)
            result.update({"status": "failed", "error": str(error)})
            supplementary_metrics.write_text(json.dumps(result, indent=2), encoding="utf-8")
        records.append(result)
    manifest = output_root / "opencap_comparison_manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"movement": movement, "records": records}, indent=2), encoding="utf-8")
    return manifest


def main():
    """Parse supplementary filters and print the resulting manifest path.

    Returns:
        None. Runs supplementary comparisons.

    Raises:
        SystemExit: Command-line parsing fails.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--movement", default="squats1")
    parser.add_argument("--subjects", nargs="*")
    parser.add_argument("--cameras", nargs="*")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(run_comparisons(args.movement, args.subjects, args.cameras, args.force))


if __name__ == "__main__":
    main()
