"""Re-segment saved smartphone trajectories without repeating video extraction.

Versioned outputs contain the analysis-ready trajectory, repetition decisions,
and metadata. Existing extraction folders remain untouched.


Pipeline role:
    Derivation-only bridge from original extracted full-frame trajectories to
    segmentation-v3 trial folders. Reads saved kinematics and metadata, calls
    the locked smartphone segmenter, and writes full/accepted tables plus JSON
    decisions and provenance. It does not rerun MediaPipe or modify source CSVs.

Notes:
    A pre-existing destination is an error. Earlier segmentation versions stay
    preserved; short-anchor review status propagates into the new metadata.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.smartphone_experiments.run_smartphone_extraction import (
    DEFAULT_OUTPUT_ROOT,
    SEGMENTATION,
    SEGMENTATION_VERSION,
    parse_condition,
    segment_repetitions,
)


DEFAULT_VERSIONED_ROOT = DEFAULT_OUTPUT_ROOT / f"segmentation_v{SEGMENTATION_VERSION}"


def resegment_trial(source: Path, destination: Path) -> dict:
    """Write one new versioned trial; never replace an existing destination.

    Apply locked segmentation to a saved trajectory in a new destination.

    Args:
        source (pathlib.Path): Original participant/trial folder containing kinematics
            and metadata.
        destination (pathlib.Path): Absent versioned trial directory to create.

    Returns:
        dict: Trial identity, accepted-repetition count, and review reasons.

    Raises:
        FileExistsError: Destination already exists.
        FileNotFoundError: Saved trajectory or metadata is absent.
        ValueError: Trial identity, condition, or trajectory validation fails.
    """
    # Versioned derivation must never overwrite an earlier repetition decision;
    # retain both source provenance and the original trajectories.
    if destination.exists():
        raise FileExistsError(f"Versioned output already exists: {destination}")
    metadata_path = source / "metadata.json"
    trajectory_path = source / "kinematics.csv"
    if not metadata_path.is_file() or not trajectory_path.is_file():
        raise FileNotFoundError(f"Missing saved kinematics or metadata in {source}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("participant") != source.parent.name:
        raise ValueError(f"Participant metadata mismatch in {source}")
    if parse_condition(source.name) is None:
        raise ValueError(f"Unknown trial condition: {source}")
    trajectory = pd.read_csv(trajectory_path)
    corrected, repetitions = segment_repetitions(trajectory)
    metadata.update({
        "accepted_repetitions": repetitions["accepted_repetitions"],
        "review_required": repetitions["review_required"],
        "review_reasons": repetitions["review_reasons"],
        "source_segmentation_version": metadata.get("segmentation_version"),
        "segmentation_version": SEGMENTATION_VERSION,
        "segmentation_settings": SEGMENTATION,
        "resegmented_from": str(source.resolve()),
    })
    destination.mkdir(parents=True, exist_ok=False)
    corrected.to_csv(destination / "kinematics.csv", index=False)
    corrected.loc[corrected["in_repetition"]].to_csv(
        destination / "repetition_kinematics.csv", index=False
    )
    for name, payload in (("repetitions.json", repetitions), ("metadata.json", metadata)):
        (destination / name).write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return {
        "trial": source.name,
        "accepted_repetitions": repetitions["accepted_repetitions"],
        "review_required": repetitions["review_required"],
        "review_reasons": repetitions["review_reasons"],
    }


def main(argv: list[str] | None = None) -> int:
    """Route selected saved participants into a separate versioned output tree.

    Args:
        argv (list[str] or None): CLI arguments; None reads the process command line.

    Returns:
        int: Zero after all selected trials are written.

    Raises:
        SystemExit: Roots overlap or requested participants are unavailable.
        OSError: A trial cannot be read or its destination safely created.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_VERSIONED_ROOT)
    parser.add_argument("--participants", nargs="+", metavar="PARTICIPANT")
    args = parser.parse_args(argv)
    if args.output_root.resolve() == args.input_root.resolve():
        parser.error("Output root must differ from input root")
    available = {
        path.name: path for path in args.input_root.glob("participant*") if path.is_dir()
    }
    selected = args.participants or sorted(available)
    missing = sorted(set(selected) - set(available))
    if missing:
        parser.error(f"Missing participant folders: {', '.join(missing)}")
    if not selected:
        parser.error(f"No participant folders in {args.input_root}")
    for participant in selected:
        for source in sorted(available[participant].iterdir()):
            if not source.is_dir() or parse_condition(source.name) is None:
                continue
            destination = args.output_root / participant / source.name
            outcome = resegment_trial(source, destination)
            print(f"{participant}/{source.name}: {outcome['accepted_repetitions']} accepted"
                  + (" (review required)" if outcome["review_required"] else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
