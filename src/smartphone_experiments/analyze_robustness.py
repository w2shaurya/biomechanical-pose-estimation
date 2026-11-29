"""Compare smartphone perturbations with matched within-subject baselines.

Errors describe deviation from the participant's own baseline distribution;
they are not MediaPipe-versus-laboratory validity measures. No plots are made.


Pipeline role:
    Reads segmentation-v3 smartphone trials, constructs each participant's two
    independent baseline references, and compares accepted perturbation cycles
    with the appropriate mean curve. Writes robustness.json through the shared
    preservation-aware writer. No laboratory data or new pose inference enters.

Notes:
    MAE/RMSE are means of repetition-level errors, not errors of a pre-averaged
    perturbation curve. Baseline SD bands provide descriptive context. Missing
    recordings, rejected repetitions, and inherited baseline flags remain
    explicit; the locked pipeline does not turn them into zero errors.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.smartphone_experiments.analysis_common import (
    BASELINE_GROUPS, DEFAULT_STATISTICAL_ROOT, MEASUREMENTS, METHODS,
    PERTURBATIONS, PHASE_GRID,
    baseline_repetitions, finite_number, leave_one_out_errors,
    load_participant, mean_sd, normalize_repetition, participant_names,
    waveform_distribution, waveform_error, write_new_json,
)
from src.smartphone_experiments.resegment_saved_kinematics import DEFAULT_VERSIONED_ROOT
DEFAULT_OUTPUT_ROOT = DEFAULT_STATISTICAL_ROOT


def _baseline_reference(trials: dict[str, dict], group: str) -> dict:
    """Keep separate straight-on and 45-degree reference distributions.

    Build geometry-specific means/SDs and leave-one-out error context.

    Args:
        trials (dict[str, dict]): Loaded trials for one participant.
        group (str): 'straight_on' or '45_degree'.

    Returns:
        dict: Source/count/review metadata and reference distributions for both phase
            methods; private arrays support comparisons only.
    """
    repetitions = baseline_repetitions(trials, group)
    reasons = [f"{stem}: {trials[stem]['review_reason']}" for stem in BASELINE_GROUPS[group]
               if trials[stem]["review_flag"]]
    if len(repetitions) != 6 and not reasons:
        reasons.append(f"{len(repetitions)} of 6 expected baseline repetitions available")
    methods = {}
    for method in METHODS:
        measurements = {}
        for name, (_, unit, _) in MEASUREMENTS.items():
            waves = [normalize_repetition(rep, name, method) for _, rep in repetitions]
            distribution = waveform_distribution(waves)
            measurements[name] = {
                "unit": unit,
                "mean": [finite_number(value) for value in distribution["mean"]],
                "sd": [finite_number(value) for value in distribution["sd"]],
                "count": [int(value) for value in distribution["count"]],
                "leave_one_out_baseline_error": leave_one_out_errors(waves),
                "review_flag": bool(reasons),
                "review_reason": "; ".join(reasons) if reasons else None,
                "_distribution": distribution,
            }
        methods[method] = measurements
    return {
        "source_trials": list(BASELINE_GROUPS[group]),
        "expected_repetitions": 6,
        "available_repetitions": len(repetitions),
        "review_flag": bool(reasons),
        "review_reason": "; ".join(reasons) if reasons else None,
        "methods": methods,
    }


def _condition_result(trial: dict, reference: dict) -> dict:
    """Compare each available perturbation rep, then average rep-level errors.

    Propagate perturbation and baseline quality while comparing each repetition.

    Args:
        trial (dict): Loaded perturbation with accepted repetitions and review status.
        reference (dict): Matching geometry reference from _baseline_reference.

    Returns:
        dict: Condition inclusion counts, per-repetition errors, their summaries, and
            review reasons for both phase methods.
    """
    reasons = []
    if trial["review_flag"]:
        reasons.append(trial["review_reason"])
    if reference["review_flag"]:
        reasons.append(f"baseline: {reference['review_reason']}")
    if not trial["repetitions"] and not trial["review_flag"]:
        reasons.append("no accepted perturbation repetitions")
    if reference["available_repetitions"] == 0 and not reference["review_flag"]:
        reasons.append("no baseline repetitions")
    methods = {}
    for method in METHODS:
        measurements = {}
        for name, (_, unit, _) in MEASUREMENTS.items():
            ref_item = reference["methods"][method][name]
            distribution = ref_item["_distribution"]
            rep_errors = []
            for rep in trial["repetitions"]:
                wave = normalize_repetition(rep, name, method)
                error = waveform_error(wave, distribution["mean"], distribution["sd"])
                rep_errors.append({"rep_id": rep["id"], **error})
            unavailable = any(item["MAE"] is None for item in rep_errors)
            band_unavailable = any(item["outside_baseline_sd_fraction"] is None
                                   for item in rep_errors)
            measurement_reasons = list(reasons)
            if unavailable and rep_errors:
                measurement_reasons.append("fewer than 80 matched valid phase points")
            if band_unavailable and rep_errors:
                measurement_reasons.append("baseline SD band lacks 80 valid phase points")
            measurements[name] = {
                "unit": unit,
                "by_repetition": rep_errors,
                # Give each available repetition one contribution after its own matched-
                # phase comparison; do not weight faster/longer recordings by frame count.
                "MAE": mean_sd([item["MAE"] for item in rep_errors]),
                "RMSE": mean_sd([item["RMSE"] for item in rep_errors]),
                "outside_baseline_sd_fraction": mean_sd([
                    item["outside_baseline_sd_fraction"] for item in rep_errors
                ]),
                "baseline_leave_one_out_error": ref_item["leave_one_out_baseline_error"],
                "review_flag": bool(measurement_reasons),
                "review_reason": "; ".join(measurement_reasons) if measurement_reasons else None,
            }
        methods[method] = measurements
    return {
        "baseline_group": trial["baseline_group"],
        "status": trial["status"],
        "accepted_repetitions": len(trial["repetitions"]),
        "expected_repetitions": trial["expected_repetitions"],
        "baseline_repetitions": reference["available_repetitions"],
        "review_flag": bool(reasons),
        "review_reason": "; ".join(reasons) if reasons else None,
        "methods": methods,
    }


def analyze_participant(input_root: Path, participant: str) -> dict:
    """Construct one complete robustness report without writing files.

    Args:
        input_root (pathlib.Path): Segmentation-v3 trial root.
        participant (str): Participant identifier whose baseline and perturbations are
            loaded.

    Returns:
        dict: JSON-ready report with reference curves, seven conditions, and propagated
            review provenance.
    """
    trials = load_participant(input_root, participant)
    # Brightness/clothing/height use straight-on baselines; distance uses
    # the separate 45-degree reference at its own fixed camera height.
    references = {group: _baseline_reference(trials, group) for group in BASELINE_GROUPS}
    conditions = {stem: _condition_result(trials[stem], references[trials[stem]["baseline_group"]])
                  for stem in PERTURBATIONS}
    # Private NumPy arrays are used only during comparison, never serialized.
    for reference in references.values():
        for method in METHODS:
            for item in reference["methods"][method].values():
                item.pop("_distribution")
    reasons = [f"{stem}: {item['review_reason']}" for stem, item in conditions.items()
               if item["review_flag"]]
    return {
        "schema_version": 1,
        "analysis_type": "environmental_robustness",
        "participant": participant,
        "input_root": str(input_root.resolve()),
        "phase_percent": [int(value) for value in PHASE_GRID],
        "primary_normalization": "peak_anchored",
        "sensitivity_normalization": "uniform_time",
        "reference_definition": "within-subject baseline mean; SD is descriptive, not a pass/fail limit",
        "aggregation": "condition MAE and RMSE are means of available repetition-level errors",
        "baseline_references": references,
        "conditions": conditions,
        "review_flag": bool(reasons),
        "review_reason": "; ".join(reasons) if reasons else None,
    }


def main(argv: list[str] | None = None) -> int:
    """Publish reports only when destinations are new or byte-identical.

    Args:
        argv (list[str] or None): CLI options; None reads process arguments.

    Returns:
        int: Zero when all selected participant reports are handled.

    Raises:
        SystemExit: Argument validation, input discovery, or guarded output writing
            fails.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_VERSIONED_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--participants", nargs="+", metavar="PARTICIPANT")
    args = parser.parse_args(argv)
    try:
        selected = participant_names(args.input_root, args.participants)
        for participant in selected:
            payload = analyze_participant(args.input_root, participant)
            path = args.output_root / participant / "robustness.json"
            print(f"{participant}: {write_new_json(path, payload)} {path}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
