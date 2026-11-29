"""Analyze intrasession smartphone squat repeatability from saved repetitions.

Run from the repository root, for example::

    python -m src.smartphone_experiments.analyze_repeatability \
        --participants participant1 participant2

No laboratory reference, calibration, or video processing is used here.


Pipeline role:
    Reads versioned original-smartphone repetitions and builds separate
    straight-on/45-degree within-subject baseline summaries. Outputs contain
    101-point mean/SD curves, CMC, leave-one-out errors, raw repetition peaks,
    and cohort-scoped peak ICC repeated explicitly in each participant report.
    The CLI writes repeatability.json through the source-preserving writer.

Notes:
    Final study N=21 is distinct from complete-baseline ICC subsets n=20 and
    n=19. ICC rows are participants, not frames or repetitions; each occasion
    is the mean of two accepted peaks from one of three baseline recordings.
    Review-marked complete trials can remain included with explicit provenance.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.smartphone_experiments.analysis_common import (
    BASELINE_GROUPS, DEFAULT_STATISTICAL_ROOT, MEASUREMENTS, METHODS, PHASE_GRID,
    baseline_repetitions,
    cmc, finite_number, icc_a1, leave_one_out_errors, load_participant,
    mean_sd, normalize_repetition, participant_names, peak_value,
    waveform_distribution, write_new_json,
)
from src.smartphone_experiments.resegment_saved_kinematics import DEFAULT_VERSIONED_ROOT
DEFAULT_OUTPUT_ROOT = DEFAULT_STATISTICAL_ROOT


def _distribution_json(distribution: dict) -> dict:
    """Convert NumPy baseline arrays into strict-JSON-ready lists.

    Args:
        distribution (dict): Pointwise mean, SD, and count arrays.

    Returns:
        dict: Lists with non-finite means/SDs converted to None.
    """
    return {
        "mean": [finite_number(value) for value in distribution["mean"]],
        "sd": [finite_number(value) for value in distribution["sd"]],
        "count": [int(value) for value in distribution["count"]],
    }


def summarize_baseline_group(trials: dict[str, dict], group: str) -> dict:
    """Calculate subject-specific baseline waveforms, CMC, and raw peaks.

    Build one participant geometry summary while propagating source flags.

    Args:
        trials (dict[str, dict]): Loaded participant trials and repetition decisions.
        group (str): 'straight_on' or '45_degree'.

    Returns:
        dict: Source counts, review provenance, both phase-method summaries, and raw
            peak statistics.
    """
    source_names = BASELINE_GROUPS[group]
    sources = [{
        "trial": stem,
        "status": trials[stem]["status"],
        "accepted_repetitions": len(trials[stem]["repetitions"]),
        "expected_repetitions": trials[stem]["expected_repetitions"],
        "review_flag": trials[stem]["review_flag"],
        "review_reason": trials[stem]["review_reason"],
    } for stem in source_names]
    repetitions = baseline_repetitions(trials, group)
    review_reasons = [f"{stem}: {trials[stem]['review_reason']}" for stem in source_names
                      if trials[stem]["review_flag"]]
    if len(repetitions) != 6 and not review_reasons:
        review_reasons.append(f"{len(repetitions)} of 6 expected baseline repetitions available")
    methods = {}
    for method in METHODS:
        measurements = {}
        for name, (_, unit, _) in MEASUREMENTS.items():
            waves = [normalize_repetition(rep, name, method) for _, rep in repetitions]
            distribution = waveform_distribution(waves)
            measurements[name] = {
                "unit": unit,
                "baseline_distribution": _distribution_json(distribution),
                "CMC": cmc(waves),
                "leave_one_out_baseline_error": leave_one_out_errors(waves),
                "review_flag": bool(review_reasons),
                "review_reason": "; ".join(review_reasons) if review_reasons else None,
            }
        methods[method] = measurements
    peaks = {}
    for name, (_, unit, _) in MEASUREMENTS.items():
        by_trial = {}
        all_peaks = []
        for stem in source_names:
            values = [peak_value(rep, name) for rep in trials[stem]["repetitions"]]
            by_trial[stem] = {"repetition_peaks": values, "summary": mean_sd(values)}
            all_peaks.extend(values)
        peaks[name] = {
            "unit": unit, "by_trial": by_trial,
            "all_baseline_repetitions": mean_sd(all_peaks),
            "review_flag": bool(review_reasons),
            "review_reason": "; ".join(review_reasons) if review_reasons else None,
        }
    return {
        "baseline_trials": list(source_names),
        "expected_repetitions": 6,
        "available_repetitions": len(repetitions),
        "sources": sources,
        "review_flag": bool(review_reasons),
        "review_reason": "; ".join(review_reasons) if review_reasons else None,
        "waveforms": methods,
        "peaks": peaks,
    }


def cohort_peak_icc(all_trials: dict[str, dict[str, dict]]) -> dict:
    """Use participants as targets and the three baseline trials as occasions.

    Enforce complete baseline occasions separately for each measurement.

    Args:
        all_trials (dict[str, dict[str, dict]]): Participant identifiers mapped to all
            loaded trials.

    Returns:
        dict: Geometry/measurement ICC values, included/excluded names, counts, and
            included-with-review provenance.
    """
    output = {}
    for group, stems in BASELINE_GROUPS.items():
        group_scores = {}
        for measurement, (_, unit, _) in MEASUREMENTS.items():
            participant_rows = []
            included = []
            included_with_review = []
            excluded = {}
            for participant, trials in all_trials.items():
                values = []
                for stem in stems:
                    reps = trials[stem]["repetitions"]
                    peaks = [peak_value(rep, measurement) for rep in reps]
                    # Require both accepted peaks in all three occasions for a complete ICC
                    # row; incomplete participants remain in the study but leave this subset.
                    if len(reps) != 2 or any(value is None for value in peaks):
                        break
                    values.append(float(np.mean(peaks)))
                if len(values) == 3:
                    included.append(participant)
                    participant_rows.append(values)
                    # A complete review-marked baseline is reported as included with review,
                    # not silently excluded or promoted to an unflagged result.
                    if any(trials[stem]["review_flag"] for stem in stems):
                        included_with_review.append(participant)
                else:
                    excluded[participant] = "incomplete baseline trial or unavailable peak"
            value = icc_a1(np.asarray(participant_rows, dtype=float))
            reasons = []
            if len(included) < 3:
                reasons.append("fewer than 3 participants have complete baseline trials")
            elif value is None:
                reasons.append("ICC is undefined for these peak values")
            if included_with_review:
                reasons.append("included baseline trials require researcher review")
            if excluded:
                reasons.append("some participants lack complete baseline peaks")
            group_scores[measurement] = {
                "unit": unit,
                "ICC_A1": value,
                "participant_count": len(included),
                "included_participants": included,
                "included_with_review": included_with_review,
                "excluded_participants": excluded,
                "trial_peak_definition": "mean of two accepted repetition peaks per baseline recording",
                "review_flag": bool(reasons),
                "review_reason": "; ".join(reasons) if reasons else None,
            }
        output[group] = group_scores
    return output


def analyze(input_root: Path, participants: list[str]) -> dict[str, dict]:
    """Create per-participant documents with the cohort ICC clearly scoped.

    Construct participant reports in memory using one consistently scoped cohort.

    Args:
        input_root (pathlib.Path): Segmentation-v3 trial root.
        participants (list[str]): Selected participant identifiers defining this report
            cohort.

    Returns:
        dict[str, dict]: Participant report payloads; this function itself writes no
            files.
    """
    all_trials = {participant: load_participant(input_root, participant)
                  for participant in participants}
    cohort = cohort_peak_icc(all_trials)
    results = {}
    for participant, trials in all_trials.items():
        groups = {group: summarize_baseline_group(trials, group)
                  for group in BASELINE_GROUPS}
        reasons = [f"{group}: {item['review_reason']}" for group, item in groups.items()
                   if item["review_flag"]]
        if any(item["ICC_A1"] is None for scores in cohort.values() for item in scores.values()):
            reasons.append("cohort peak ICC unavailable with the current participant count")
        results[participant] = {
            "schema_version": 1,
            "analysis_type": "intrasession_repeatability",
            "participant": participant,
            "input_root": str(input_root.resolve()),
            "phase_percent": [int(value) for value in PHASE_GRID],
            "primary_normalization": "peak_anchored",
            "sensitivity_normalization": "uniform_time",
            "baseline_groups": groups,
            "cohort_peak_icc": cohort,
            "cohort_icc_scope": "same ICC repeated in each participant file; participants are targets",
            "review_flag": bool(reasons),
            "review_reason": "; ".join(reasons) if reasons else None,
        }
    return results


def main(argv: list[str] | None = None) -> int:
    """Read selected baseline data and preserve or write participant reports.

    Args:
        argv (list[str] or None): CLI options; None uses the process command line.

    Returns:
        int: Zero on successful report publication.

    Raises:
        SystemExit: CLI validation, I/O, or report-writing validation fails.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_VERSIONED_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--participants", nargs="+", metavar="PARTICIPANT")
    args = parser.parse_args(argv)
    try:
        selected = participant_names(args.input_root, args.participants)
        results = analyze(args.input_root, selected)
        for participant, payload in results.items():
            path = args.output_root / participant / "repeatability.json"
            print(f"{participant}: {write_new_json(path, payload)} {path}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
