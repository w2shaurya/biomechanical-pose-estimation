"""Independent weighting, cohort, isolation and saved-artifact QC checks."""
import json
from pathlib import Path
import tempfile

import numpy as np
import pytest

from tools.secondary_analysis import analyze_lab_sync_qc as Q


@pytest.fixture(scope="module")
def bundle():
    return Q.build()


def test_exact_exclusion_set_and_retained_subjects(bundle):
    assert Q.EXCLUDED == frozenset({("subject2", "Cam1"), ("subject2", "Cam3"), ("subject2", "Cam4")})
    rows = bundle["manifest"]["retained_trials"]
    assert len(rows) == 42
    assert not any((r["subject"], r["camera"]) in Q.EXCLUDED for r in rows)
    assert [(r["subject"], r["camera"]) for r in rows if r["subject"] == "subject2"] == [("subject2", "Cam0"), ("subject2", "Cam2")]
    assert bundle["manifest"]["complete_subjects"] == ["subject3", "subject4", "subject5", "subject7", "subject8", "subject9", "subject10", "subject11"]


@pytest.mark.parametrize("scheme,frames,reps,trials,minimum", [(Q.SCHEMES[0], 22202, 125, 40, 471), (Q.SCHEMES[1], 22860, 131, 42, 329)])
def test_exact_denominators(bundle, scheme, frames, reps, trials, minimum):
    d = bundle["manifest"]["denominators"][scheme]
    assert d["trial_count"] == trials
    assert d["matched_repetition_view_pairs"] == reps
    assert d["excluded_lab_bottom_detection_count"] == 2
    for row in d["continuous"].values():
        assert row == dict(total_paired_frames=frames, min_frames_per_trial=minimum, max_frames_per_trial=675)
    assert set(d["joint_peak_repetition_counts"].values()) == {reps}


def test_fitting_candidates_are_distinct_from_overlapping_pairs(bundle):
    rows = bundle["manifest"]["subject2_fitting_support"]
    assert [r["candidate_fit_frame_count"] for r in rows] == [142] * 5
    assert [r["finite_overlapping_fit_pairs"] for r in rows] == [142, 61, 142, 59, 64]
    spans = bundle["manifest"]["inter_camera_offset_spans"]
    assert spans[0]["offset_span_seconds"] == pytest.approx(1.43, abs=1e-12)
    assert [round(r["offset_span_seconds"], 2) for r in spans[1:]] == [.23, .16, .09, .20, .16, .18, .09, .16]


def test_incomplete_subject_is_not_declared_complete():
    rows = [dict(subject="subject2", camera="Cam0"), dict(subject="subject2", camera="Cam2")]
    rows += [dict(subject="subject3", camera=c) for c in Q.CAMERAS]
    assert len(Q.complete(rows)) == 5
    assert {r["subject"] for r in Q.complete(rows)} == {"subject3"}


def test_weighting_has_independent_synthetic_reference(monkeypatch):
    # One subject contributes two extreme views. Equal subject weighting would
    # give 50; camera balancing gives 20; complete-subject pooling gives zero.
    monkeypatch.setattr(Q, "values", lambda t: {"right_knee": {"MAE": t["value"]}})
    rows = [dict(subject="subject2", camera=c, value=100.) for c in ("Cam0", "Cam2")]
    rows += [dict(subject="subject3", camera=c, value=0.) for c in Q.CAMERAS]
    assert Q.pooled(rows, "camera")[0]["MAE"] == 20.
    assert Q.pooled(Q.complete(rows), "subject")[0]["MAE"] == 0.
    assert Q.pooled(rows, "subject")[0]["MAE"] == 50.


def test_real_pooled_values_match_direct_independent_formulas(bundle):
    all_trials = Q.load_trials(); kept = Q.retained(all_trials); full = Q.complete(kept)
    for row in bundle["pooled"]["rows"]:
        m = row["measurement"]
        ts = full if row["cohort"] == Q.SCHEMES[0] else kept
        field = "subject" if row["cohort"] == Q.SCHEMES[0] else "camera"
        groups = {t[field] for t in ts}
        for metric in (k for k in Q.FIELDS if k in row):
            means = [sum(Q.values(t)[m][metric] for t in ts if t[field] == g) / sum(t[field] == g for t in ts) for g in groups]
            assert row[metric] == pytest.approx(sum(means) / len(means), abs=1e-12)
        if row["cohort"] == Q.SCHEMES[0]:
            assert len(row["components"]) == 8
            assert all(c["trial_count"] == 5 and "subject2" not in c["subjects"] for c in row["components"])
        else:
            assert [r["trial_count"] for r in row["components"]] == [9, 8, 9, 8, 8]


def test_nine_subject_camera_statistics_have_zero_unfiltered_delta(bundle):
    for r in bundle["cameras"]["rows"]:
        if r["cohort"] == Q.SCHEMES[1] and r["camera"] in ("Cam0", "Cam2"):
            assert r["n"] == 9
            assert all(abs(v) <= 1e-12 for v in r["delta_vs_unfiltered"].values() if v is not None)


def test_no_subject2_in_eight_subject_camera_or_smoothing_groups(bundle):
    for r in bundle["cameras"]["rows"]:
        if r["cohort"] == Q.SCHEMES[0] or r["camera"] in ("Cam1", "Cam3", "Cam4"):
            assert r["n"] == 8 and "subject2" not in r["subjects"]
    for r in bundle["smoothing"]["camera_summaries"]:
        assert r["n"] == (9 if r["camera"] in ("Cam0", "Cam2") else 8)
        if r["n"] == 8:
            assert "subject2" not in r["subjects"]
    for r in bundle["smoothing"]["trial_scalars"]:
        assert (r["subject"], r["camera"]) not in Q.EXCLUDED
    for r in bundle["smoothing"]["pooled_summaries"]:
        if r["cohort"] == Q.SCHEMES[0]:
            assert r["trial_count"] == 40
            assert all(c["group"] != "subject2" and c["n"] == 5 for c in r["components"])


def test_paired_contrasts_have_correct_subject_sets_and_unchanged_knees(bundle):
    for r in bundle["paired"]["paired_summaries"]:
        assert r["n_total"] == (9 if r["comparison_camera"] == "Cam0" else 8)
        if r["n_total"] == 8:
            assert "subject2" not in r["subjects"]
        if r["comparison_camera"] == "Cam0":
            assert r["median"] == r["unfiltered"]["median"]
            if r["measurement"] in ("left_knee", "right_knee"):
                assert r["n_increased"] == 9
                assert r["median"] == {"left_knee": 45.76826911125479, "right_knee": 47.89399942747798}[r["measurement"]]


def test_phase_and_common_time_subjects_are_filtered_before_aggregation(bundle):
    d = bundle["phase_common"]
    for r in d["phase_subjects"]:
        assert (r["subject"], r["camera"]) not in Q.EXCLUDED
    for r in d["phase_summaries"]:
        assert len(r["subjects"]) == (8 if r["camera"] == "Cam4" else 9)
        if r["camera"] != "Cam4":
            assert all(v == 0 for stats in r["delta_vs_unfiltered"].values() for v in stats.values() if v is not None)
    for r in d["common_time_metrics"]:
        assert (r["subject"], r["camera"]) not in Q.EXCLUDED
        if r["comparison"] != "zero_vs_minus70":
            assert r["subject"] != "subject2"
    for r in d["common_time_rankings"]:
        assert r["n"] == (9 if r["comparison"] == "zero_vs_minus70" else 8)
        if r["comparison"] == "zero_vs_minus70":
            assert all(v == 0 for stats in r["delta_vs_unfiltered"].values() for v in stats.values())


@pytest.mark.parametrize("cohort,trial_under,rep_under,nsub", [(Q.SCHEMES[0], 39, 122, 8), (Q.SCHEMES[1], 41, 128, 9)])
def test_depth_direction_counts_and_overestimation_identities(bundle, cohort, trial_under, rep_under, nsub):
    d = bundle["depth"]
    r = next(r for r in d["summaries"] if (r["cohort"], r["camera"]) == (cohort, "all_views"))
    assert r["trial_direction_counts"]["underestimate"] == trial_under
    assert r["repetition_direction_counts"]["underestimate"] == rep_under
    assert sum(r["mean_signed_bias"] < 0 for r in d["subject_averages"] if r["cohort"] == cohort) == nsub
    trials = [r for r in d["overestimated_trials"] if r["cohort"] == cohort]
    reps = [r for r in d["overestimated_repetitions"] if r["cohort"] == cohort]
    assert [(r["subject"], r["camera"]) for r in trials] == [("subject8", "Cam3")]
    assert [(r["subject"], r["camera"], r["rep"]) for r in reps] == [("subject8", "Cam3", i) for i in (1, 2, 3)]


def test_loo_matches_unfiltered_and_omits_complete_subject_groups(bundle):
    for r in bundle["loo"]["records"]:
        assert len(r["loo"]) == len(r["subjects"])
        assert {x["omitted"] for x in r["loo"]} == set(r["subjects"])
        if r["analysis"] == "Cam2_minus_Cam0":
            for key in ("estimate", "loo", "loo_distribution", "max_absolute_shift", "most_influential_participants"):
                assert r[key] == r["unfiltered"][key]
        else:
            assert len(r["subjects"]) == 8 and "subject2" not in r["subjects"]


def test_saved_smoothing_grid_is_complete_and_requires_no_replay(bundle):
    assert bundle["smoothing"]["memory_only_replayed"] == []
    assert len(bundle["smoothing"]["trial_scalars"]) == 42 * 4 * 10
    assert len(bundle["smoothing"]["pooled_summaries"]) == 2 * 4 * 10
    assert len(bundle["smoothing"]["camera_summaries"]) == 5 * 4 * 10


def test_smoothing_maximum_definitions_are_distinct(bundle):
    d = bundle["smoothing"]["maxima"]
    wave = d["waveform_angular_MAE"]
    peak = d["repetition_peak_MAE"]
    assert wave["full_grid_span"]["full_grid_span"] == pytest.approx(.19613543249932341, abs=1e-12)
    assert wave["max_absolute_delta_from_locked"]["max_absolute_delta_from_locked"] == pytest.approx(.14790638295384362, abs=1e-12)
    r = peak["full_grid_span"]
    assert (r["camera"], r["measurement"], r["n"]) == ("Cam4", "left_knee", 8)
    assert (r["lower_filter"], r["upper_filter"]) == ("savgol_w15_p2", "unsmoothed")
    assert r["full_grid_span"] == pytest.approx(2.7797699897174404, abs=1e-12)
    assert r["max_absolute_delta_from_locked"] == pytest.approx(2.254065536660189, abs=1e-12)


def test_nan_mask_produces_two_isolated_subject2_markers():
    rows = [dict(subject="subject2", camera=c, value=i) for i, c in enumerate(Q.CAMERAS)]
    y = np.asarray(Q.masked_profile(rows, "subject2", "value"))
    assert np.isfinite(y).tolist() == [True, False, True, False, False]
    assert not any(np.isfinite(y[i:i+2]).all() for i in range(4))
    assert Q.subject_label("subject2") == "subject2 (−70°, 0° only)"
    assert Q.view_label("Cam2") == "0°"


def test_strict_json_nulls_nonfinite_and_rejects_absolute_paths():
    payload = json.loads(Q.encoded(dict(x=np.array([np.nan, np.inf, -np.inf, 2.]), n=np.int64(4))))
    assert payload == dict(x=[None, None, None, 2.], n=4)
    with pytest.raises(ValueError):
        json.dumps(dict(x=float("nan")), allow_nan=False)
    for value in (Path(".").resolve(), "C:/private/example", Path("../outside")):
        with pytest.raises(ValueError):
            Q.safe(value)


def test_full_bundle_is_strict_json_and_relative(bundle):
    text = Q.encoded(bundle).decode("utf-8")
    assert not re_absolute(text)
    json.loads(text, parse_constant=lambda token: pytest.fail("Nonstandard token " + token))


def re_absolute(text):
    import re
    return re.search(r"[A-Za-z]:[\\/]", text)


def test_outside_writes_and_overwrites_are_refused():
    with pytest.raises(PermissionError):
        Q.require_owned(Path("src/never_create_this.py"))
    with tempfile.TemporaryDirectory() as directory:
        p = Path(directory) / "artifact.json"
        Q.write_new(p, b"original")
        with pytest.raises(FileExistsError):
            Q.write_new(p, b"replacement")
        assert p.read_bytes() == b"original"


def test_four_figures_are_300_dpi_and_legacy_figure_is_unrequested():
    from PIL import Image
    assert len(Q.FIGURES) == 4
    assert "lab_straight_on_vs_oblique_curves.png" not in Q.FIGURES
    for name in Q.FIGURES:
        with Image.open(Q.ROOT / "figures" / name) as im:
            assert all(abs(v - 300) < .01 for v in im.info["dpi"])
            assert im.width >= 3000 and im.height >= 1400


def test_exact_final_artifact_allowlist():
    assert len(Q.ARTIFACTS) == 19
    assert all(not Path(p).is_absolute() and ".." not in Path(p).parts for p in Q.ARTIFACTS)
    assert sum(p.endswith(".png") for p in Q.ARTIFACTS) == 4


def test_layout_check_ignores_ticks_outside_axis_limits(monkeypatch):
    monkeypatch.setattr(Q, "write_new", lambda path, content: None)
    fig, ax = Q.C.plt.subplots(figsize=(4, 3), layout="constrained")
    ax.plot([0, 1], [10, 60]); ax.set_ylim(5, 70)
    ax.set_yticks([-5, 0, 5, 20, 40, 60, 80])
    ax.set_ylim(5, 70)
    assert Q.save_plot(fig, "memory-only.png")["text_outside_canvas"] == []


def test_layout_check_rejects_a_visible_clipped_label(monkeypatch):
    monkeypatch.setattr(Q, "write_new", lambda path, content: pytest.fail("Clipped figure must not be written"))
    fig = Q.C.plt.figure(figsize=(4, 3))
    fig.text(-.5, .5, "outside canvas")
    try:
        with pytest.raises(AssertionError, match="Text outside figure"):
            Q.save_plot(fig, "memory-only.png")
    finally:
        Q.C.plt.close(fig)


def test_inventory_comparison_detects_changes_additions_and_removals():
    before = {"a": {"sha256": "x"}, "b": {"sha256": "y"}}
    after = {"a": {"sha256": "z"}, "c": {"sha256": "w"}}
    assert Q.compare_inventory(before, after) == dict(added=["c"], removed=["b"], changed=["a"])


def test_numerical_acceptance_checks(bundle):
    assert Q.numerical_checks(bundle)["unchanged_camera_canonical_max_absolute_delta"] <= 1e-12
