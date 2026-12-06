"""Numerical-only unittest verification for the staged laboratory timing audit.

Run after ``analyze_lab_timing.py --stage prepare`` using the existing Python::

    .venv/Scripts/python.exe -B tools/secondary_analysis/test_lab_timing.py

Set TIMING_OUTPUT_DIR to a fresh reproduction's numerical directory when needed.
Every mandatory test reads saved JSON/CSV data or constructs synthetic numerical
cases from those records. No mandatory test opens a TRC, MOT, AVI or image, and
preflight runs NumericalTimingTests and BoundaryRuleTests; the full suite also
requires the finalized v3 handoff. Historical diagnostics are optional local-only
provenance and are never inputs to the mandatory numerical tests. An isolated optional
video class skips cleanly on public clones without local acquisition videos.
TIMING_DISABLE_VIDEO_TESTS=1 also exercises that public-clone test path locally.
"""
from __future__ import annotations

import copy
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools/secondary_analysis/analyze_lab_timing.py"
IMPORT = importlib.util.spec_from_file_location("lab_timing", SCRIPT)
T = importlib.util.module_from_spec(IMPORT)
IMPORT.loader.exec_module(T)
OUTPUT = T.resolve_output_dir(os.environ.get("TIMING_OUTPUT_DIR", "outputs/validation_extensions/timing/v3"))


class NumericalTimingTests(unittest.TestCase):
    """Check the protocol, saved benchmark and downstream gates without videos.

    Attributes:
        spec (dict): Immutable saved protocol.
        originals (list[dict]): All 45 original timing manifests.
        frozen (list[dict]): Exact 42-pair benchmark manifest.
        fixtures (dict): Redistributable fitting inputs and laboratory heights.
    """

    @classmethod
    def setUpClass(cls):
        """Load only saved numerical inputs and select an owned temporary directory.

        Returns:
            None: Initializes shared read-only fixtures.
        """
        cls.spec = T.read_json(OUTPUT / "protocol.json")
        cls.originals = T.read_json(OUTPUT / "original_45_manifest.json")["records"]
        cls.frozen_document = T.read_json(OUTPUT / "frozen_42_manifest.json")
        cls.frozen = cls.frozen_document["records"]
        cls.fixtures = T.read_json(OUTPUT / "numerical_fixtures.json")
        cls.directory = T.configure_runtime(cls.spec)

    def same(self, actual, expected):
        """Compare exact saved values with the prespecified absolute tolerance.

        Args:
            actual (array-like): Reconstructed numerical values.
            expected (array-like): Independently loaded saved reference.

        Returns:
            None: Asserts absolute error at most 1e-12 with no relative tolerance.
        """
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, equal_nan=True)

    def synthetic_fit(self):
        """Build an independent synthetic channel with a known 0.2-second delay.

        Returns:
            tuple[dict, dict, dict]: Video fit, laboratory source and test protocol.
        """
        time = np.arange(100) / 60
        lab_time = np.arange(400) / 60
        wave = lambda x: np.sin(3.1 * x) + 0.3 * np.sin(7.7 * x)
        fit = dict(frame=list(range(100)), time=time.tolist(), height=wave(time + 0.2).tolist())
        lab = dict(time=lab_time.tolist(), height=wave(lab_time).tolist())
        spec = dict(self.spec, candidate_offsets_seconds=[-0.2, 0.0, 0.2, 0.4])
        return fit, lab, spec

    def synthetic_audit(self):
        """Build full two-cycle Tier 1 fixtures independently of real audit outcomes.

        Returns:
            list[dict]: Forty-five explicitly reviewed synthetic numerical pair records.
        """
        matches=[dict(unique_match=True,video_cycle_id=i,nearest_or_matched=dict(lab_cycle_id=i,
            bottom_residual_seconds=0.02,strict_0_10s_precision=True)) for i in (1,2)]
        return [dict(subject=r['subject'],camera=r['camera'],verified=True,cycle_identity_verified=True,
            independent_offset_seconds=0.02,independent_correlation=0.95,
            fixed_support_overlap_count=112,fitting_total=112,lab_cycle_ids=[1,2],matches=copy.deepcopy(matches),
            strict_0_10s_precision=True,quantitative_pair_verified=True,quantitative_reasons=[],
            visual_review_status='pass',verification_reasons=[],review_required_lab_cycle_ids=[1,2],
            all_five_visual_reviews_pass=True,
            visual_cycle_reviews=[dict(lab_cycle_id=i,status='pass',notes='synthetic fixture') for i in (1,2)])
            for r in self.originals]

    def test_protocol_preserves_ordinal_split_and_original_grid(self):
        """Require the original split and the exact unrounded 401-point grid."""
        self.assertEqual(self.spec["fit_fraction"], 0.30)
        self.same(self.spec["candidate_offsets_seconds"], np.arange(-2, 2.001, 0.01))
        self.assertEqual(len(self.spec["candidate_offsets_seconds"]), 401)
        self.assertIn("ceil", self.spec["fit_definition"])
        self.assertIn("strictly greater", self.spec["scoring_definition"])

    def test_protocol_locks_independent_channels_and_stage_stop(self):
        """Exclude outcome optimization and preserve the explicit pilot stopping point."""
        self.assertIn("TRC", self.spec["independent_lab_channel"])
        self.assertIn("unsmoothed", self.spec["independent_lab_channel"])
        self.assertIn("midpoint_hip_y_px", self.spec["independent_video_channel"])
        self.assertEqual(self.spec["protocol_id"], "protocol_v3")
        self.assertEqual(self.spec["authorized_stages"], ["prepare", "pilot", "audit", "finalize"])
        self.assertTrue(self.spec["visual_review_required"])

    def test_protocol_event_rules_distinguish_points_from_intervals(self):
        """Keep strict bottom points and interval-based upright residuals distinct."""
        self.assertEqual(self.spec["maximum_bottom_residual_seconds"], 0.25)
        self.assertEqual(self.spec["strict_bottom_residual_seconds"], 0.10)
        self.assertEqual(self.spec["maximum_upright_interval_gap_seconds"], 0.10)
        self.assertIn("point-to-point", self.spec["bottom_residual_rule"])
        self.assertIn("never raw argmax", self.spec["upright_residual_rule"])

    def test_prepare_checksums_are_intact(self):
        """Verify all immutable prepare documents against their saved receipt."""
        T.verify_receipt(OUTPUT, "prepare")

    def test_all_45_inputs_and_frozen_42_exclusions(self):
        """Check cohort identities and the three prespecified Subject 2 exclusions."""
        self.assertEqual(len(self.originals), 45)
        self.assertEqual(len(self.fixtures["fitting_inputs"]), 45)
        self.assertEqual(len(self.frozen), 42)
        original_keys = {(r["subject"], r["camera"]) for r in self.originals}
        frozen_keys = {(r["subject"], r["camera"]) for r in self.frozen}
        self.assertEqual(original_keys - frozen_keys, {("subject2", c) for c in ("Cam1", "Cam3", "Cam4")})
        inventory = T.read_json(OUTPUT / "input_manifest.json")
        self.assertEqual(inventory["pair_count"], 45)
        self.assertEqual(len(inventory["pairs"]), 45)

    def test_frozen_saved_offset_and_boundary_parity(self):
        """Independently load every retained synchronization file at 1e-12 tolerance."""
        for row in self.frozen:
            sync = T.read_json(ROOT / row["sources"]["synchronization.json"])
            self.same(row["saved_offset_seconds"], sync["best_offset_seconds"])
            self.same(row["applied_offset_seconds"], sync["best_offset_seconds"])
            self.same(row["fitting_boundary_seconds"], sync["fit_time_range_seconds"][-1])
            self.same(row["fitting_time_range_seconds"], sync["fit_time_range_seconds"])
            self.same(row["scored_video_time_range_seconds"], sync["score_time_range_seconds"])

    def test_frozen_scoring_anchor_parity(self):
        """Copy every saved depth upright anchor exactly, without audit-plateau reuse."""
        total = 0
        for row in self.frozen:
            saved = T.read_json(ROOT / row["sources"]["metrics.json"])
            repetitions = saved["primary_raw_mediapipe_vs_lab"]["squat_depth"]["repetitions"]
            self.assertEqual(row["scoring_depth_repetitions"], repetitions)
            self.same([r["video_time"] for r in row["upright_anchors"]], [r["baseline_time_seconds"] for r in repetitions])
            self.same([r["lab_time"] for r in row["upright_anchors"]], [r["baseline_lab_time_seconds"] for r in repetitions])
            total += len(repetitions)
        self.assertEqual(total, 131)

    def test_fitting_ids_and_saved_channel_parity(self):
        """Rebuild original and interior IDs independently from saved numerical CSVs."""
        for row, fixture in zip(self.originals,self.fixtures['fitting_inputs']):
            knee=pd.read_csv(ROOT/row['sources']['mediapipe_knee_angles.csv']).sort_values('time')
            valid=knee.dropna(subset=['time','right_knee_angle']);selected=valid.iloc[:int(np.ceil(.30*len(valid)))];interior=selected[selected.time>=.5]
            self.assertEqual(row['fitting_frame_ids'],selected.frame.astype(int).tolist())
            self.assertEqual(fixture['original_frame_ids'],row['fitting_frame_ids'])
            self.assertEqual(fixture['frame'],interior.frame.astype(int).tolist());self.same(fixture['time'],interior.time)
            bio=pd.read_csv(ROOT/row['sources']['mediapipe_biomechanical_angles.csv'])
            height=interior[['frame']].merge(bio[['frame','midpoint_hip_y_px']],validate='one_to_one')
            self.same(fixture['height'],-height.midpoint_hip_y_px)
            self.assertTrue(set(fixture['frame']).isdisjoint(row['scored_frame_ids']))

    def test_original_overlap_counts_are_independently_reproduced(self):
        """Reproduce original partial overlaps without substituting interior samples."""
        for row in self.originals:
            mp=pd.read_csv(ROOT/row['sources']['mediapipe_knee_angles.csv']).sort_values('time')
            fit=mp[mp.frame.isin(row['fitting_frame_ids'])]
            lab=pd.read_csv(ROOT/row['sources']['lab_knee_angles.csv']).dropna(subset=['time','right_knee_angle'])
            shifted=fit.time.to_numpy()+row['saved_offset_seconds']
            self.assertEqual(row['original_fitting_overlap_count'],int(((shifted>=lab.time.min())&(shifted<=lab.time.max())).sum()))
        self.assertEqual([r['original_fitting_overlap_count'] for r in self.originals if r['subject']=='subject2'],[142,61,142,59,64])

    def test_shared_lab_height_matches_saved_numerical_source(self):
        """Replay the independent laboratory channel without opening any raw TRC."""
        for subject, source in self.fixtures["lab_sources"].items():
            for camera in T.CAMERAS:
                lab = pd.read_csv(T.SAVED_ROOT / subject / camera / "lab_mot_biomechanical.csv")
                self.same(T.bounded_interpolate(lab.time, source["time"], source["height"]), lab.lab_hip_midpoint_y_m)

    def test_fixed_support_never_shrinks_and_recovers_known_offset(self):
        """Reject partial coverage instead of optimizing a different fitting subset."""
        fit, lab, spec = self.synthetic_fit()
        result = T.fit_fixed_support(fit, lab, spec)
        self.assertEqual(result["independent_offset_seconds"], 0.2)
        self.assertEqual(result["support_frame_ids"], fit["frame"])
        for row in result["candidates"]:
            if row["admissible"]:
                self.assertEqual(row["finite_overlap_count"], len(fit["frame"]))
        self.assertFalse(result["candidates"][0]["admissible"])

    def test_heldout_values_cannot_change_the_fitted_offset(self):
        """The fitting API accepts only the immutable fitting channel, not scores."""
        fit, lab, spec = self.synthetic_fit()
        result = T.fit_fixed_support(fit, lab, spec)
        # All candidate fitting queries end before 3 s. Changing later laboratory
        # observations must therefore leave both the profile and selection intact.
        heldout = np.asarray(lab["height"])
        heldout[np.asarray(lab["time"]) > 3] = -1e9
        lab["height"] = heldout.tolist()
        self.assertEqual(result, T.fit_fixed_support(fit, lab, spec))

    def test_missing_fit_values_invalidate_all_offsets(self):
        """A missing original fitting row cannot be dropped to rescue correlation."""
        fit, lab, spec = self.synthetic_fit()
        fit["height"][10] = None
        result = T.fit_fixed_support(fit, lab, spec)
        self.assertIsNone(result["independent_offset_seconds"])
        self.assertFalse(any(r["admissible"] for r in result["candidates"]))

    def test_minimum_sample_count_and_span(self):
        """Apply both support minima before considering any fitting candidate."""
        fit, lab, spec = self.synthetic_fit()
        for key in ("frame", "time", "height"):
            fit[key] = fit[key][:59]
        self.assertIsNone(T.fit_fixed_support(fit, lab, spec)["independent_offset_seconds"])
        fit, lab, spec = self.synthetic_fit()
        fit["time"] = (np.arange(100) / 200).tolist()
        self.assertIsNone(T.fit_fixed_support(fit, lab, spec)["independent_offset_seconds"])

    def test_interpolation_preserves_nan_and_timestamp_gaps(self):
        """Never bridge a failed frame or a missing timestamp interval."""
        self.same(T.bounded_interpolate([0, 0.5, 1, 1.5, 2, 3], [0, 1, 2, 3], [0, 1, np.nan, 3]),
                  [0, 0.5, 1, np.nan, np.nan, np.nan])
        self.same(T.bounded_interpolate([-1, 0.5, 2, 4.5, 6], [0, 1, 4, 5], [0, 1, 4, 5]),
                  [np.nan, 0.5, np.nan, 4.5, np.nan])

    def test_interval_distance_overlap_and_boundary_separation(self):
        """Measure interval boundaries and keep the 0.10-second limit strict."""
        self.assertEqual(T.interval_distance([1, 2], [1.5, 2.5]), 0)
        self.same(T.interval_distance([1, 2], [2.08, 3]), 0.08)
        self.same(T.interval_distance([1, 2], [2, 3], offset=-0.2), 0.2)
        with self.assertRaises(ValueError):
            T.interval_distance([2, 1], [1, 2])

    def test_flat_pause_argmax_jitter_does_not_change_interval_match(self):
        """Maxima at different positions inside a pause have the same residual."""
        time = np.arange(801) / 100
        first = np.minimum(0.9, np.cos(np.pi * time))
        second = first.copy()
        first[187] += 1e-6
        second[213] += 1e-6
        self.assertGreater(abs(time[np.argmax(first)] - time[np.argmax(second)]), 0.10)
        a = next(e for e in T.timing_events(time, first, self.spec) if e["bottom_time"] == 3)
        b = next(e for e in T.timing_events(time, second, self.spec) if e["bottom_time"] == 3)
        self.same(a["upright_interval"], b["upright_interval"])
        self.assertEqual(T.interval_distance(a["upright_interval"], b["upright_interval"]), 0)

    def test_event_detector_does_not_bridge_missing_frames(self):
        """Local event intervals stay within finite segments without endpoint rescue."""
        time = np.arange(600) / 60
        height = np.cos(2 * np.pi * time / 2)
        height[240:250] = np.nan
        events = T.timing_events(time, height, self.spec)
        self.assertGreaterEqual(len(events), 3)
        for event in events:
            for name in ("upright_interval", "following_upright_interval"):
                interval = event[name]
                if interval:
                    self.assertFalse(interval[0] < time[240] and interval[1] > time[249])

    def test_bottom_residual_is_strictly_point_to_point(self):
        """A 0.101-second bottom passes identity but fails descriptive strict precision."""
        lab=[dict(cycle_id=i+1,bottom_time=i*2+1.,upright_interval=[i*2+.2,i*2+.5],following_upright_interval=[i*2+1.5,i*2+1.8]) for i in range(2)]
        video=copy.deepcopy(lab)
        for e in video:e['bottom_time']+=.101
        result=T.match_cycles(video,lab,0,[0,5],self.spec)
        self.assertTrue(result['cycle_identity_verified']);self.assertFalse(result['strict_0_10s_precision'])
        self.assertTrue(all(m['nearest_or_matched']['bottom_residual_seconds']>.10 for m in result['matches']))
        for e in video:e['bottom_time']+=.15
        self.assertFalse(T.match_cycles(video,lab,0,[0,5],self.spec)['cycle_identity_verified'])

    def test_ambiguous_and_missing_cycles_fail(self):
        """Duplicate possible lab identities or absent cycles must remain unverified."""
        base = dict(cycle_id=1, bottom_time=1.0, upright_interval=[0.2, 0.5], following_upright_interval=[1.5, 1.8], complete=True)
        duplicate = dict(base, cycle_id=2)
        result = T.match_cycles([base], [base, duplicate], 0, [0, 3], self.spec)
        self.assertFalse(result["cycle_identity_verified"])
        self.assertEqual(result["matches"][0]["candidate_match_count"], 2)

    def test_handoff_schema_complete_fixture(self):
        """Build the ready downstream contract from numerical fixtures alone."""
        result = T.build_handoff(self.spec, self.frozen, self.synthetic_audit(), self.originals, "fixture_sha256")
        required = {"schema_version", "protocol", "protocol_sha256", "frozen_42_manifest", "audit_45",
                    "all_three_subject2_views_verified", "all_45_pairs_cycle_identity_verified", "corrected_45_manifest",
                    "blocking_reasons", "downstream_ready", "rescore_status"}
        self.assertTrue(required.issubset(result))
        self.assertTrue(result["downstream_ready"])
        self.assertTrue(result["all_three_subject2_views_verified"])
        self.assertEqual(result["rescore_status"], "completed")
        manifest_keys = {"subject", "participant", "camera", "view_angle_degrees", "saved_offset_seconds",
                         "applied_offset_seconds", "fitting_boundary_seconds", "fitting_frame_ids", "scored_frame_ids",
                         "scored_frame_range", "scored_video_time_range_seconds", "scored_lab_time_range_seconds", "upright_anchors"}
        for row in result["frozen_42_manifest"] + result["corrected_45_manifest"]:
            self.assertTrue(manifest_keys.issubset(row))

    def test_handoff_blocked_subject2_fixture(self):
        """Withhold corrected results if one excluded Subject 2 view is unverified."""
        rows = self.synthetic_audit()
        rows[1]["verified"] = False
        rows[1]["cycle_identity_verified"] = False
        rows[1]["verification_reasons"] = ["synthetic_failed_cycle_identity"]
        result = T.build_handoff(self.spec, self.frozen, rows)
        self.assertFalse(result["all_three_subject2_views_verified"])
        self.assertFalse(result["downstream_ready"])
        self.assertIsNone(result["corrected_45_manifest"])
        self.assertTrue(result["blocking_reasons"])
        with self.assertRaises(ValueError):
            T.build_handoff(self.spec, self.frozen, rows, self.originals)

    def test_handoff_any_other_pair_failure_also_blocks(self):
        """Subject 2 passing is insufficient when another audited pair fails."""
        rows = self.synthetic_audit()
        rows[-1]["verified"] = False
        rows[-1]["cycle_identity_verified"] = False
        result = T.build_handoff(self.spec, self.frozen, rows)
        self.assertTrue(result["all_three_subject2_views_verified"])
        self.assertFalse(result["all_45_pairs_cycle_identity_verified"])
        self.assertFalse(result["downstream_ready"])

    def test_handoff_incomplete_denominators_refused(self):
        """Do not issue a full-cohort handoff from pilot or partial audit records."""
        with self.assertRaises(ValueError):
            T.build_handoff(self.spec, self.frozen, self.synthetic_audit()[:5])
        with self.assertRaises(ValueError):
            T.build_handoff(self.spec, self.frozen[:40], self.synthetic_audit())
        invalid = copy.deepcopy(self.frozen)
        del invalid[0]["upright_anchors"]
        with self.assertRaises(ValueError):
            T.build_handoff(self.spec, invalid, self.synthetic_audit())

    def test_handoff_claimed_pass_cannot_bypass_quantitative_gates(self):
        """Explicit pass booleans cannot override a failed independent measurement."""
        rows = self.synthetic_audit()
        rows[1]["independent_correlation"] = 0.79
        with self.assertRaises(ValueError):
            T.build_handoff(self.spec, self.frozen, rows, self.originals)

    def test_five_view_gate_checks_span_and_common_cycle_ids(self):
        """Require five independently verified views and common laboratory identities."""
        rows = self.synthetic_audit()[:5]
        self.assertTrue(T.subject_checks(rows, self.spec)["all_five_same_cycles_verified"])
        rows[1]["independent_offset_seconds"] = 0.23
        self.assertFalse(T.subject_checks(rows, self.spec)["all_five_same_cycles_verified"])
        rows[1]["independent_offset_seconds"] = 0.02
        rows[1]["lab_cycle_ids"] = [7, 8]
        self.assertFalse(T.subject_checks(rows, self.spec)["all_five_same_cycles_verified"])

    def test_overwrite_refusal_preserves_existing_bytes(self):
        """Exclusive creation refuses collisions without replacing any artifact."""
        with tempfile.TemporaryDirectory(dir=self.directory / "runtime") as name:
            target = Path(name) / "collision.json"
            self.assertTrue(target.resolve().is_relative_to(T.DIAGNOSTIC_ROOT.resolve()))
            T.write_new(target, b"original\n")
            with self.assertRaises(FileExistsError):
                T.write_new(target, b"replacement\n")
            self.assertEqual(target.read_bytes(), b"original\n")

    def test_prepare_collision_does_not_change_completed_bytes(self):
        """Prepare refuses a completed destination before creating any new artifact."""
        before = {p.name: T.digest(p) for p in OUTPUT.iterdir() if p.is_file()}
        with self.assertRaises(FileExistsError):
            T.prepare(OUTPUT, "must_not_be_created")
        self.assertEqual(before, {p.name: T.digest(p) for p in OUTPUT.iterdir() if p.is_file()})

    def test_paths_are_root_relative_and_escapes_refused(self):
        """Resolve CLI destinations independently of cwd and reject escaping paths."""
        self.assertEqual(T.resolve_output_dir("outputs/validation_extensions/timing/v3/reproduction"),
                         T.NUMERICAL_ROOT / "reproduction")
        for path in ("outputs/publication_figures", "../escape", "outputs/validation_extensions/timing/../../elsewhere"):
            with self.assertRaises(ValueError):
                T.resolve_output_dir(path)
        with self.assertRaises(ValueError):
            T.write_new(ROOT / "unauthorized_timing_test.json", b"x")

    def test_cli_help_works_from_another_working_directory(self):
        """The tools-level module locates the repository with parents[2]."""
        result = subprocess.run([sys.executable, "-B", str(SCRIPT), "--help"], cwd=ROOT / "tools/secondary_analysis",
                                capture_output=True, text=True, check=True)
        self.assertIn("--output-dir", result.stdout)
        self.assertIn("--stage", result.stdout)

    def test_output_hygiene_contains_only_numerical_files(self):
        """No decoded frames, images, plots or videos may appear under timing outputs."""
        for path in OUTPUT.rglob("*"):
            if path.is_file():
                self.assertIn(path.suffix.lower(), {".json", ".csv", ".sha256"})

    def test_frozen_rescore_anchor_and_raw_metric_parity(self):
        """Replay all 42 original offsets using saved CSVs and the locked pure helpers."""
        for original in self.frozen:
            manifest, primary = T.rescore(original, original["saved_offset_seconds"])
            saved = T.read_json(ROOT / original["sources"]["metrics.json"])["primary_raw_mediapipe_vs_lab"]
            self.assertEqual(manifest["scored_frame_ids"], original["scored_frame_ids"])
            self.same([a["video_time"] for a in manifest["upright_anchors"]], [a["video_time"] for a in original["upright_anchors"]])
            for measurement in T.MEASURES:
                for field, value in primary[measurement].items():
                    if value is None:
                        self.assertIsNone(saved[measurement][field])
                    elif isinstance(value, (int, float)):
                        self.same(value, saved[measurement][field])

    def test_camera_balanced_and_paired_summary_parity(self):
        """Keep benchmark camera weighting and all 24 paired summaries unchanged."""
        records = [dict(subject=r["subject"], camera=r["camera"],
                        primary=T.read_json(ROOT / r["sources"]["metrics.json"])["primary_raw_mediapipe_vs_lab"])
                   for r in self.frozen]
        summary = T.cohort_summaries(records)
        saved = T.read_json(T.QC_ROOT / "lab_agreement_pooled_qc.json")["rows"]
        pairs = T.read_json(T.QC_ROOT / "paired_camera_errors_qc.json")["paired_summaries"]
        for row in summary["camera_balanced"]:
            expected = next(r for r in saved if r["cohort"] == "camera_balanced_42" and r["measurement"] == row["measurement"])
            for field in ("MAE", "RMSE", "correlation", "ICC", "nRMSE_percent"):
                self.same(row[field], expected[field])
        self.assertEqual(len(summary["paired_summaries"]), 24)
        for row in summary["paired_summaries"]:
            expected = next(r for r in pairs if r["measurement"] == row["measurement"] and r["comparison_camera"] == row["comparison_camera"])
            self.assertEqual(row["n"], expected["n"])
            for field in ("mean", "median", "q25", "q75", "iqr"):
                self.same(row[field], expected[field])

    def test_saved_stage_profiles_and_handoff_when_present(self):
        """Check every completed stage that exists, without requiring later stages.

        The prepare receipt is always checked; pilot profiles and the real handoff
        are checked after their separate authorized stages create them. Complete
        and blocked handoff contracts are tested unconditionally by fixtures above.
        """
        T.verify_receipt(OUTPUT, "prepare")
        for filename in ("pilot_subject2.json", "audit_numerical_45.json"):
            if not (OUTPUT / filename).exists():
                continue
            document = T.read_json(OUTPUT / filename)
            for row in document["records"]:
                fixture = next(f for f in self.fixtures["fitting_inputs"]
                               if (f["subject"], f["camera"]) == (row["subject"], row["camera"]))
                self.assertEqual(row["support_frame_ids"], fixture["frame"])
                lab = self.fixtures["lab_sources"][row["subject"]]
                replay = T.fit_fixed_support(fixture, lab, self.spec)
                for field in ("independent_offset_seconds", "independent_correlation"):
                    if row[field] is None:
                        self.assertIsNone(replay[field])
                    else:
                        self.same(row[field], replay[field])
                self.assertEqual(row["candidates"], T.clean(replay["candidates"]))
                for candidate in row["candidates"]:
                    if candidate["admissible"]:
                        self.assertEqual(candidate["finite_overlap_count"], row["fitting_total"])
                for event in row["matches"]:
                    if event["unique_match"]:
                        self.assertTrue(T.time_within(event["nearest_or_matched"]["bottom_residual_seconds"], 0.25, self.spec))
                        gap = event["nearest_or_matched"]["upright_interval_gap_seconds"]
                        if gap is not None:
                            self.assertTrue(T.time_within(gap, 0.10, self.spec))
        if (OUTPUT / "timing_handoff.json").exists():
            T.verify_receipt(OUTPUT, "finalize")
            document = T.read_json(OUTPUT / "timing_handoff.json")
            replay = T.build_handoff(self.spec, document["frozen_42_manifest"], document["audit_45"],
                                     document["corrected_45_manifest"], document["protocol_sha256"])
            self.assertEqual(document["downstream_ready"], replay["downstream_ready"])

    @unittest.skipUnless((T.V1_ROOT / "prepare_checksums.json").is_file(), "Historical superseded run is not distributed")
    def test_v1_numerical_artifacts_and_frozen_copy_unchanged(self):
        """Validate historical artifact seals without comparing v1 code to v2 code."""
        for stage in ("prepare", "pilot_numerical", "pilot_review", "pilot_boundary", "pilot_summary"):
            receipt = T.read_json(T.V1_ROOT / f"{stage}_checksums.json")
            for name, expected in receipt["files"].items():
                self.assertEqual(T.digest(ROOT / name), expected)
        self.assertEqual(T.digest(OUTPUT / "frozen_42_manifest.json"), T.digest(T.V1_ROOT / "frozen_42_manifest.json"))
        for name, expected in self.spec["v1_pilot_provenance"].items():
            self.assertEqual(T.digest(ROOT / name), expected)

    @unittest.skipUnless((T.V1_ROOT / "pilot_subject2.json").is_file(), "Historical superseded run is not distributed")
    def test_subject2_fitting_profiles_match_v1_when_pilot_exists(self):
        """Historical v1/v2 fits remain identical; v3 uses its separately sealed rows."""
        old=T.read_json(T.V1_ROOT/'pilot_subject2.json')['records'];prior=T.read_json(T.V2_ROOT/'pilot_subject2.json')['records']
        for a,b in zip(old,prior):
            self.same(a['independent_offset_seconds'],b['independent_offset_seconds']);self.same(a['independent_correlation'],b['independent_correlation'])
            self.assertEqual(a['candidates'],b['candidates']);self.assertEqual(a['support_frame_ids'],b['support_frame_ids'])
        self.assertEqual([len(x['frame']) for x in self.fixtures['fitting_inputs'][:5]],[112]*5)



class BoundaryRuleTests(unittest.TestCase):
    """Exercise protocol_v3 boundary exceptions with numerical fixtures only."""

    def setUp(self):
        """Load the Subject-2-derived prespecification without opening other trials."""
        self.spec = T.protocol("synthetic")

    def events(self):
        """Build two ordered cycles with observed heights through the endpoint.

        Returns:
            list[dict]: Synthetic cycle records with explicit finite-run provenance.
        """
        return [dict(cycle_id=i + 1, bottom_time=2.0 * i + 1, source_row=100 + 200 * i,
                     upright_interval=[2.0 * i, 2.0 * i + 0.4],
                     following_upright_interval=[2.0 * i + 1.5, 2.0 * i + 2.2], complete=True,
                     initial_source_cycle=i == 0, finite_support_from_recording_start=True,
                     terminal_source_cycle=i == 1, recording_time_range_seconds=[0.0, 5.2],
                     finite_segment_time_range_seconds=[0.0, 5.2], finite_support_to_recording_end=True)
                for i in range(2)]

    def visual_fixture(self):
        """Build explicit five-view, two-cycle review metadata without image files.

        Returns:
            tuple[list[dict], dict, dict]: Pair records, signed review, evidence metadata.
        """
        rows = [dict(subject="subject2", camera=c, independent_offset_seconds=0.0,
                     quantitative_pair_verified=True, quantitative_reasons=[], lab_cycle_ids=[1, 2],
                     review_required_lab_cycle_ids=[1, 2]) for c in T.CAMERAS]
        evidence = dict(subject="subject2", sheets=[dict(lab_cycle_id=i, evidence_id=f"cycle_{i}") for i in (1, 2)],
                        decoding_failures=[], descriptive_boundary_omissions=[dict(cycle_id=2, event="final upright")])
        review = dict(subject="subject2", reviewer="synthetic numerical test", evidence_sha256=T.hashlib.sha256(T.encoded(evidence)).hexdigest(),
                      views=[dict(camera=c, status="pass", notes="Observed synchronized cycles; clipping descriptive",
                                  cycles=[dict(lab_cycle_id=i, status="pass", notes="Observed matching ordinal cycle",
                                               evidence_ids=[f"cycle_{i}"]) for i in (1, 2)]) for c in T.CAMERAS])
        return rows, review, evidence

    def test_every_quantitative_threshold_matches_v1(self):
        """Change only the explicitly approved support, prominence and identity rules."""
        expected = dict(fit_fraction=.30, minimum_fitting_samples=60, minimum_fitting_span_seconds=1.,
            minimum_correlation=.80, minimum_complete_cycles=2, maximum_inter_camera_span_seconds=.20,
            minimum_bottom_separation_seconds=1., upright_height_tolerance_fraction=.05,
            maximum_upright_interval_gap_seconds=.10, candidate_offsets_seconds=T.OFFSETS.tolist())
        for key, value in expected.items(): self.assertEqual(self.spec[key], value)
        self.assertEqual(self.spec['leading_fitting_buffer_seconds'],.5)
        self.assertEqual(self.spec['bottom_candidate_prominence_fraction'],.1)
        self.assertEqual(self.spec['bottom_prominence_fraction'],.25)
        self.assertEqual(self.spec['maximum_bottom_residual_seconds'],.25)
        self.assertEqual(self.spec['strict_bottom_residual_seconds'],.1)
        self.assertEqual(self.spec['time_comparison_tolerance_seconds'],1e-12)


    @unittest.skipUnless((T.V1_ROOT / 'protocol.json').is_file(), 'Historical superseded protocol is not distributed')
    def test_historical_v1_threshold_parity(self):
        """Compare historical v1 thresholds only when that local run is present."""
        old=T.read_json(T.V1_ROOT/'protocol.json')
        for field in ('fit_fraction','candidate_offsets_seconds','minimum_fitting_samples','minimum_fitting_span_seconds',
                      'minimum_correlation','minimum_complete_cycles','maximum_inter_camera_span_seconds',
                      'minimum_bottom_separation_seconds','upright_height_tolerance_fraction','maximum_upright_interval_gap_seconds'):
            self.assertEqual(self.spec[field],old[field])

    def test_subject2_interior_support_is_mandatory(self):
        """The distributed v3 fixtures retain 112 rows for each Subject 2 view."""
        fixtures=T.read_json(OUTPUT/'numerical_fixtures.json')
        self.assertEqual([len(r['frame']) for r in fixtures['fitting_inputs'] if r['subject']=='subject2'],[112]*5)

    def test_clipped_preceding_plateau_is_not_discarded(self):
        """A partly clipped first standing interval still supplies measured overlap."""
        events = self.events()
        result = T.match_cycles(events, events, 0, [0.1, 5.0], self.spec)
        self.assertTrue(result["cycle_identity_verified"])
        first = result["matches"][0]["nearest_or_matched"]
        self.assertTrue(first["preceding_plateau_clipped_at_boundary"])
        self.assertEqual(first["clipped_lab_preceding"], [0.1, 0.4])
        self.assertEqual(first["upright_interval_gap_seconds"], 0)

    def test_clipped_following_plateau_still_measures_its_gap(self):
        """A following pause crossing the endpoint is clipped and actually tested."""
        events = self.events()
        events[-1]["following_upright_interval"] = [4.5, 5.2]
        result = T.match_cycles(events, events, 0, [0.1, 5.0], self.spec)
        final = result["matches"][-1]["nearest_or_matched"]
        self.assertTrue(result["cycle_identity_verified"])
        self.assertTrue(final["following_plateau_clipped_at_boundary"])
        self.assertEqual(final["clipped_lab_following"], [4.5, 5.0])
        self.assertEqual(final["following_interval_gap_seconds"], 0)

    def test_empty_required_preceding_interval_fails(self):
        """Only a proven initial boundary may excuse an empty preceding interval."""
        lab,video=self.events(),self.events();video[0]['upright_interval']=[-.4,0.]
        result=T.match_cycles(video,lab,0,[.1,5],self.spec)
        self.assertTrue(result['cycle_identity_verified']);e=result['matches'][0]['nearest_or_matched']
        self.assertTrue(e['preceding_plateau_truncated_at_boundary']);self.assertIsNone(e['upright_interval_gap_seconds'])
        video[1]['upright_interval']=None
        self.assertFalse(T.match_cycles(video,lab,0,[.1,5],self.spec)['cycle_identity_verified'])

    def test_terminal_missing_following_passes_with_null_gap(self):
        """A boundary-truncated terminal match counts toward the unchanged minimum."""
        lab, video = self.events(), self.events()
        video[-1].update(following_upright_interval=None, complete=False)
        result = T.match_cycles(video, lab, 0, [0.1, 5.0], self.spec)
        self.assertTrue(result["cycle_identity_verified"])
        self.assertEqual(result["lab_cycle_ids"], [1, 2])
        final = result["matches"][-1]["nearest_or_matched"]
        self.assertTrue(final["following_plateau_truncated_at_boundary"])
        self.assertIsNone(final["following_interval_gap_seconds"])
        self.assertEqual(final["following_check"], "not_observed_at_recording_boundary")

    def test_internal_nan_run_cannot_use_terminal_exception(self):
        """A run ending before coverage is missing data, not recording truncation."""
        lab, video = self.events(), self.events()
        video[-1].update(following_upright_interval=None, complete=False,
                         finite_segment_time_range_seconds=[0.0, 4.0], finite_support_to_recording_end=False)
        result = T.match_cycles(video, lab, 0, [0.1, 5.0], self.spec)
        self.assertFalse(result["cycle_identity_verified"])
        self.assertFalse(result["matches"][-1]["nearest_or_matched"]["following_plateau_truncated_at_boundary"])

    def test_missing_nonterminal_following_interval_fails(self):
        """The final-cycle exception cannot be used on an internal repetition."""
        lab, video = self.events(), self.events()
        video[0].update(following_upright_interval=None, complete=False)
        self.assertFalse(T.match_cycles(video, lab, 0, [0.1, 5.0], self.spec)["cycle_identity_verified"])

    def test_measured_bad_following_gap_cannot_be_waived(self):
        """An observed but mistimed final standing pause remains a failure."""
        lab, video = self.events(), self.events()
        lab[-1]["following_upright_interval"] = [3.5, 3.7]
        video[-1]["following_upright_interval"] = [4.8, 5.2]
        result = T.match_cycles(video, lab, 0, [0.1, 5.0], self.spec)
        self.assertFalse(result["cycle_identity_verified"])
        self.assertIn("following_upright_gap_exceeds_0.10_s", result["matches"][-1]["nearest_or_matched"]["failure_reasons"])

    def test_terminal_exception_never_waives_bottom_or_preceding_limits(self):
        """Required event limits remain pointwise and strict at the recording edge."""
        for change in ("bottom", "preceding"):
            lab, video = self.events(), self.events()
            video[-1].update(following_upright_interval=None, complete=False)
            if change == "bottom":
                video[-1]["bottom_time"] += 0.251
            else:
                video[-1]["upright_interval"] = [2.6, 2.8]
            self.assertFalse(T.match_cycles(video, lab, 0, [0.1, 5.0], self.spec)["cycle_identity_verified"])

    def test_interval_clipping_preserves_separation_and_empty_support(self):
        """Clipping does not turn separated or empty observed intervals into matches."""
        self.assertEqual(T.clip_interval([0, 0.4], [0.1, 5]), [0.1, 0.4])
        self.assertIsNone(T.clip_interval([-1, 0], [0.1, 5]))
        self.assertAlmostEqual(T.interval_distance(T.clip_interval([0, 0.4], [0.1, 5]), [0.48, 0.6]), 0.08)
        self.assertGreater(T.interval_distance([0.1, 0.4], [0.501, 0.7]), 0.10)

    def test_explicit_visual_passes_are_not_ambiguous_due_to_edges(self):
        """A reviewed boundary-truncated cycle is not automatically ambiguous."""
        rows, review, evidence = self.visual_fixture()
        result = T.apply_review(rows, review, self.spec, evidence)
        self.assertTrue(all(r["verified"] for r in result))
        self.assertTrue(all(r["visual_review_status"] == "pass" for r in result))

    def test_visual_cycle_omission_is_refused(self):
        """A reviewer must explicitly decide every cycle for every view."""
        rows, review, evidence = self.visual_fixture()
        review["views"][0]["cycles"].pop()
        with self.assertRaises(ValueError):
            T.apply_review(rows, review, self.spec, evidence)

    def test_visual_view_pass_cannot_hide_a_failed_cycle(self):
        """Aggregate view passes cannot override a cycle-level visual failure."""
        rows, review, evidence = self.visual_fixture()
        review["views"][0]["cycles"][0]["status"] = "fail"
        with self.assertRaises(ValueError):
            T.apply_review(rows, review, self.spec, evidence)

    def test_genuine_visual_ambiguity_blocks_verification(self):
        """Real visual uncertainty remains an explicit failure to verify."""
        rows, review, evidence = self.visual_fixture()
        review["views"][0]["cycles"][0]["status"] = "ambiguous"
        review["views"][0]["status"] = "ambiguous"
        result = T.apply_review(rows, review, self.spec, evidence)
        self.assertFalse(any(r["verified"] for r in result))

    def test_evidence_binding_and_real_decoder_failure(self):
        """Bad evidence digests and actual in-support decode failures cannot pass."""
        rows, review, evidence = self.visual_fixture()
        review["evidence_sha256"] = "wrong"
        with self.assertRaises(ValueError):
            T.apply_review(rows, review, self.spec, evidence)
        rows, review, evidence = self.visual_fixture()
        evidence["decoding_failures"] = [dict(camera="Cam0", cycle_id=1)]
        review["evidence_sha256"] = T.hashlib.sha256(T.encoded(evidence)).hexdigest()
        self.assertFalse(T.apply_review(rows, review, self.spec, evidence)[0]["verified"])

    def test_v1_output_and_diagnostic_writes_are_rejected(self):
        """The updated writer cannot create new artifacts in either v1 directory."""
        for path in (T.V1_ROOT / "forbidden_v3_test.json", T.V2_ROOT / "forbidden_v3_test.json",
                     T.DIAGNOSTIC_ROOT / "20261202T205132Z/forbidden_v3_test.json",
                     T.DIAGNOSTIC_ROOT / "v2_20261202T214437Z/forbidden_v3_test.json"):
            with self.assertRaises(ValueError):
                T.write_new(path, b"{}")
        with self.assertRaises(ValueError):
            T.resolve_output_dir("outputs/validation_extensions/timing")


class FinalizedHandoffTests(unittest.TestCase):
    """Require and validate the actual completed numerical v3 handoff."""

    @classmethod
    def setUpClass(cls):
        """Require finalized numerical artifacts rather than silently skipping them."""
        cls.spec = T.read_json(OUTPUT / "protocol.json")
        cls.handoff = T.read_json(OUTPUT / "timing_handoff.json")

    def test_actual_handoff_checksum_and_exact_denominators(self):
        """Require a sealed full 45-pair audit and unchanged frozen 42 benchmark."""
        checksum = (OUTPUT / "timing_handoff.sha256").read_text(encoding="ascii").split()
        self.assertEqual(checksum, [T.digest(OUTPUT / "timing_handoff.json"), "timing_handoff.json"])
        self.assertEqual(self.handoff["protocol_id"], "protocol_v3")
        self.assertEqual(len(self.handoff["audit_45"]), 45)
        self.assertEqual(self.handoff["frozen_42_manifest"], T.read_json(OUTPUT / "frozen_42_manifest.json")["records"])
        self.assertEqual({(r["subject"], r["camera"]) for r in self.handoff["audit_45"]}, {(s, c) for s in T.SUBJECTS for c in T.CAMERAS})

    def test_actual_handoff_gates_replay(self):
        """Recompute both all-pair gates and corrected-cohort eligibility numerically."""
        h = self.handoff
        replay = T.build_handoff(self.spec, h["frozen_42_manifest"], h["audit_45"], h["corrected_45_manifest"], h["protocol_sha256"])
        for field in ("all_three_subject2_views_verified", "all_45_pairs_cycle_identity_verified", "downstream_ready", "rescore_status", "blocking_reasons"):
            self.assertEqual(h[field], replay[field])

    def test_actual_per_cycle_visual_and_quantitative_records(self):
        """Every reviewed view has explicit cycles; null gaps require the exception."""
        for row in self.handoff["audit_45"]:
            evidence = T.read_json(OUTPUT / "visual_evidence_metadata" / f"{row['subject']}.json")
            self.assertEqual(row["evidence_sha256"], T.hashlib.sha256(T.encoded(evidence)).hexdigest())
            self.assertEqual({r["lab_cycle_id"] for r in row["visual_cycle_reviews"]}, {r["lab_cycle_id"] for r in evidence["sheets"]})
            for match in row["matches"]:
                if match["unique_match"]:
                    event = match["nearest_or_matched"]
                    self.assertTrue(T.time_within(event["bottom_residual_seconds"], 0.25, self.spec))
                    if event["upright_interval_gap_seconds"] is None:
                        self.assertTrue(event["preceding_plateau_truncated_at_boundary"])
                    else:
                        self.assertTrue(T.time_within(event["upright_interval_gap_seconds"], 0.10, self.spec))
                    if event["following_interval_gap_seconds"] is None:
                        self.assertTrue(event["following_plateau_truncated_at_boundary"])
                    else:
                        self.assertTrue(T.time_within(event["following_interval_gap_seconds"], 0.10, self.spec))

    def test_actual_rescore_is_conditional(self):
        """Corrected data exists only when all three Subject 2 views and all 45 pass."""
        ready = self.handoff["all_three_subject2_views_verified"] and self.handoff["all_45_pairs_cycle_identity_verified"]
        for name in ("corrected_45_manifest.json", "corrected_45_metrics.json", "before_after_comparison.json", "before_after_comparison.csv"):
            self.assertEqual((OUTPUT / name).exists(), ready)
        if ready:
            comparison = T.read_json(OUTPUT / "before_after_comparison.json")
            self.assertEqual(set(comparison["cohorts"]), {"frozen_42", "audited_42", "corrected_45"})
            self.assertEqual(len(comparison["contrasts"]), 24)
            for cohort in comparison["cohorts"].values():
                self.assertEqual({r["measurement"] for r in cohort["camera_balanced"]}, set(T.MEASURES))
        else:
            self.assertIsNone(self.handoff["corrected_45_manifest"])
            self.assertTrue(self.handoff["blocking_reasons"])

    def test_actual_all_stages_are_sealed(self):
        """Check all numerical checkpoints and implementation seals for this run."""
        for stage in ("protocol", "prepare", "pilot_numerical", "pilot_review", "audit_numerical", "audit_review", "finalize"):
            T.verify_receipt(OUTPUT, stage)


class V3ProtocolTests(unittest.TestCase):
    """Verify v2-informed amendments using numerical sources and synthetic events.

    Attributes:
        spec (dict): Sealed v3 protocol, or its identical pre-seal construction.
        fixtures (dict): Original numerical inputs used only for support checks.
    """

    @classmethod
    def setUpClass(cls):
        """Load historical numerical fixtures without fitting any real offsets.

        Returns:
            None: Initializes the immutable numerical sources.
        """
        cls.spec = T.read_json(OUTPUT / "protocol.json") if (OUTPUT / "protocol.json").exists() else T.protocol("synthetic")
        cls.fixtures = T.read_json(OUTPUT / "numerical_fixtures.json")
        for fit in cls.fixtures['fitting_inputs']:
            # Reconstruct original rows from bundled numerical trajectories,
            # then exercise the buffer once instead of trimming v3 twice.
            bio=pd.read_csv(T.SAVED_ROOT/fit['subject']/fit['camera']/'mediapipe_biomechanical_angles.csv')
            original=bio.set_index('frame').loc[fit['original_frame_ids']]
            fit.update(frame=fit['original_frame_ids'],time=original.time.tolist(),
                       height=(-original.midpoint_hip_y_px).tolist())

    def events(self):
        """Construct two finite synthetic cycles.

        Returns:
            list[dict]: Independent event metadata with symmetric boundary flags.
        """
        return BoundaryRuleTests.events(self)

    def test_all_45_interior_counts_and_spans(self):
        """Every view retains enough finite rows through its original endpoint."""
        expected = dict(zip(T.SUBJECTS, [112,180,210,260,201,207,204,202,210]))
        total=0
        for fit in self.fixtures["fitting_inputs"]:
            inside=T.interior_fitting_support(fit,self.spec);total+=len(inside["frame"])
            self.assertEqual(len(inside["frame"]),expected[fit["subject"]])
            self.assertTrue(np.isfinite(inside["height"]).all())
            self.assertGreaterEqual(inside["time"][-1]-inside["time"][0],1)
            self.assertEqual(inside["time"][0],.5);self.assertEqual(inside["time"][-1],fit["time"][-1])
            self.assertEqual(inside["removed_frame_ids"],fit["frame"][:30])
        self.assertEqual(total,8930)

    def test_all_negative_offsets_cover_identical_interior_rows(self):
        """All fifty negative grid candidates through -0.50 s have full coverage."""
        offsets=[x for x in T.OFFSETS if -.500000000001<=x<0]
        self.assertEqual(len(offsets),50)
        for original in self.fixtures["fitting_inputs"]:
            fit=T.interior_fitting_support(original,self.spec);lab=self.fixtures["lab_sources"][fit["subject"]]
            for offset in offsets:
                self.assertTrue(np.isfinite(T.bounded_interpolate(np.array(fit["time"])+offset,lab["time"],lab["height"])).all())
            self.assertEqual(fit["frame"],original["frame"][30:])

    def test_wrong_cycle_minus1_34_remains_inadmissible(self):
        """The buffer permits small clock shifts without admitting the old cycle slip."""
        for original in self.fixtures["fitting_inputs"]:
            fit=T.interior_fitting_support(original,self.spec);lab=self.fixtures["lab_sources"][fit["subject"]]
            reference=T.bounded_interpolate(np.array(fit["time"])-1.34,lab["time"],lab["height"])
            self.assertFalse(np.isfinite(reference).all())

    def test_subject4_shallow_candidates_retained_but_not_cycles(self):
        """Record every v2 dip while rebuilding exactly five qualified cycle intervals."""
        for camera,expected in (("Cam0",[2.333333333333333,4.983333333333333,10.566666666666666]),
                                ("Cam4",[8.016666666666667,10.866666666666667])):
            bio=pd.read_csv(T.SAVED_ROOT/"subject4"/camera/"mediapipe_biomechanical_angles.csv")
            catalog=T.timing_event_catalog(bio.time,-bio.midpoint_hip_y_px,self.spec)
            rejected=[r for r in catalog["candidates"] if not r["qualified"]]
            np.testing.assert_allclose([r["bottom_time"] for r in rejected],expected,atol=1e-12,rtol=0)
            self.assertEqual(len(catalog["events"]),5)
            self.assertTrue(all(r["prominence_fraction"]<.25 and r["reason"] for r in rejected))
            self.assertEqual([e["cycle_id"] for e in catalog["events"]],[1,2,3,4,5])

    def test_initial_absent_plateau_accepted_with_null_gap(self):
        """A first observed bottom can use continuous recording-start support."""
        lab,video=self.events(),self.events();video[0]["upright_interval"]=None
        result=T.match_cycles(video,lab,0,[0,5],self.spec);event=result["matches"][0]["nearest_or_matched"]
        self.assertTrue(result["cycle_identity_verified"])
        self.assertTrue(event["preceding_plateau_truncated_at_boundary"]);self.assertIsNone(event["upright_interval_gap_seconds"])

    def test_initial_internal_missingness_rejected(self):
        """A finite run starting late cannot impersonate the recording boundary."""
        lab,video=self.events(),self.events();video[0].update(upright_interval=None,
            finite_segment_time_range_seconds=[.2,5.2],finite_support_from_recording_start=False)
        self.assertFalse(T.match_cycles(video,lab,0,[0,5],self.spec)["cycle_identity_verified"])

    def test_initial_measured_bad_plateau_cannot_be_waived(self):
        """A measured first plateau still obeys its actual interval gap."""
        lab,video=self.events(),self.events();video[0]["upright_interval"]=[.6,.8]
        self.assertFalse(T.match_cycles(video,lab,0,[0,5],self.spec)["cycle_identity_verified"])

    def test_both_boundary_exceptions_can_apply_to_one_recording(self):
        """Symmetric truncation preserves two uniquely verified chronological cycles."""
        lab,video=self.events(),self.events();video[0]["upright_interval"]=None;video[-1]["following_upright_interval"]=None
        result=T.match_cycles(video,lab,0,[0,5],self.spec)
        self.assertTrue(result["cycle_identity_verified"]);self.assertEqual(result["lab_cycle_ids"],[1,2])

    def test_unmatched_eligible_cycle_blocks_despite_two_matches(self):
        """The minimum cannot hide another unexplained eligible laboratory cycle."""
        video=self.events();lab=copy.deepcopy(video);lab.append(dict(lab[-1],cycle_id=3,bottom_time=4.7))
        self.assertFalse(T.match_cycles(video,lab,0,[0,5],self.spec)["cycle_identity_verified"])

    def test_time_limits_include_only_prespecified_roundoff(self):
        """Inclusive 0.10/0.20/0.25 limits tolerate 1e-12 s but not genuine excess."""
        for limit in (.10,.20,.25):
            self.assertTrue(T.time_within(limit+1e-15,limit,self.spec))
            self.assertFalse(T.time_within(limit+1e-9,limit,self.spec))
            self.assertFalse(T.time_within(float("nan"),limit,self.spec))

    def test_strict_precision_does_not_block_reviewed_identity(self):
        """A descriptive precision failure cannot alter visual/identity eligibility."""
        rows,review,evidence=BoundaryRuleTests.visual_fixture(self)
        for row in rows:row["strict_0_10s_precision"]=False
        result=T.apply_review(rows,review,self.spec,evidence)
        self.assertTrue(all(r["cycle_identity_verified"] for r in result))
        self.assertFalse(any(r["strict_0_10s_precision"] for r in result))

    def test_no_matches_gives_unavailable_precision(self):
        """An empty event set cannot receive a vacuous precision pass."""
        result=T.match_cycles([],[],0,[0,5],self.spec)
        self.assertIsNone(result["strict_0_10s_precision"]);self.assertFalse(result["cycle_identity_verified"])

    @unittest.skipUnless((T.V2_ROOT / "protocol.json").is_file(), "Historical superseded run is not distributed")
    def test_historical_v2_numerical_seals_are_preserved(self):
        """Validate v2 numerical receipts independently of the active v3 code hash."""
        for stage in ("protocol","prepare","pilot_numerical","pilot_review","audit_numerical","audit_review","finalize"):
            receipt=T.read_json(T.V2_ROOT/f"{stage}_checksums.json")
            for path,expected in receipt["files"].items():self.assertEqual(T.digest(ROOT/path),expected)

    def test_provenance_and_uniform_event_rule_are_explicit(self):
        """The protocol declares v2-informed sensitivity and uniform candidate rules."""
        self.assertIn("sensitivity",self.spec["amendment_basis"])
        self.assertTrue(self.spec["v2_provenance"]);self.assertTrue(self.spec["v1_pilot_provenance"])
        self.assertEqual(self.spec["bottom_prominence_fraction"],.25)
        self.assertEqual(self.spec["bottom_candidate_prominence_fraction"],.10)


    def test_complete_handoff_allows_descriptive_precision_failure(self):
        """Tier 1 eligibility is independent of a recorded 0.10-second exceedance."""
        self.originals=T.read_json(OUTPUT/"original_45_manifest.json")["records"]
        frozen=T.read_json(OUTPUT/"frozen_42_manifest.json")["records"]
        rows=NumericalTimingTests.synthetic_audit(self)
        rows[0]["matches"][0]["nearest_or_matched"]["bottom_residual_seconds"]=.15
        rows[0]["strict_0_10s_precision"]=False
        h=T.build_handoff(self.spec,frozen,rows,self.originals)
        self.assertTrue(h["all_45_pairs_cycle_identity_verified"])
        self.assertFalse(h["all_45_pairs_strict_0_10s_precision"])
        self.assertTrue(h["downstream_ready"])

    def test_corrupt_checkpoint_receipt_is_refused_without_overwriting(self):
        """A mismatched checkpoint hash blocks resume and preserves existing bytes."""
        runtime=T.configure_runtime(self.spec)/"runtime"
        with tempfile.TemporaryDirectory(dir=runtime) as name:
            directory=Path(name);target=directory/"checkpoint.json";T.write_new(target,b"changed bytes")
            T.write_json(directory/"fixture_checksums.json",dict(files={T.relative(target):"not_the_actual_hash"},
                implementation_sha256={T.relative(SCRIPT):T.digest(SCRIPT)}))
            with self.assertRaises(ValueError):T.verify_receipt(directory,"fixture")
            self.assertEqual(target.read_bytes(),b"changed bytes")


class PublicProvenanceTests(unittest.TestCase):
    """Verify the public dependency contract without requiring diagnostic files.

    Attributes:
        spec (dict): Saved protocol with separated dependency classes.
        handoff (dict): Finalized numerical handoff with the same public contract.
    """

    @classmethod
    def setUpClass(cls):
        """Load public numerical metadata only.

        Returns:
            None: Initializes the protocol and finalized handoff fixtures.
        """
        cls.spec = T.read_json(OUTPUT / "protocol.json")
        cls.handoff = T.read_json(OUTPUT / "timing_handoff.json")

    def test_public_and_optional_references_are_separate(self):
        """All diagnostic references carry an explicit optional local-only label."""
        for document in (self.spec, self.handoff):
            self.assertTrue(document["public_dependencies"])
            self.assertTrue(document["optional_local_provenance"])
            self.assertFalse(document["provenance_policy"]["public_verification_requires_diagnostics"])
            self.assertTrue(all(p.startswith("outputs/") for p in document["public_dependencies"]))
            for path, metadata in document["optional_local_provenance"].items():
                self.assertTrue(path.startswith("diagnostics/"))
                self.assertIs(metadata["required"], False)
                self.assertEqual(metadata["scope"], "local_only")
        self.assertIn(self.spec["diagnostic_directory"], self.spec["optional_local_provenance"])
        self.assertTrue(all(p.startswith("outputs/") for p in self.spec["v2_provenance"]))

    def test_handoff_and_protocol_dependency_contracts_match(self):
        """The handoff repeats the protocol's exact dependency classification."""
        self.assertEqual(self.handoff["protocol"], self.spec)
        self.assertEqual(self.handoff["protocol_sha256"], T.digest(OUTPUT / "protocol.json"))
        for field in ("public_dependencies", "optional_local_provenance", "provenance_policy"):
            self.assertEqual(self.handoff[field], self.spec[field])

    def test_verifier_never_opens_optional_diagnostics(self):
        """Historical diagnostic hashes are labels, not public verification inputs."""
        real_digest = T.digest

        def public_only(path):
            """Refuse any diagnostic read during public checksum verification."""
            self.assertFalse(Path(path).resolve().is_relative_to(T.DIAGNOSTIC_ROOT))
            return real_digest(path)

        with mock.patch.object(T, "digest", side_effect=public_only):
            T.verify_public_provenance(self.spec)
            T.verify_public_provenance(self.handoff)
            missing = copy.deepcopy(self.spec)
            missing["optional_local_provenance"]["diagnostics/absent_local_only.json"] = dict(
                scope="local_only", required=False, kind="file", sha256="0" * 64)
            T.verify_public_provenance(missing)

    def test_protocol_construction_without_historical_diagnostics(self):
        """Public clones construct the same timing rules with local evidence absent."""
        real_is_file, real_digest = Path.is_file, T.digest

        def public_file(path):
            """Model diagnostic files as absent without changing the workspace."""
            return False if path.resolve().is_relative_to(T.DIAGNOSTIC_ROOT) else real_is_file(path)

        def public_digest(path):
            """Reject a hidden attempt to read a missing historical diagnostic."""
            self.assertFalse(Path(path).resolve().is_relative_to(T.DIAGNOSTIC_ROOT))
            return real_digest(path)

        with mock.patch.object(Path, "is_file", public_file), mock.patch.object(T, "digest", side_effect=public_digest):
            result = T.protocol("public_clone_fixture")
            T.verify_public_provenance(result)
        for metadata in result["optional_local_provenance"].values():
            if metadata["kind"] == "file":
                self.assertIsNone(metadata["sha256"])
        local_fields = {"run_id", "diagnostic_directory", "optional_local_provenance"}
        self.assertEqual({k: v for k, v in result.items() if k not in local_fields},
                         {k: v for k, v in self.spec.items() if k not in local_fields})

    def test_required_public_corruption_is_still_rejected(self):
        """Optional diagnostics never weaken checksums on public numerical inputs."""
        changed = copy.deepcopy(self.spec)
        name = next(iter(changed["public_dependencies"]))
        changed["public_dependencies"][name] = "0" * 64
        with self.assertRaises(ValueError):
            T.verify_public_provenance(changed)
        changed["public_dependencies"] = {"diagnostics/not_a_public_input.json": "0" * 64}
        with self.assertRaises(ValueError):
            T.verify_public_provenance(changed)

    def test_reclassification_preserves_every_timing_rule(self):
        """Dependency labeling is idempotent and cannot change fitting or gates."""
        classified = T.classify_provenance(self.spec)
        self.assertEqual(classified, self.spec)
        invalid = copy.deepcopy(self.spec)
        invalid["v2_provenance"]["../outside.json"] = "0" * 64
        with self.assertRaises(ValueError):
            T.classify_provenance(invalid)


LOCAL_VIDEO = ROOT / "LabValidation_withVideos/subject2/VideoData/Session0/Cam2/squats1/squats1_syncdWithMocap.avi"


@unittest.skipUnless(LOCAL_VIDEO.is_file() and os.environ.get("TIMING_DISABLE_VIDEO_TESTS") != "1",
                     "Optional local AVI integration: acquisition videos absent or explicitly disabled")
class OptionalLocalVideoTests(unittest.TestCase):
    """Keep AVI decoding separate from the public numerical verification suite."""

    def test_local_video_decodes_without_writing_frames(self):
        """Decode a single local frame in memory; this test skips on public clones."""
        import cv2
        capture = cv2.VideoCapture(str(LOCAL_VIDEO))
        try:
            ok, frame = capture.read()
            self.assertTrue(ok)
            self.assertEqual(frame.ndim, 3)
        finally:
            capture.release()




def setUpModule():
    """Initialize owned verification scratch without changing sealed artifacts."""
    from tools.secondary_analysis.assemble_publication_figures import initialize_public_tests
    initialize_public_tests(sys.modules[__name__])

if __name__ == "__main__":
    unittest.main(verbosity=2)
