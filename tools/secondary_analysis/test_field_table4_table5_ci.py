"""Verify field Table 4/5 confidence intervals without acquisition inputs.

Preflight checks reconstruct the complete saved numerical sources. Final checks
independently bind every reported point, CI and exact test to participant-level
inputs and validate the sealed handoff. Public mode blocks historical diagnostic
and raw-media reads; only this run's own diagnostic scratch fixtures are allowed.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
from scipy.stats import norm, rankdata

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.secondary_analysis import analyze_field_table4_table5_ci as C

OUTPUT = C.OUTPUT_ROOT
OWNER = None
PUBLIC = False


class NumericalTests(unittest.TestCase):
    """Exercise statistical arithmetic and immutable destination edge cases.

    All fixtures are numerical and confined to the owned diagnostic runtime.
    """

    def setUp(self):
        """Allocate an isolated, automatically cleaned local fixture directory."""
        self.temp = tempfile.TemporaryDirectory(dir=OWNER / "runtime")
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)

    def test_repo_root_from_tools_directory(self):
        """Root discovery is independent of the process working directory."""
        with mock.patch.object(Path, "cwd", return_value=self.path):
            self.assertEqual(C.ROOT, Path(C.__file__).resolve().parents[2])
            self.assertEqual(C.resolve_output("outputs/validation_extensions/field_table4_table5_ci"), C.OUTPUT_ROOT.resolve())

    def test_output_root_and_fresh_subdirectory(self):
        """Fresh reproduction destinations remain in the numerical subtree."""
        self.assertEqual(C.resolve_output(C.OUTPUT_ROOT / "fresh"), C.OUTPUT_ROOT.resolve() / "fresh")

    def test_output_escape_rejected(self):
        """Relative traversal and unrelated workspace outputs are refused."""
        for name in ("outputs/validation_extensions/uncertainty", "outputs/secondary_analyses", C.OUTPUT_ROOT / "../escape"):
            with self.assertRaises(ValueError):
                C.resolve_output(name)

    def test_symlink_resolution_escape_rejected(self):
        """Containment checks use resolved paths, including escaped symlinks."""
        original = Path.resolve
        candidate = C.OUTPUT_ROOT / "pretend_link"
        def resolved(path, *args, **kwargs):
            """Model a symlink without requiring OS symlink privileges."""
            return self.path if path == candidate else original(path, *args, **kwargs)
        with mock.patch.object(Path, "resolve", resolved):
            with self.assertRaises(ValueError):
                C.resolve_output(candidate)

    def test_run_id_traversal_rejected(self):
        """A diagnostic run identifier cannot traverse directories."""
        with self.assertRaises(ValueError):
            C.runtime("../other", OUTPUT)

    def test_exclusive_creation_preserves_existing_bytes(self):
        """Even identical content cannot replace an existing artifact."""
        path = self.path / "exclusive.json"
        C.write_new(path, b"original")
        for content in (b"original", b"changed"):
            with self.assertRaises(FileExistsError):
                C.write_new(path, content)
        self.assertEqual(path.read_bytes(), b"original")

    def test_writer_denies_protected_destinations(self):
        """Writer containment is checked before creating parent directories."""
        with self.assertRaises(PermissionError):
            C.write_new(ROOT / "outputs/validation_extensions/timing/SHOULD_NOT_EXIST", b"x")

    def test_strict_json_rejects_nonstandard_constants(self):
        """NaN JSON tokens cannot silently enter numerical calculations."""
        path = self.path / "bad.json"
        C.write_new(path, b'{"bad":NaN}')
        with self.assertRaises(ValueError):
            C.read_json(path)

    def test_csv_preserves_nested_full_precision(self):
        """CSV output exposes explicit CI columns and round-trippable floats."""
        import csv
        C.export_rows(self.path, "table", [dict(x=12.83907535640339, intervals=dict(median=dict(ci_low=1.2345678901234567)))])
        with (self.path / "table.csv").open(newline="") as handle:
            row = next(csv.DictReader(handle))
        self.assertEqual(float(row["x"]), 12.83907535640339)
        self.assertEqual(float(row["intervals_median_ci_low"]), 1.2345678901234567)

    def test_parity_tolerance_and_nulls(self):
        """Absolute tolerance is 1e-12; nulls are not converted to zero."""
        self.assertEqual(C.assert_close(None, None, "null"), 0.)
        C.assert_close(0., 1e-12, "boundary")
        with self.assertRaises(AssertionError): C.assert_close(0., 1.01e-12, "outside")
        with self.assertRaises(AssertionError): C.assert_close(None, 0., "missing")

    def test_rc_exact_multiplier(self):
        """Production uses 2.77, not a higher precision normal multiplier."""
        rc, df, sw = C.repeatability_coefficient([[1., 3., 5.], [10., 10., 10.]])
        self.assertEqual(df, 4)
        self.assertEqual(sw, math.sqrt(2))
        self.assertEqual(rc, 2.77 * math.sqrt(2))
        self.assertNotEqual(rc, 1.96 * math.sqrt(2) * sw)

    def test_rc_unequal_recording_counts_use_pooled_df(self):
        """A two-recording cluster contributes one, not two, residual df."""
        rc, df, _ = C.repeatability_coefficient([[1., 3., None], [2., 4., 6.]])
        self.assertEqual(df, 3)
        self.assertEqual(rc, 2.77 * math.sqrt(10 / 3))

    def test_rc_preserves_duplicate_participant_draws(self):
        """A duplicated cluster contributes both its SSE and df twice."""
        groups = [[0., 2.], [0., 10., 20.], [1., 1., 1.]]
        draws = np.array([[0, 0, 1], [1, 1, 0], [2, 2, 1]])
        expected = [C.repeatability_coefficient([groups[i] for i in row])[0] for row in draws]
        captured = {}
        def capture(point, samples, jack):
            """Capture actual resample estimators for an independent cluster check."""
            captured.update(samples=samples, jack=jack)
            return {}
        with mock.patch.object(C, "bootstrap_indices", return_value=draws), mock.patch.object(C, "intervals", side_effect=capture):
            C.rc_intervals(groups, ["a", "b", "c"], 3)
        np.testing.assert_allclose(captured["samples"], expected, atol=1e-12, rtol=0)
        self.assertEqual(len(captured["jack"]), 3)

    def test_rc_requires_two_recordings_per_included_participant(self):
        """Unsupported participant clusters fail instead of silently disappearing."""
        with self.assertRaises(ValueError): C.repeatability_coefficient([[1.], [1., 2.]])

    def test_bootstrap_deterministic_after_cache_clear(self):
        """Deterministic draws do not depend on cache state or analysis order."""
        first = C.bootstrap_indices(["a", "b", "c"], 100).copy()
        C._DRAWS.clear()
        np.testing.assert_array_equal(first, C.bootstrap_indices(["a", "b", "c"], 100))

    def test_bootstrap_matches_session_c_stream_convention(self):
        """Explicit seed/ordered-ID hashing reproduces the documented RNG stream."""
        ids = ["participant1", "participant2", "participant3"]
        payload = (json.dumps([20261203, ids], ensure_ascii=False, indent=2) + "\n").encode()
        seed = int.from_bytes(hashlib.sha256(payload).digest()[:16], "little")
        expected = np.random.Generator(np.random.PCG64(seed)).integers(0, 3, size=(100, 3))
        np.testing.assert_array_equal(C.bootstrap_indices(ids, 100), expected)

    def test_bootstrap_does_not_mutate_cached_draws(self):
        """Shared participant draws cannot be accidentally overwritten."""
        with self.assertRaises(ValueError): C.bootstrap_indices(["a", "b"], 20)[0, 0] = 99

    def test_bootstrap_rejects_duplicate_source_ids(self):
        """Duplicate resampling occurrences belong in draws, not the source ID list."""
        with self.assertRaises(ValueError): C.bootstrap_indices(["a", "a"])

    def test_paired_bootstrap_retains_whole_fold_means(self):
        """Fold means are kept together and duplicate participant draws retain weight."""
        values = [2., 10., 50.]
        indices = np.array([[0, 0, 1], [1, 1, 2], [2, 2, 0]])
        samples = []
        def capture(point, sample, jack):
            """Capture both estimators without changing their input support."""
            samples.append(sample)
            return {}
        with mock.patch.object(C, "bootstrap_indices", return_value=indices), mock.patch.object(C, "intervals", side_effect=capture):
            C.paired_intervals(values, ["a", "b", "c"], 3)
        np.testing.assert_array_equal(samples[0], np.array(values)[indices].mean(axis=1))
        np.testing.assert_array_equal(samples[1], np.median(np.array(values)[indices], axis=1))

    def test_paired_bootstrap_rejects_missingness_or_misaligned_ids(self):
        """Unexpected missing rows cannot silently change the participant set."""
        with self.assertRaises(ValueError): C.paired_intervals([1., np.nan], ["a", "b"])
        with self.assertRaises(ValueError): C.paired_intervals([1., 2.], ["a"])

    def test_percentile_intervals_use_linear_quantiles(self):
        """Reported percentile bounds agree with the direct numerical quantiles."""
        samples = np.arange(100, dtype=float)
        result = C.intervals(40., samples, [30., 39., 42., 45.])
        self.assertEqual(result["percentile_low"], 2.475)
        self.assertEqual(result["percentile_high"], 96.52499999999999)

    def test_bca_matches_independent_bias_acceleration_formula(self):
        """BCa uses participant jackknives and mid-tie bias correction."""
        point = 4.; samples = np.array([1., 2., 3., 4., 4., 5., 7., 10.]); jack = np.array([2., 3., 5., 8.])
        u = jack.mean() - jack
        a = np.sum(u ** 3) / (6 * np.sum(u ** 2) ** 1.5)
        z0 = norm.ppf((3 + .5 * 2) / 8)
        z = z0 + norm.ppf([.025, .975])
        expected = np.quantile(samples, norm.cdf(z0 + z / (1 - a * z)))
        result = C.intervals(point, samples, jack)
        np.testing.assert_allclose([result["ci_low"], result["ci_high"]], expected, atol=1e-12, rtol=0)
        self.assertEqual(result["ci_method"], "BCa")

    def test_constant_bootstrap_fallback(self):
        """A constant distribution yields a documented percentile fallback."""
        result = C.intervals(2., [2., 2., 2.], [1., 2., 3.])
        self.assertEqual(result["fallback_reason"], "degenerate_bootstrap_distribution")
        self.assertEqual(result["ci_method"], "percentile_fallback")
        self.assertIsNone(result["bca_low"])

    def test_constant_jackknife_fallback(self):
        """An undefined acceleration is not silently assigned an arbitrary value."""
        result = C.intervals(2., [1., 2., 3., 4.], [2., 2., 2.])
        self.assertEqual(result["fallback_reason"], "zero_jackknife_acceleration_denominator")

    def test_infinite_bias_fallback(self):
        """A point entirely outside the bootstrap distribution is explicitly flagged."""
        result = C.intervals(10., [1., 2., 3., 4.], [1., 2., 4.])
        self.assertEqual(result["fallback_reason"], "infinite_bias_correction")

    def test_invalid_bca_probability_fallback(self):
        """Invalid adjusted quantiles cannot be reported as BCa intervals."""
        with mock.patch.object(C.norm, "cdf", return_value=np.array([.9, .1])):
            result = C.intervals(2., [1., 2., 3., 4.], [1., 2., 4.])
        self.assertEqual(result["fallback_reason"], "invalid_BCa_adjusted_probabilities")

    def test_intervals_reject_nonfinite_bootstrap_or_jackknife(self):
        """Undefined resamples or jackknives are never silently dropped."""
        with self.assertRaises(ValueError): C.intervals(1., [1., np.nan], [1., 2.])
        with self.assertRaises(ValueError): C.intervals(1., [1., 2.], [1., np.nan])

    def test_sign_flip_matches_independent_product_enumeration(self):
        """Two-sided exact p-values include all assignments without plus-one correction."""
        values = np.array([1., -2., 4., 7., -3.])
        target = abs(values.mean())
        count = sum(abs(np.dot(signs, values) / len(values)) >= target - 1e-14 for signs in itertools.product([-1., 1.], repeat=len(values)))
        result = C.exact_sign_flips(values)[0]
        self.assertEqual(result["assignments"], 32)
        self.assertEqual(result["p_value"], count / 32)

    def test_sign_flip_all_same_sign_extremes(self):
        """Strictly positive differences have precisely two maximally extreme signs."""
        result = C.exact_sign_flips([1., 2., 3., 4.])[0]
        self.assertEqual(result["extreme_assignments"], 2)
        self.assertEqual(result["p_value"], 2 / 16)

    def test_sign_flip_zeros_have_probability_one(self):
        """Every sign assignment is extreme for an all-zero contrast."""
        self.assertEqual(C.exact_sign_flips([0., 0., 0.])[0]["p_value"], 1.)

    def test_sign_flip_handles_multiple_contrasts(self):
        """Vectorized enumeration does not mix contrast columns."""
        x = np.array([[1., -1.], [2., 4.], [3., -2.]])
        together = C.exact_sign_flips(x)
        for j in range(2): self.assertEqual(together[j], C.exact_sign_flips(x[:, j])[0])

    def test_sign_flip_refuses_nonfinite_support(self):
        """Exact paired tests cannot silently discard a participant."""
        with self.assertRaises(ValueError): C.exact_sign_flips([1., np.nan])

    def test_wilcoxon_ties_and_zeros_match_product_enumeration(self):
        """Conditional Wilcoxon uses averaged tied ranks and discards zeros."""
        values = np.array([0., 1., -1., 2., 3., -4.])
        x = values[values != 0]; ranks = rankdata(abs(x), method="average")
        observed = min(ranks[x > 0].sum(), ranks[x < 0].sum())
        candidates = [min(np.sum(ranks[np.array(bits, bool)]), np.sum(ranks[~np.array(bits, bool)])) for bits in itertools.product([False, True], repeat=len(x))]
        result = C.signed_rank(values)
        self.assertEqual(result["p_value"], sum(v <= observed for v in candidates) / 2 ** len(x))
        self.assertEqual(result["statistic"], observed)
        self.assertTrue(result["tied_absolute_ranks"])
        self.assertEqual(result["zeros"], 1)

    def test_wilcoxon_all_zeros(self):
        """All-zero signed ranks are explicitly defined as p=1, W=0."""
        result = C.signed_rank([0., 0., 0.])
        self.assertEqual(result["p_value"], 1.)
        self.assertEqual(result["statistic"], 0.)

    def test_checkpoint_corruption_rejected(self):
        """A sealed checkpoint detects changes to its artifact bytes."""
        C.write_new(self.path / "result.json", b"1")
        C.seal(self.path, "example", ["result.json"])
        C.validate_receipt(self.path, "example")
        (self.path / "result.json").write_bytes(b"2")
        with self.assertRaises(ValueError): C.validate_receipt(self.path, "example")

    def test_checkpoint_receipt_corruption_rejected(self):
        """The receipt itself is independently checksum protected."""
        C.seal(self.path, "example", [])
        (self.path / "example_receipt.json").write_bytes(b"{}")
        with self.assertRaises(ValueError): C.validate_receipt(self.path, "example")

    def test_checkpoint_code_binding_rejected(self):
        """Resuming under a changed implementation is refused."""
        C.seal(self.path, "example", [])
        with mock.patch.object(C, "implementation_hashes", return_value={}):
            with self.assertRaises(ValueError): C.validate_receipt(self.path, "example")


class PreparedTests(unittest.TestCase):
    """Check frozen source parity, exact support and sealed protocol parameters."""

    @classmethod
    def setUpClass(cls):
        """Load saved public sources and prepared numerical bindings once."""
        cls.data = C.load_sources()
        cls.parity = C.verify_parity(cls.data)
        cls.bindings = C.read_json(OUTPUT / "whole_clip_participant_bindings.json")["rows"]
        cls.paired = C.read_json(OUTPUT / "distance_paired_values.json")["rows"]
        cls.protocol = C.read_json(OUTPUT / "protocol.json")

    def test_all_table4_rc_rows_have_exact_parity(self):
        """All 24 production RCs reproduce within absolute 1e-12."""
        self.assertEqual(len(self.parity["table4_rows"]), 24)
        self.assertEqual(max(r["maximum_absolute_difference"] for r in self.parity["table4_rows"]), 0.)

    def test_all_252_whole_clip_summaries_have_exact_parity(self):
        """Both saved phases and SD-band summaries retain their exact point values."""
        self.assertEqual(len(self.parity["table5_rows"]), 252)
        self.assertEqual(self.parity["maximum_absolute_difference"], 0.)

    def test_all_original_recording_means_match(self):
        """All 474 saved cluster rows bind to original production repeatability reports."""
        self.assertEqual(self.parity["recording_mean_rows"], 474)
        for row in self.data["repeatability"]["participants"]:
            source = self.data["reports"][row["participant"]]["baseline_groups"][row["geometry"]]["peaks"][row["measurement"]]["by_trial"]
            self.assertEqual(row["trial_means"], [source[t]["summary"]["mean"] for t in C.BASELINES[row["geometry"]]])

    def test_height1_exact_saved_hip_medians(self):
        """The primary whole-clip medians retain their exact 12.84/12.13 displayed values."""
        for measurement, target in (("right_hip", 12.83907535640339), ("left_hip", 12.126245582833924)):
            row = next(r for r in self.parity["table5_rows"] if (r["condition"], r["phase_method"], r["metric"], r["measurement"]) == ("Height1", "peak_anchored", "MAE", measurement))
            self.assertEqual(row["saved_median"], target)

    def test_primary_rc_geometries_and_degrees_of_freedom(self):
        """Complete-baseline RCs use n20/df40 and n19/df38 without geometry pooling."""
        for row in self.parity["table4_rows"]:
            expected = (20, 40) if row["geometry"] == "straight_on" else (19, 38)
            if row["subset"] == "available_2plus" and row["geometry"] == "straight_on": expected = (21, 41)
            self.assertEqual((row["n"], row["df"]), expected)

    def test_all_primary_condition_eligibility_sets(self):
        """Missing recording and failed-condition exclusions are explicit and distinct."""
        self.assertEqual(len(self.bindings), 1764)
        for condition in C.CONDITIONS:
            rows = [r for r in self.bindings if (r["condition"], r["measurement"], r["metric"]) == (condition, "right_knee", "MAE")]
            excluded = {r["participant"] for r in rows if not r["eligible"]}
            expected = {"participant8", "participant9"} if condition.startswith("Distance") else ({"participant19"} if condition == "Baggy" else set())
            self.assertEqual(excluded, expected)

    def test_distance_exact_n19_across_all_twelve_outcomes(self):
        """The same participants pair for all six MAE/RMSE contrasts."""
        expected = [p for p in C.PARTICIPANTS if p not in {"participant8", "participant9"}]
        for measurement in C.MEASURES:
            for metric in C.METRICS:
                rows = [r for r in self.paired if (r["measurement"], r["metric"]) == (measurement, metric)]
                self.assertEqual([r["participant"] for r in rows], expected)
                self.assertTrue(all(r["fold_count"] == 3 for r in rows))

    def test_distance_saved_delta_and_fold_replay(self):
        """Paired deltas cancel matching baseline errors to floating-point tolerance."""
        pairs, folds = C.distance_bindings(self.data)
        self.assertEqual(self.paired, C.clean(pairs))
        self.assertEqual(len(folds), 684)
        self.assertLessEqual(max(r["fold_replay_absolute_difference"] for r in pairs), 1e-12)

    def test_distance_mismatched_reference_is_rejected(self):
        """A condition cannot borrow a different whole-recording reference fold."""
        import copy
        altered = copy.deepcopy(self.data)
        row = next(r for r in altered["whole"]["folds"] if r["condition"] == "Distance2" and r["phase_method"] == "peak_anchored")
        row["reference_clips"] = ["incorrect_reference"]
        with self.assertRaises(AssertionError): C.distance_bindings(altered)

    def test_folds_exclude_entire_held_out_recording(self):
        """No held-out baseline clip occurs among its reference clips."""
        for row in self.bindings:
            for fold in row["fold_bindings"]:
                self.assertNotIn(fold["held_out"], fold["reference_clips"])

    def test_partial_straight_on_baseline_is_retained(self):
        """Participant9 remains eligible with two straight-on baseline folds."""
        rows = [r for r in self.bindings if r["participant"] == "participant9" and r["condition"] == "Height1"]
        self.assertTrue(all(r["eligible"] and r["fold_count"] == 2 for r in rows))

    def test_review_marked_oblique_baseline_is_retained(self):
        """Participant2's reviewed Base5 does not silently change cohort inclusion."""
        rows = [r for r in self.paired if r["participant"] == "participant2"]
        self.assertEqual(len(rows), 12)
        self.assertTrue(all(r["near_review_flag"] for r in rows))

    def test_protocol_parameters_and_scope(self):
        """Locked seed, count, formula and primary phase are explicit."""
        self.assertEqual(self.protocol["seed"], 20261203)
        self.assertEqual(self.protocol["bootstrap_resamples"], 10000)
        self.assertEqual(self.protocol["rc_multiplier"], 2.77)
        self.assertEqual(self.protocol["primary_phase"], "peak_anchored")
        self.assertFalse(self.protocol["raw_media_required"])

    def test_public_dependencies_are_numerical_outputs_only(self):
        """No required dependency points at local diagnostics or acquisition files."""
        for name in self.protocol["required_public_dependencies"]:
            self.assertTrue(name.startswith("outputs/"))
            self.assertNotIn("diagnostics/", name)
            self.assertNotIn(Path(name).suffix.lower(), {".avi", ".trc", ".pickle", ".pkl", ".mot"})
        self.assertFalse(self.protocol["optional_local_provenance"]["required"])
        self.assertTrue(self.protocol["optional_local_provenance"]["local_only"])

    def test_historical_numerical_hashes_and_current_sources(self):
        """Public numerical receipts suffice without historical private evidence."""
        self.assertTrue(C.historical_hashes()["passed"])
        C.validate_dependencies(OUTPUT)


    @unittest.skipUnless((ROOT/'outputs/secondary_analyses/verification/input_manifest.json').is_file(), 'Private historical verification receipts are not distributed')
    def test_historical_private_receipt_bindings(self):
        """Check historical local receipt bytes only when the exact file is present."""
        name='outputs/secondary_analyses/verification/input_manifest.json'
        C.PUBLIC_RELEASE.verify_binding(name,C.PUBLIC_RELEASE.OPTION_A_OMISSIONS[name][0])

class FinalTests(unittest.TestCase):
    """Validate the actual completed tables and sealed numerical handoff."""

    @classmethod
    def setUpClass(cls):
        """Read completed result tables and original bindings."""
        cls.conditions = C.read_json(OUTPUT / "whole_clip_condition_ci.json")["rows"]
        cls.distance = C.read_json(OUTPUT / "whole_clip_far_minus_near.json")["rows"]
        cls.rc = C.read_json(OUTPUT / "table4_rc_ci.json")["rows"]
        cls.bindings = C.read_json(OUTPUT / "whole_clip_participant_bindings.json")["rows"]
        cls.paired = C.read_json(OUTPUT / "distance_paired_values.json")["rows"]
        cls.handoff = C.read_json(OUTPUT / "field_ci_handoff.json")

    def test_actual_table_counts(self):
        """Every requested condition, distance and RC row is present."""
        self.assertEqual((len(self.conditions), len(self.distance), len(self.rc)), (84, 12, 24))
        self.assertEqual(sum(r["primary"] for r in self.rc), 12)

    def test_actual_condition_point_estimates_match_saved_summaries(self):
        """All 84 condition mean/median/quartile/sign summaries match original values."""
        original = C.read_json(C.FIELD_ROOT / "whole_clip_holdout.json")["summaries"]
        for row in self.conditions:
            source = next(r for r in original if all(r[k] == row[k] for k in ("condition", "measurement", "metric", "phase_method")))
            for key in ("n", "mean", "median", "q25", "q75", "n_increased", "n_decreased", "n_tied"):
                self.assertEqual(row[key], source[key])

    def test_actual_condition_intervals_replay_from_whole_participants(self):
        """Every condition CI reproduces from the original participant clusters."""
        for row in self.conditions:
            inputs = [r for r in self.bindings if all(r[k] == row[k] for k in ("condition", "measurement", "metric")) and r["eligible"]]
            expected = C.paired_intervals([r["delta"] for r in inputs], [r["participant"] for r in inputs])
            self.assertEqual(row["intervals"], expected)

    def test_actual_distance_points_and_intervals_replay(self):
        """Twelve far-minus-near rows are source-bound, not differences of medians."""
        for row in self.distance:
            inputs = [r for r in self.paired if (r["measurement"], r["metric"]) == (row["measurement"], row["metric"])]
            values = [r["delta"] for r in inputs]
            expected = C.describe(values)
            for key, value in expected.items(): self.assertEqual(row[key], value)
            self.assertEqual(row["intervals"], C.paired_intervals(values, row["included_participants"]))

    def test_actual_all_2_to_19_sign_flip_tests_replay(self):
        """All 524,288 assignments are checked for each reported exact test."""
        vectors = [[r["delta"] for r in self.paired if (r["measurement"], r["metric"]) == (row["measurement"], row["metric"])] for row in self.distance]
        expected = C.exact_sign_flips(np.column_stack(vectors))
        for row, test in zip(self.distance, expected):
            self.assertEqual(row["sign_flip"], test)
            self.assertEqual(test["assignments"], 524288)

    def test_actual_wilcoxon_tests_replay(self):
        """Tied-rank exact test results retain the same participant differences."""
        for row in self.distance:
            values = [r["delta"] for r in self.paired if (r["measurement"], r["metric"]) == (row["measurement"], row["metric"])]
            self.assertEqual(row["wilcoxon"], C.signed_rank(values))

    def test_actual_rc_intervals_replay_from_recording_clusters(self):
        """All primary/sensitivity RC bounds reproduce from complete recording means."""
        source = C.read_json(C.FIELD_ROOT / "absolute_peak_repeatability.json")["participants"]
        for row in self.rc:
            inputs = [r for r in source if all(r[k] == row[k] for k in ("geometry", "measurement", "subset"))]
            self.assertEqual(row["intervals"], C.rc_intervals([r["trial_means"] for r in inputs], [r["participant"] for r in inputs]))
            self.assertEqual(row["parity_absolute_difference"], 0.)

    def test_actual_ci_metadata_and_fallback_accounting(self):
        """Every reported bound names its method, B and any fallback reason."""
        records = [i for r in self.conditions + self.distance for i in r["intervals"].values()] + [r["intervals"] for r in self.rc]
        self.assertEqual(len(records), 216)
        for row in records:
            self.assertEqual(row["resamples"], 10000)
            self.assertEqual(row["confidence_level"], .95)
            self.assertLessEqual(row["ci_low"], row["ci_high"])
            self.assertEqual(row["ci_method"] == "percentile_fallback", row["fallback_reason"] is not None)

    def test_handoff_checksum_and_all_artifact_bindings(self):
        """Actual sealed public handoff and every listed numerical artifact validate."""
        expected = (OUTPUT / "field_ci_handoff.sha256").read_text().split()[0]
        self.assertEqual(C.digest(OUTPUT / "field_ci_handoff.json"), expected)
        self.assertEqual(self.handoff["protocol_sha256"], C.digest(OUTPUT / "protocol.json"))
        for name, value in self.handoff["artifacts"].items(): self.assertEqual(C.digest(OUTPUT / name), value)
        self.assertEqual(self.handoff["n_distance"], 19)
        self.assertTrue(self.handoff["no_diagnostics_required"])
        C.validate_receipt(OUTPUT, "prepare"); C.validate_receipt(OUTPUT, "run")

    def test_no_integrity_logs_or_media_under_numerical_output(self):
        """Numerical output contains no diagnostic logs, fixtures, plots or integrity files."""
        for path in OUTPUT.iterdir():
            self.assertNotIn("integrity", path.name)
            self.assertNotIn(path.suffix.lower(), {".log", ".png", ".avi", ".trc", ".pickle"})

    def test_public_mode_actually_blocks_raw_and_historical_diagnostics(self):
        """Restricted mode denies private/raw reads rather than trusting metadata flags."""
        if PUBLIC:
            for name in ("diagnostics/unavailable.json", "not_present.avi", "not_present.trc", "not_present.pickle"):
                with self.assertRaises((RuntimeError, PermissionError)):
                    open(ROOT / name, "rb")


def run_suite(phase, public=False):
    """Run selected tests and save every test log only in owned diagnostics.

    Args:
        phase (str): component, unit, preflight or final.
        public (bool): Deny historical diagnostic and raw-media reads.
    Returns:
        dict: Actual run, pass, failure, error and skip counts.
    """
    global PUBLIC
    PUBLIC = public
    classes = [NumericalTests]
    if phase in {"preflight", "final"}: classes.append(PreparedTests)
    if phase == "final": classes.append(FinalTests)
    original_exists, original_is_file = Path.exists, Path.is_file
    def unavailable(path):
        """Private historical provenance is absent; owned fixtures remain usable."""
        p = Path(path).resolve()
        return p.is_relative_to(ROOT / "diagnostics") and not p.is_relative_to(OWNER / "runtime")
    def exists(path):
        """Hide private diagnostic paths during public numerical verification."""
        return False if unavailable(path) else original_exists(path)
    def is_file(path):
        """Model acquisition files and private diagnostics as absent."""
        return False if unavailable(path) or path.suffix.lower() in {".avi", ".mov", ".mp4", ".trc", ".mot", ".pickle", ".pkl"} else original_is_file(path)
    def guard(event, args):
        """Block reads of private/raw evidence in this short-lived test process."""
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)): return
        mode, flags = args[1], args[2]
        if (mode and any(c in mode for c in "wax+")) or (flags and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)): return
        path = Path(os.fsdecode(args[0])).resolve()
        if unavailable(path) or path.suffix.lower() in {".avi", ".mov", ".mp4", ".trc", ".mot", ".pickle", ".pkl"}:
            raise RuntimeError("Public numerical mode blocked private/raw read: " + str(path))
    stream = io.StringIO(); started = time.perf_counter()
    with contextlib.ExitStack() as stack:
        stack.enter_context(contextlib.redirect_stdout(stream)); stack.enter_context(contextlib.redirect_stderr(stream))
        if public:
            stack.enter_context(mock.patch.object(Path, "exists", exists)); stack.enter_context(mock.patch.object(Path, "is_file", is_file))
            sys.addaudithook(guard)
        suite = (unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test*.py", top_level_dir=str(ROOT / "tests")) if phase == "component"
                 else unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(cls) for cls in classes))
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    record = dict(phase=phase, tests_run=result.testsRun, successes=result.testsRun-len(result.failures)-len(result.errors)-len(result.skipped),
                  failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped), passed=result.wasSuccessful(),
                  public_numerical=public, historical_diagnostics_and_raw_reads_blocked=public, seconds=time.perf_counter()-started)
    suffix = str(time.time_ns())
    C.write_new(OWNER / (phase + ("_public" if public else "") + "_tests_" + suffix + ".log"), stream.getvalue().encode("utf-8"))
    C.write_json(OWNER / (phase + ("_public" if public else "") + "_tests_" + suffix + ".json"), record)
    if not record["passed"]: print(stream.getvalue(), file=sys.stderr)
    return record


def main(argv=None):
    """Run unittest phases without writing logs into numerical outputs.

    Args:
        argv (list[str] or None): Explicit arguments or process CLI.
    Returns:
        None: Prints JSON test counts and exits nonzero on failure.
    """
    global OUTPUT, OWNER
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("component", "unit", "preflight", "final"), default="final")
    parser.add_argument("--output-dir", default="outputs/validation_extensions/field_table4_table5_ci")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--public-numerical", action="store_true")
    args = parser.parse_args(argv); OUTPUT = C.resolve_output(args.output_dir)
    OWNER = C.runtime(args.run_id, OUTPUT); C.install_write_guard()
    record = run_suite(args.phase, args.public_numerical)
    print(json.dumps(record), flush=True)
    if not record["passed"]: raise SystemExit(1)




def setUpModule():
    """Initialize owned verification scratch without changing sealed artifacts."""
    from tools.secondary_analysis.assemble_publication_figures import initialize_public_tests
    initialize_public_tests(sys.modules[__name__])

if __name__ == "__main__":
    main()
