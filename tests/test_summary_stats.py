"""Standalone extractor checks using synthetic reports and temporary files only."""

import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "src/smartphone_experiments/extract_summary_stats.py"
SPEC = importlib.util.spec_from_file_location("publication_extractor", SCRIPT)
extractor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(extractor)


def reports():
    repeatability = {
        "schema_version": 1, "analysis_type": "intrasession_repeatability",
        "participant": "participant1", "baseline_groups": {}, "cohort_peak_icc": {},
    }
    robustness = {
        "schema_version": 1, "analysis_type": "environmental_robustness",
        "participant": "participant1", "conditions": {},
    }
    for index, geometry in enumerate(extractor.GEOMETRIES):
        group = {
            "baseline_trials": [f"Base{index * 3 + n}" for n in (1, 2, 3)],
            "expected_repetitions": 6, "available_repetitions": 6,
            "review_flag": False, "review_reason": None, "waveforms": {}, "peaks": {},
        }
        for normalization in extractor.NORMALIZATIONS:
            group["waveforms"][normalization] = {
                measurement: {
                    "unit": "ratio" if measurement == "squat_depth" else "degrees",
                    "CMC": {"value": 0.8765432109876543 - index,
                            "repetition_count": 6, "phase_point_count": 101, "reason": None},
                    "review_flag": False, "review_reason": None,
                    "baseline_distribution": {"mean": [1.0, 2.0]},
                } for measurement in extractor.MEASUREMENTS
            }
        for measurement in extractor.MEASUREMENTS:
            group["peaks"][measurement] = {
                "unit": "ratio" if measurement == "squat_depth" else "degrees",
                "all_baseline_repetitions": {"mean": 123.45678901234567 + index,
                                             "sd": 0.0, "count": 6},
                "review_flag": False, "review_reason": None, "by_trial": {},
            }
        repeatability["baseline_groups"][geometry] = group
        repeatability["cohort_peak_icc"][geometry] = {
            measurement: {"ICC_A1": -0.25, "participant_count": 20 - index,
                          "excluded_participants": {"participant9": "missing baseline"}}
            for measurement in extractor.MEASUREMENTS
        }
        robustness["conditions"]["Lighting1" if index == 0 else "Distance1"] = {
            "baseline_group": geometry, "status": "available",
            "accepted_repetitions": 2, "expected_repetitions": 2, "baseline_repetitions": 6,
            "review_flag": False, "review_reason": None,
            "methods": {
                normalization: {
                    measurement: {
                        "unit": "ratio" if measurement == "squat_depth" else "degrees",
                        "review_flag": False, "review_reason": None,
                        **{metric: {"mean": 0.12345678901234567 + index, "count": 2, "sd": 0.0}
                           for metric in extractor.ERROR_METRICS},
                        "by_repetition": [{"MAE": 999.0}],
                    } for measurement in extractor.MEASUREMENTS
                } for normalization in extractor.NORMALIZATIONS
            },
        }
    return repeatability, robustness


class SummaryStatsTests(unittest.TestCase):
    def setUp(self):
        self.repeatability, self.robustness = reports()

    def extract(self):
        return extractor.extract_participant(
            self.repeatability, self.robustness, Path("repeatability.json"), Path("robustness.json"),
        )

    def test_exact_values_context_and_geometry_separation_without_source_mutation(self):
        before = copy.deepcopy((self.repeatability, self.robustness))
        result = self.extract()
        for geometry in extractor.GEOMETRIES:
            source = self.repeatability["baseline_groups"][geometry]
            reliability = result["reliability"][geometry]
            self.assertEqual(reliability["baseline_trials"], source["baseline_trials"])
            for method in extractor.NORMALIZATIONS:
                for measurement in extractor.MEASUREMENTS:
                    self.assertEqual(
                        reliability["normalizations"][method][measurement]["CMC"],
                        source["waveforms"][method][measurement]["CMC"],
                    )
            peak = result["kinematics"][geometry]["right_knee"]
            self.assertEqual(peak["mean"], source["peaks"]["right_knee"]["all_baseline_repetitions"]["mean"])
        self.assertNotEqual(result["kinematics"]["straight_on"], result["kinematics"]["45_degree"])
        for condition, source in self.robustness["conditions"].items():
            output = result["environmental_error"][condition]
            self.assertEqual(output["baseline_group"], source["baseline_group"])
            for method in extractor.NORMALIZATIONS:
                for measurement in extractor.MEASUREMENTS:
                    for metric in extractor.ERROR_METRICS:
                        self.assertEqual(output["methods"][method][measurement][metric], {
                            key: source["methods"][method][measurement][metric][key]
                            for key in ("mean", "count")
                        })
        self.assertEqual((self.repeatability, self.robustness), before)
        self.assertNotIn("by_repetition", json.dumps(result))
        self.assertNotIn("baseline_distribution", json.dumps(result))

    def test_nulls_review_reasons_and_zero_counts_are_retained(self):
        waveform = self.repeatability["baseline_groups"]["straight_on"]["waveforms"]["peak_anchored"]["right_knee"]
        waveform["CMC"].update(value=None, reason="undefined CMC")
        waveform.update(review_flag=True, review_reason="review baseline")
        peak = self.repeatability["baseline_groups"]["45_degree"]["peaks"]["squat_depth"]
        peak["all_baseline_repetitions"] = {"mean": None, "sd": None, "count": 0}
        condition = self.robustness["conditions"]["Lighting1"]
        condition.update(accepted_repetitions=0, review_flag=True, review_reason="0 of 2 accepted")
        for measurements in condition["methods"].values():
            for measurement in measurements.values():
                for metric in extractor.ERROR_METRICS:
                    measurement[metric].update(mean=None, count=0)
        result = self.extract()
        copied = result["reliability"]["straight_on"]["normalizations"]["peak_anchored"]["right_knee"]
        self.assertIsNone(copied["CMC"]["value"])
        self.assertEqual(copied["CMC"]["reason"], "undefined CMC")
        self.assertTrue(copied["review_flag"])
        self.assertEqual(result["kinematics"]["45_degree"]["squat_depth"]["count"], 0)
        copied = result["environmental_error"]["Lighting1"]
        self.assertEqual(copied["review_reason"], "0 of 2 accepted")
        self.assertEqual(copied["methods"]["uniform_time"]["left_hip"]["RMSE"], {"mean": None, "count": 0})
        json.dumps(result, allow_nan=False)

    def test_missing_key_reports_file_and_json_path(self):
        del self.repeatability["baseline_groups"]["straight_on"]["peaks"]["right_knee"]["all_baseline_repetitions"]["sd"]
        with self.assertRaisesRegex(extractor.InputError, r"repeatability.json: .*all_baseline_repetitions.*sd"):
            self.extract()

    def test_nonnumeric_scalar_and_boolean_are_rejected(self):
        for value in ("0.9", True, float("inf")):
            with self.subTest(value=value):
                self.repeatability["baseline_groups"]["straight_on"]["waveforms"]["peak_anchored"]["right_knee"]["CMC"]["value"] = value
                with self.assertRaisesRegex(extractor.InputError, r"repeatability.json: .*CMC.*value"):
                    self.extract()

    def test_report_loading_rejects_invalid_json_nonfinite_and_wrong_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "repeatability.json"
            for content in ("{", '{"x": NaN}', '{"x": 1e999}', json.dumps({**self.repeatability, "participant": "participant2"})):
                with self.subTest(content=content[:40]):
                    path.write_text(content, encoding="utf-8")
                    with self.assertRaisesRegex(extractor.InputError, r"repeatability.json: \$"):
                        extractor._load(path, "participant1", "intrasession_repeatability")

    def test_full_cohort_order_and_identical_icc_check(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for participant in extractor.PARTICIPANTS:
                directory = root / participant
                directory.mkdir()
                for name, report in (("repeatability.json", self.repeatability), ("robustness.json", self.robustness)):
                    (directory / name).write_text(json.dumps({**report, "participant": participant}), encoding="utf-8")
            cohort, participants = extractor.build_summaries(root)
            self.assertEqual(cohort, self.repeatability["cohort_peak_icc"])
            self.assertEqual(list(participants), list(extractor.PARTICIPANTS))
            path = root / "participant21/repeatability.json"
            report = json.loads(path.read_text(encoding="utf-8"))
            report["cohort_peak_icc"]["straight_on"]["right_knee"]["ICC_A1"] = 0.5
            path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(extractor.InputError, r"participant21.*repeatability.json: .*cohort_peak_icc.*differs"):
                extractor.build_summaries(root)

    def test_outputs_are_exact_and_existing_directory_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "publication_summary"
            cohort = self.repeatability["cohort_peak_icc"]
            participants = {"participant1": self.extract()}
            extractor.write_summaries(destination, cohort, participants)
            before = {p.name: p.read_bytes() for p in destination.iterdir()}
            self.assertEqual(set(before), {"cohort_icc_results.json", "participant_metrics.json"})
            self.assertEqual(json.loads(before["cohort_icc_results.json"]), cohort)
            self.assertEqual(json.loads(before["participant_metrics.json"]), participants)
            with self.assertRaises(FileExistsError):
                extractor.write_summaries(destination, {}, {})
            self.assertEqual(before, {p.name: p.read_bytes() for p in destination.iterdir()})
            empty = Path(temporary) / "existing_empty"
            empty.mkdir()
            with self.assertRaises(FileExistsError):
                extractor.write_summaries(empty, cohort, participants)
            self.assertEqual(list(empty.iterdir()), [])

    def test_serialization_failure_creates_nothing(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "publication_summary"
            with self.assertRaises(ValueError):
                extractor.write_summaries(destination, {}, {"value": float("nan")})
            self.assertFalse(destination.exists())

    def test_file_creation_is_exclusive(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "publication_summary"
            with patch.object(Path, "open", side_effect=FileExistsError("racing writer")) as opened:
                with self.assertRaises(FileExistsError):
                    extractor.write_summaries(destination, {}, {})
            self.assertEqual(opened.call_args.args[0], "x")


if __name__ == "__main__":
    unittest.main()
