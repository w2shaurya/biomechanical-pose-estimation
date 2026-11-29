"""Numerical and missing-data checks for smartphone-only statistics."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.smartphone_experiments.analysis_common import (
    MEASUREMENTS, PHASE_GRID, cmc, icc_a1, normalize_repetition, waveform_distribution,
    waveform_error, write_new_json,
)
from src.smartphone_experiments.analyze_repeatability import analyze, summarize_baseline_group
from src.smartphone_experiments.analyze_robustness import analyze_participant


class SmartphoneStatisticsTests(unittest.TestCase):
    def test_phase_normalization_keeps_missing_gap(self):
        table = pd.DataFrame({
            "frame": np.arange(5), "time": np.arange(5, dtype=float),
            "pose_detected": [True, True, False, True, True],
            "right_knee_angle": [170.0, 120.0, np.nan, 130.0, 170.0],
        })
        rep = {"table": table, "candidate": {"peak_frame": 1}}
        uniform = normalize_repetition(rep, "right_knee", "uniform_time")
        anchored = normalize_repetition(rep, "right_knee", "peak_anchored")
        self.assertAlmostEqual(uniform[25], 120.0)
        self.assertTrue(np.isnan(uniform[50]))
        self.assertAlmostEqual(anchored[50], 120.0)
        self.assertTrue(np.isnan(anchored[60]))

    def test_baseline_sd_cmc_and_errors(self):
        curve = np.linspace(0.0, 1.0, len(PHASE_GRID))
        distribution = waveform_distribution([curve, curve + 2.0])
        self.assertAlmostEqual(distribution["mean"][50], 1.5)
        self.assertAlmostEqual(distribution["sd"][50], np.sqrt(2.0))
        self.assertEqual(int(distribution["count"][50]), 2)
        self.assertAlmostEqual(cmc([curve, curve])["value"], 1.0)
        self.assertIsNone(cmc([curve])["value"])
        errors = waveform_error(curve + 2.0, curve, distribution["sd"])
        self.assertAlmostEqual(errors["MAE"], 2.0)
        self.assertAlmostEqual(errors["RMSE"], 2.0)
        self.assertAlmostEqual(errors["outside_baseline_sd_fraction"], 1.0)

    def test_cohort_icc_uses_participants_as_targets(self):
        values = np.array([[10.0, 10.0, 10.0],
                           [20.0, 20.0, 20.0],
                           [30.0, 30.0, 30.0]])
        self.assertAlmostEqual(icc_a1(values), 1.0)
        self.assertIsNone(icc_a1(values[:2]))

    def test_missing_conditions_remain_explicit_and_json_safe(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "participant1").mkdir()
            result = analyze_participant(root, "participant1")
            self.assertTrue(result["review_flag"])
            condition = result["conditions"]["Distance1"]
            self.assertEqual(condition["status"], "missing")
            self.assertTrue(condition["review_flag"])
            self.assertIsNone(condition["methods"]["peak_anchored"]["right_knee"]["RMSE"]["mean"])
            json.dumps(result, allow_nan=False)
            repeatability = analyze(root, ["participant1"])["participant1"]
            self.assertEqual(repeatability["baseline_groups"]["45_degree"]["available_repetitions"], 0)
            self.assertTrue(repeatability["baseline_groups"]["45_degree"]["review_flag"])
            json.dumps(repeatability, allow_nan=False)

    def test_one_baseline_rep_keeps_mean_and_flags_missing_sd(self):
        rows = pd.DataFrame({
            "frame": np.arange(5), "time": np.arange(5) / 30.0,
            "pose_detected": True,
        })
        for column, _, _ in MEASUREMENTS.values():
            rows[column] = np.linspace(0.0, 20.0, 5)
        rep = {"id": 1, "candidate": {"peak_frame": 2}, "table": rows}
        trials = {
            "Base1": {"repetitions": [rep], "expected_repetitions": 2,
                      "review_flag": True, "review_reason": "1 of 2 reps accepted", "status": "available"},
            "Base2": {"repetitions": [], "expected_repetitions": 2,
                      "review_flag": True, "review_reason": "condition missing", "status": "missing"},
            "Base3": {"repetitions": [], "expected_repetitions": 2,
                      "review_flag": True, "review_reason": "condition missing", "status": "missing"},
        }
        group = summarize_baseline_group(trials, "straight_on")
        self.assertEqual(group["available_repetitions"], 1)
        self.assertTrue(group["review_flag"])
        knee = group["waveforms"]["peak_anchored"]["right_knee"]
        self.assertIsNotNone(knee["baseline_distribution"]["mean"][50])
        self.assertIsNone(knee["baseline_distribution"]["sd"][50])
        self.assertIsNone(knee["CMC"]["value"])
        json.dumps(group, allow_nan=False)

    def test_existing_json_is_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "result.json"
            self.assertEqual(write_new_json(path, {"value": 1}), "written")
            self.assertEqual(write_new_json(path, {"value": 1}), "unchanged")
            with self.assertRaises(FileExistsError):
                write_new_json(path, {"value": 2})


if __name__ == "__main__":
    unittest.main()
