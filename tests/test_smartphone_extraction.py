"""Focused tests for smartphone-only discovery and repetition extraction."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.smartphone_experiments.run_smartphone_extraction import (
    discover_participants,
    parse_condition,
    run_batch,
    segment_repetitions,
)


def trial(second_center=5.0, second_half_width=1.0, total_seconds=11.0) -> pd.DataFrame:
    fps = 30
    time = np.arange(0, total_seconds, 1 / fps)
    shape = np.zeros(len(time))
    for center, half_width in ((2.0, 1.0), (second_center, second_half_width)):
        local = np.abs(time - center) <= half_width
        shape[local] += (1 + np.cos(np.pi * (time[local] - center) / half_width)) / 2
    return pd.DataFrame({
        "frame": np.arange(len(time)),
        "time": time,
        "pose_detected": True,
        "right_knee_angle": 130 - 70 * shape,
        "left_knee_angle": 130 - 70 * shape,
        "midpoint_hip_y_px": 400 + 120 * shape,
        "midpoint_ankle_y_px": 900.0,
        "midpoint_ankle_x_px": 100.0,
        "right_hip_angle": 10 + 70 * shape,
        "left_hip_angle": 10 + 70 * shape,
        "trunk_inclination": 5 + 15 * shape,
    })


class SmartphoneExtractionTests(unittest.TestCase):
    def test_participant_filter_limits_drive_root_and_requires_requested_folders(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("participant1", "participant2", "participant3", "unrelated"):
                (root / name).mkdir()
            selected = discover_participants(root, ["participant1", "participant2"])
            self.assertEqual([path.name for path in selected], ["participant1", "participant2"])
            with self.assertRaises(FileNotFoundError):
                discover_participants(root, ["participant1", "participant4"])
            with self.assertRaises(ValueError):
                discover_participants(root / "participant1", ["participant2"])
            with self.assertRaises(ValueError):
                discover_participants("relative/path", ["participant1"])

    def test_condition_mapping_separates_baseline_geometries(self):
        self.assertEqual(parse_condition("Base1")["baseline_group"], "straight_on")
        self.assertEqual(parse_condition("Base4")["baseline_group"], "45_degree")
        self.assertEqual(parse_condition("Distance2")["camera_distance_m"], 3.5)
        self.assertEqual(parse_condition("Height1")["camera_height_m"], 0.65)
        self.assertEqual(parse_condition("Lighting2")["lighting"], "dimmer")
        self.assertIsNone(parse_condition("IMG_2621"))

    def test_batch_manifest_records_unknown_name_without_visiting_other_participants(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            (source / "participant1").mkdir(parents=True)
            (source / "participant2").mkdir()
            (source / "participant1" / "IMG_2621.MOV").write_bytes(b"")
            (source / "participant2" / "Base1.MOV").write_bytes(b"")
            with patch("src.smartphone_experiments.run_smartphone_extraction.DEFAULT_OUTPUT_ROOT", root / "out"):
                manifest = run_batch(source, ["participant1"])
            self.assertEqual(list(manifest["participants"]), ["participant1"])
            entry = manifest["participants"]["participant1"]["recordings"][0]
            self.assertEqual(entry["reason"], "unknown_condition_filename")
            self.assertEqual(len(list((root / "out" / "participant1").glob("batch_manifest_*.json"))), 1)
            self.assertFalse((root / "out" / "participant2").exists())

    def test_two_reps_with_long_rest_and_variable_speed(self):
        data = trial(second_center=8.0, second_half_width=1.5, total_seconds=13.0)
        result, summary = segment_repetitions(data)
        self.assertEqual(summary["accepted_repetitions"], 2)
        self.assertFalse(summary["review_required"])
        self.assertEqual(len(result), len(data))
        self.assertTrue(result.loc[~result["in_repetition"], "squat_depth"].isna().all())
        self.assertGreater(result["squat_depth"].max(), 0.2)

    def test_second_upright_knee_level_can_drift_without_merging_reps(self):
        data = trial()
        data.loc[data["time"] >= 3.0, ["right_knee_angle", "left_knee_angle"]] -= 15.0
        result, summary = segment_repetitions(data)
        self.assertEqual(summary["accepted_repetitions"], 2)
        accepted = [item for item in summary["candidates"] if item["accepted"]]
        self.assertLess(accepted[0]["end_frame"], accepted[1]["start_frame"])
        self.assertEqual(result["rep_id"].dropna().nunique(), 2)

    def test_missing_frame_remains_nan_inside_detected_rep(self):
        data = trial()
        missing = int(round(2.1 * 30))
        data.loc[missing, "pose_detected"] = False
        data.loc[missing, ["right_knee_angle", "left_knee_angle", "midpoint_hip_y_px"]] = np.nan
        result, summary = segment_repetitions(data)
        self.assertEqual(summary["accepted_repetitions"], 2)
        self.assertTrue(result.at[missing, "in_repetition"])
        self.assertTrue(np.isnan(result.at[missing, "squat_depth"]))
        self.assertEqual(result.at[missing, "frame"], missing)

    def test_walk_and_partial_squat_are_rejected(self):
        data = trial()
        time = data["time"].to_numpy()
        walking = np.abs(time - 8.5) <= 1.0
        pulse = np.zeros(len(time))
        pulse[walking] = (1 + np.cos(np.pi * (time[walking] - 8.5))) / 2
        data["right_knee_angle"] -= 70 * pulse
        data["left_knee_angle"] -= 70 * pulse
        data["midpoint_hip_y_px"] += 120 * pulse
        data.loc[(data["time"] >= 8.0) & (data["time"] <= 9.0), "midpoint_ankle_x_px"] += 200 * pulse[(time >= 8.0) & (time <= 9.0)]
        result, summary = segment_repetitions(data)
        self.assertEqual(summary["accepted_repetitions"], 2)
        self.assertTrue(any("ankle_motion" in item["reasons"] for item in summary["candidates"]))
        self.assertFalse(result.loc[data["time"] > 7.5, "in_repetition"].any())

        partial = trial()
        pulse = np.zeros(len(time))
        pulse[walking] = (1 + np.cos(np.pi * (time[walking] - 8.5))) / 2
        partial["right_knee_angle"] -= 25 * pulse
        partial["left_knee_angle"] -= 25 * pulse
        partial["midpoint_hip_y_px"] += 50 * pulse
        _, summary = segment_repetitions(partial)
        self.assertEqual(summary["accepted_repetitions"], 2)
        self.assertTrue(any("insufficient_knee_excursion" in item["reasons"] for item in summary["candidates"]))

    def test_count_mismatch_is_reported(self):
        data = trial()
        data = data.loc[data["time"] < 4.0].copy()
        _, summary = segment_repetitions(data)
        self.assertEqual(summary["accepted_repetitions"], 1)
        self.assertTrue(summary["review_required"])

    def test_arm_drop_after_reps_is_excluded(self):
        data = trial()
        data.loc[data["time"] > 7.0, "right_hip_angle"] = 95.0
        data.loc[data["time"] > 7.0, "trunk_inclination"] = 70.0
        result, summary = segment_repetitions(data)
        self.assertEqual(summary["accepted_repetitions"], 2)
        self.assertFalse(result.loc[data["time"] > 7.0, "in_repetition"].any())

    def test_mid_squat_start_does_not_invent_upright_baseline(self):
        data = trial().iloc[42:].reset_index(drop=True)
        _, summary = segment_repetitions(data)
        self.assertLessEqual(summary["accepted_repetitions"], 1)

    def test_short_first_upright_anchor_is_accepted_and_flagged(self):
        source = trial()
        # Three still upright frames precede a rapid descent. A later moving
        # three-frame window must not replace this actual upright anchor.
        data = pd.concat([source.iloc[:3], source.iloc[35:]], ignore_index=True)
        data["frame"] = np.arange(len(data))
        data["time"] = data["frame"] / 30.0
        result, summary = segment_repetitions(data)
        accepted = [item for item in summary["candidates"] if item["accepted"]]
        self.assertEqual(len(accepted), 2)
        self.assertEqual(accepted[0]["baseline_anchor_method"], "short_pre_descent_plateau")
        self.assertEqual((accepted[0]["baseline_start_frame"],
                          accepted[0]["baseline_end_frame"]), (0, 2))
        self.assertEqual(accepted[1]["baseline_anchor_method"], "standard_pre_descent_plateau")
        self.assertTrue(summary["review_required"])
        self.assertIn("short pre-descent upright anchor", summary["review_reasons"][0])
        self.assertEqual(result["rep_id"].dropna().nunique(), 2)

    def test_mid_descent_start_remains_rejected_with_short_search(self):
        data = trial().iloc[42:].reset_index(drop=True)
        data["frame"] = np.arange(len(data))
        data["time"] = data["frame"] / 30.0
        _, summary = segment_repetitions(data)
        first = summary["candidates"][0]
        self.assertFalse(first["accepted"])
        self.assertIn("no_pre_descent_upright_plateau", first["reasons"])


if __name__ == "__main__":
    unittest.main()
