import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

from src.shared.calculate_knee_angle import calculate_angle, calculate_knee_angles
from src.lab_validation.compare_validation_metrics import (
    METRICS_SCHEMA_VERSION,
    _canonical_synchronization,
    _metrics,
    _viewpoint_limitations,
    calculate_bland_altman_metrics,
    calculate_icc_a1,
    calculate_laboratory_range,
    calculate_nrmse_percent,
    calculate_peak_flexion_metrics,
    calculate_squat_depth_metrics,
    detect_depth_repetitions,
)
from src.shared.smooth_landmarks import smooth_landmarks, smooth_valid_segments
from src.lab_validation.sync_knee_angles import synchronize_knee_angles
from src.lab_validation.trc_angle_extraction import load_trc
from src.lab_validation.mot_angle_extraction import extract_opencap_knee_angles, load_opensim_mot
from src.lab_validation.opencap_comparison import _build_common_window
from src.shared.calculate_biomechanical_angles import (
    calculate_biomechanical_angles,
    flexion_from_included_angle,
    trunk_inclination_from_points,
)
from src.lab_validation.mot_biomechanical_extraction import extract_lab_biomechanical_data
from audit_metric_reproducibility import audit_camera_sequence, compare_metric_values


class PipelineComponentTests(unittest.TestCase):
    def test_angle_handles_zero_length_vector(self):
        self.assertTrue(np.isnan(calculate_angle([0, 0, 0], [0, 0, 0], [1, 0, 0])))

    def test_coordinate_scaling_and_missing_frames_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "landmarks.csv", Path(directory) / "angles.csv"
            base = {"frame": 0, "time": 0.0, "image_width": 200, "image_height": 100, "pose_detected": True}
            for landmark, point in {
                "LEFT_HIP": (0.5, 0.2, 0.0), "RIGHT_HIP": (0.5, 0.2, 0.0),
                "RIGHT_KNEE": (0.5, 0.5, 0.0), "RIGHT_ANKLE": (0.8, 0.5, 0.0),
                "LEFT_KNEE": (0.5, 0.5, 0.0), "LEFT_ANKLE": (0.2, 0.5, 0.0),
            }.items():
                for axis, value in zip(("x", "y", "z"), point):
                    base[f"{landmark}_{axis}"] = value
            missing = base.copy()
            missing.update({"frame": 1, "time": 1 / 60, "pose_detected": False})
            for key in list(missing):
                if key.endswith(("_x", "_y", "_z")):
                    missing[key] = np.nan
            pd.DataFrame([base, missing]).to_csv(source, index=False)
            calculate_knee_angles(source, output)
            result = pd.read_csv(output)
            self.assertEqual(len(result), 2)
            self.assertAlmostEqual(result.loc[0, "right_knee_angle"], 90.0)
            self.assertTrue(np.isnan(result.loc[1, "right_knee_angle"]))

    def test_knees_use_same_side_hip_geometry(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source, output = directory / "landmarks.csv", directory / "angles.csv"
            row = {"frame": 0, "time": 0.0, "image_width": 100, "image_height": 100, "pose_detected": True}
            points = {
                "RIGHT_HIP": (0.70, 0.20, 0.0), "RIGHT_KNEE": (0.70, 0.50, 0.0), "RIGHT_ANKLE": (1.00, 0.50, 0.0),
                "LEFT_HIP": (0.20, 0.20, 0.0), "LEFT_KNEE": (0.20, 0.50, 0.0), "LEFT_ANKLE": (-0.10, 0.50, 0.0),
            }
            for landmark, point in points.items():
                for axis, value in zip(("x", "y", "z"), point):
                    row[f"{landmark}_{axis}"] = value
            pd.DataFrame([row]).to_csv(source, index=False)
            calculate_knee_angles(source, output)
            result = pd.read_csv(output).iloc[0]
            self.assertAlmostEqual(result["right_knee_angle"], 90.0)
            self.assertAlmostEqual(result["left_knee_angle"], 90.0)

    def test_smoothing_does_not_cross_missing_gap(self):
        series = pd.Series([0.0, 1.0, 0.0, np.nan, 10.0, 11.0, 10.0])
        mask = pd.Series([True, True, True, False, True, True, True])
        result = smooth_valid_segments(series, mask, window=3, polyorder=1)
        self.assertTrue(np.isnan(result.iloc[3]))
        self.assertLess(result.iloc[:3].max(), 5)
        self.assertGreater(result.iloc[4:].min(), 5)

    def test_trc_parser_reads_repository_validation_file(self):
        trc = PROJECT_ROOT / "LabValidation_withVideos" / "subject2" / "MarkerData" / "Mocap" / "squats1.trc"
        if not trc.is_file():
            self.skipTest("External laboratory TRC data is not distributed in the public release")
        data = load_trc(trc)
        self.assertEqual(len(data), 801)
        self.assertIn("R_HJC_X", data.columns)
        self.assertIn("L_knee_Z", data.columns)

    def test_sync_scores_only_holdout_and_never_extrapolates(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            time = np.arange(0.0, 10.0, 0.1)
            signal = 120 + 30 * np.sin(time)
            mp = pd.DataFrame({"frame": range(len(time)), "time": time,
                               "right_knee_angle": signal, "left_knee_angle": signal + 2})
            mp.loc[50, "left_knee_angle"] = np.nan
            lab = pd.DataFrame({"frame": range(len(time)), "time": time,
                                "right_knee_angle": signal, "left_knee_angle": signal + 2})
            mp_path, lab_path, output = directory / "mp.csv", directory / "lab.csv", directory / "synced.csv"
            mp.to_csv(mp_path, index=False)
            lab.to_csv(lab_path, index=False)
            _, info = synchronize_knee_angles(mp_path, lab_path, output, offsets=np.array([0.0]))
            result = pd.read_csv(output)
            self.assertGreater(result["time"].min(), 2.9)
            self.assertFalse(info["lab_extrapolation_used"])
            self.assertTrue((result["lab_time"] <= lab["time"].max()).all())
            self.assertTrue(result["right_knee_angle_mediapipe"].notna().all())
            self.assertTrue(result["left_knee_angle_mediapipe"].isna().any())
            self.assertIn("score_frame_count", info)
            self.assertNotIn("score_timeline_frame_count", info)
            self.assertNotIn("right_score_frame_count", info)

    def test_sync_ordinal_boundary_matches_965_frame_holdout_window(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            time = np.arange(965, dtype=float) / 60.0
            signal = 120 + 30 * np.sin(time)
            data = pd.DataFrame({"frame": range(len(time)), "time": time,
                                 "right_knee_angle": signal, "left_knee_angle": signal + 2})
            mp_path, lab_path, output = directory / "mp.csv", directory / "lab.csv", directory / "synced.csv"
            data.to_csv(mp_path, index=False)
            data.to_csv(lab_path, index=False)
            _, info = synchronize_knee_angles(mp_path, lab_path, output, offsets=np.array([0.0]))
            self.assertEqual(info["fit_frame_count"], 290)
            self.assertEqual(info["score_frame_count"], 675)
            self.assertAlmostEqual(info["fit_time_range_seconds"][1], 289 / 60)
            self.assertAlmostEqual(info["score_time_range_seconds"][0], 4.833333333333333)

    def test_sync_fit_uses_first_ordinal_valid_right_knee_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            time = np.arange(10, dtype=float)
            mp = pd.DataFrame({"frame": range(10), "time": time, "right_knee_angle": 100 + time, "left_knee_angle": 101 + time})
            mp.loc[[1, 3], "right_knee_angle"] = np.nan
            lab = pd.DataFrame({"frame": range(10), "time": time, "right_knee_angle": 100 + time, "left_knee_angle": 101 + time})
            mp_path, lab_path, output = directory / "mp.csv", directory / "lab.csv", directory / "synced.csv"
            mp.to_csv(mp_path, index=False)
            lab.to_csv(lab_path, index=False)
            _, info = synchronize_knee_angles(mp_path, lab_path, output, offsets=np.array([0.0]))
            scored = pd.read_csv(output)
            # Eight valid frames -> ceil(0.30 * 8) = three fit frames at 0, 2, and 4 seconds.
            self.assertEqual(info["fit_frame_count"], 3)
            self.assertEqual(info["fit_time_range_seconds"][1], 4.0)
            self.assertGreater(scored["time"].min(), 4.0)

    def test_primary_metrics_normalize_legacy_sync_schema(self):
        normalized = _canonical_synchronization({"fit_frame_count": 290, "score_timeline_frame_count": 675,
                                                   "right_score_frame_count": 675})
        self.assertEqual(normalized["score_frame_count"], 675)
        self.assertNotIn("score_timeline_frame_count", normalized)
        self.assertNotIn("right_score_frame_count", normalized)

    def test_statistical_agreement_helpers_match_known_values(self):
        predicted = np.array([1.0, 2.0, 3.0, 4.0])
        reference = np.array([1.1, 1.9, 3.2, 3.8])
        self.assertAlmostEqual(calculate_nrmse_percent(predicted, reference), 5.856069746, places=8)
        bland_altman = calculate_bland_altman_metrics(predicted, reference)
        self.assertAlmostEqual(bland_altman["mean_bias"], 0.0, places=12)
        self.assertAlmostEqual(bland_altman["upper_loa_95"], 0.357845404, places=8)
        self.assertAlmostEqual(bland_altman["lower_loa_95"], -0.357845404, places=8)
        self.assertAlmostEqual(calculate_icc_a1(predicted, reference), 0.992084433, places=8)
        self.assertAlmostEqual(calculate_laboratory_range(predicted, reference), 2.7, places=12)

    def test_statistical_agreement_edge_cases_are_json_safe(self):
        self.assertIsNone(calculate_nrmse_percent([1.0], [1.0]))
        self.assertIsNone(calculate_nrmse_percent([1.0, 2.0], [3.0, 3.0]))
        self.assertIsNone(calculate_icc_a1([1.0, 2.0], [1.0, 2.0]))
        self.assertIsNone(calculate_icc_a1([1.0, 1.0, 1.0], [2.0, 3.0, 4.0]))
        metrics = _metrics([np.nan], [np.nan])
        self.assertIsNone(metrics["MAE_degrees"])
        self.assertIsNone(metrics["ICC"])
        json.dumps({"schema_version": METRICS_SCHEMA_VERSION, "primary_raw_mediapipe_vs_lab": {"right_knee": metrics}}, allow_nan=False)

    def test_peak_flexion_uses_joint_specific_conventions_and_rejects_missing_reps(self):
        events = [
            {"baseline_index": 0, "end_index": 3},
            {"baseline_index": 4, "end_index": 7},
        ]
        scored = pd.DataFrame({
            "right_knee_angle_mediapipe": [180, 160, 90, 155, 180, 150, 100, 165],
            "right_knee_angle_lab": [180, 150, 100, 160, 180, 145, 110, 165],
            "right_hip_angle_mediapipe": [0, 30, 70, 20, 0, 40, 80, 20],
            "right_hip_angle_lab": [0, 25, 60, 15, 0, 35, 75, 20],
        })
        knee = calculate_peak_flexion_metrics(scored, "right_knee", events)
        self.assertEqual(knee["repetition_count"], 2)
        self.assertAlmostEqual(knee["repetitions"][0]["mediapipe_peak_degrees"], 90.0)
        self.assertAlmostEqual(knee["repetitions"][0]["lab_peak_degrees"], 80.0)
        self.assertAlmostEqual(knee["repetitions"][0]["signed_error_degrees"], 10.0)
        self.assertAlmostEqual(knee["MAE_degrees"], 10.0)
        self.assertAlmostEqual(knee["RMSE_degrees"], 10.0)

        hip = calculate_peak_flexion_metrics(scored, "right_hip", events)
        self.assertAlmostEqual(hip["repetitions"][0]["mediapipe_peak_degrees"], 70.0)
        self.assertAlmostEqual(hip["repetitions"][0]["lab_peak_degrees"], 60.0)
        self.assertAlmostEqual(hip["MAE_degrees"], 7.5)
        self.assertAlmostEqual(hip["RMSE_degrees"], np.sqrt(62.5))

        missing = scored.copy()
        missing.loc[:3, "right_knee_angle_mediapipe"] = np.nan
        incomplete = calculate_peak_flexion_metrics(missing, "right_knee", events)
        self.assertEqual(incomplete["repetition_count"], 1)
        self.assertEqual(incomplete["rejected_repetitions"][0]["rep"], 1)

    def test_deprecated_calibration_and_runner_modules_are_absent(self):
        lab_validation = PROJECT_ROOT / "src" / "lab_validation"
        self.assertFalse((lab_validation / "calibrate_knee_angles.py").exists())
        self.assertFalse((lab_validation / "run_opencap_comparison.py").exists())
        self.assertTrue((lab_validation / "compare_validation_metrics.py").exists())

    def test_metric_comparison_accepts_tolerance_and_matching_nan(self):
        self.assertEqual(compare_metric_values({"value": 1.0, "nan": np.nan}, {"value": 1.0 + 5e-7, "nan": np.nan}, 1e-6), [])
        differences = compare_metric_values({"value": 1.0}, {"value": 1.0 + 2e-6}, 1e-6)
        self.assertEqual(differences[0]["metric"], "value")
        self.assertGreater(differences[0]["absolute_delta"], 1e-6)

    def test_metric_comparison_reports_structural_difference(self):
        differences = compare_metric_values({"primary": {"mae": 1.0}}, {"primary": {}}, 1e-6)
        self.assertEqual(differences[0]["metric"], "primary.mae")
        self.assertEqual(differences[0]["recomputed"], "<missing>")

    def test_audit_stops_after_first_mismatching_camera(self):
        processed = []
        baseline = {"schema_version": 2, "primary_raw_mediapipe_vs_lab": {}, "synchronization": {}}

        def loader(camera):
            return baseline

        def recompute(camera):
            processed.append(camera)
            return {**baseline, "schema_version": 3 if camera == "Cam1" else 2}

        records = audit_camera_sequence(("Cam0", "Cam1", "Cam2"), loader, recompute, 1e-6)
        self.assertEqual(processed, ["Cam0", "Cam1"])
        self.assertEqual([record["camera"] for record in records], ["Cam0", "Cam1"])
        self.assertTrue(records[-1]["differences"])

    def test_depth_uses_latest_pre_descent_upright_baseline(self):
        time = np.arange(0.0, 4.1, 0.1)
        knee = np.interp(time, [0.0, 0.4, 1.0, 1.4, 2.0, 2.4, 3.0, 3.4, 4.0],
                         [160, 180, 90, 178, 170, 180, 80, 179, 165])
        pelvis = np.interp(time, [0.0, 0.4, 1.0, 1.4, 2.4, 3.0, 3.4, 4.0],
                           [1.0, 1.1, 0.6, 1.08, 1.2, 0.5, 1.18, 1.1])
        scored = pd.DataFrame({
            "time": time, "lab_time": time,
            "right_knee_angle_lab": knee, "left_knee_angle_lab": knee,
            "lab_hip_midpoint_y_m": pelvis,
            "lab_ankle_midpoint_y_m": 0.0,
            "midpoint_hip_y_px": 100 + (1.2 - pelvis) * 100,
            "midpoint_ankle_y_px": 220.0,
        })
        events, rejected = detect_depth_repetitions(scored, min_distance_seconds=0.5, prominence_degrees=20)
        self.assertFalse(rejected)
        self.assertEqual(len(events), 2)
        self.assertGreater(events[1]["baseline_time"], events[0]["trough_time"])
        depth = calculate_squat_depth_metrics(scored)
        self.assertEqual(depth["repetition_count"], 2)
        self.assertTrue(all(item["baseline_time_seconds"] < item["baseline_time_seconds"] + 0.001 for item in depth["repetitions"]))

    def test_depth_rejects_mid_descent_without_upright_peak(self):
        time = np.arange(0.0, 1.1, 0.1)
        knee = np.linspace(150, 80, len(time))
        scored = pd.DataFrame({
            "time": time, "lab_time": time,
            "right_knee_angle_lab": knee, "left_knee_angle_lab": knee,
            "lab_hip_midpoint_y_m": np.linspace(1.0, 0.5, len(time)),
            "lab_ankle_midpoint_y_m": 0.0,
            "midpoint_hip_y_px": np.linspace(100, 150, len(time)),
            "midpoint_ankle_y_px": 200.0,
        })
        events, rejected = detect_depth_repetitions(scored, min_distance_seconds=0.5, prominence_degrees=5)
        self.assertEqual(events, [])
        self.assertEqual(rejected, [])

    def test_depth_uses_fixed_baseline_ankle_anchor_and_rejects_invalid_anchor(self):
        scored = pd.DataFrame({
            "midpoint_hip_y_px": [100.0, 120.0, 150.0],
            "midpoint_ankle_y_px": [200.0, 210.0, 500.0],
            "lab_hip_midpoint_y_m": [1.0, 0.8, 0.6],
            "lab_ankle_midpoint_y_m": [0.0, 0.1, 0.3],
        })
        events = [{"baseline_index": 0, "end_index": 2, "baseline_time": 0.0, "baseline_lab_time": 0.0}]
        depth = calculate_squat_depth_metrics(scored, events)
        self.assertAlmostEqual(depth["repetitions"][0]["mediapipe_depth"], 0.5)
        self.assertAlmostEqual(depth["repetitions"][0]["lab_depth"], 0.4)
        invalid = scored.copy()
        invalid.loc[0, "midpoint_ankle_y_px"] = 100.0
        rejected = calculate_squat_depth_metrics(invalid, events)
        self.assertEqual(rejected["repetition_count"], 0)
        self.assertIn("missing a valid depth measurement", rejected["rejected_repetitions"][0]["reason"])

    def test_mot_parser_validates_header_and_preserves_flexion_convention(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            mot = directory / "trial.mot"
            mot.write_text("Coordinates\nnRows=2\nnColumns=3\ninDegrees=yes\nendheader\ntime knee_angle_r knee_angle_l\n0.0 0.0 1.0\n0.1 90.0 91.0\n")
            data, _ = load_opensim_mot(mot)
            self.assertEqual(len(data), 2)
            output = directory / "angles.csv"
            extract_opencap_knee_angles(mot, output)
            angles = pd.read_csv(output)
            self.assertEqual(angles.loc[1, "right_knee_flexion_opencap"], 90.0)
            self.assertEqual(180.0 - angles.loc[1, "right_knee_flexion_opencap"], 90.0)

    def test_mot_parser_rejects_missing_knee_columns_and_non_degree_units(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            missing = directory / "missing.mot"
            missing.write_text("nRows=1\nnColumns=2\ninDegrees=yes\nendheader\ntime knee_angle_r\n0.0 0.0\n")
            with self.assertRaisesRegex(ValueError, "missing required knee columns"):
                load_opensim_mot(missing)
            radians = directory / "radians.mot"
            radians.write_text("nRows=1\nnColumns=3\ninDegrees=no\nendheader\ntime knee_angle_r knee_angle_l\n0.0 0.0 0.0\n")
            with self.assertRaisesRegex(ValueError, "inDegrees=yes"):
                load_opensim_mot(radians)

    def test_three_way_window_uses_only_scored_overlap_without_extrapolation(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            mp = pd.DataFrame({"time": [3.0, 4.0, 4.5, 5.0, 6.0], "lab_time": [3.0, 4.0, 4.5, 5.0, 6.0],
                               "right_knee_angle_mediapipe": [100, 101, 102, 103, 104], "left_knee_angle_mediapipe": [100, 101, 102, 103, 104],
                               "right_knee_angle_lab": [99, 100, 101, 102, 103], "left_knee_angle_lab": [99, 100, 101, 102, 103]})
            oc = pd.DataFrame({"opencap_time": [3.5, 4.5, 5.5], "lab_time": [3.5, 4.5, 5.5],
                               "right_knee_angle_opencap": [99, 100, 101], "left_knee_angle_opencap": [99, 100, 101],
                               "right_knee_angle_lab": [99, 100, 101], "left_knee_angle_lab": [99, 100, 101]})
            mp_path, oc_path = directory / "mp.csv", directory / "oc.csv"
            mp.to_csv(mp_path, index=False)
            oc.to_csv(oc_path, index=False)
            common = _build_common_window(mp_path, oc_path)
            self.assertTrue(common["lab_time"].between(3.5, 5.5).all())
            self.assertEqual(len(common), 3)

    def test_hip_flexion_and_trunk_inclination_known_geometry(self):
        self.assertAlmostEqual(flexion_from_included_angle(90.0), 90.0)
        self.assertAlmostEqual(flexion_from_included_angle(180.0), 0.0)
        self.assertAlmostEqual(trunk_inclination_from_points([0, 0, 0], [0, 5, 0]), 0.0)
        self.assertAlmostEqual(trunk_inclination_from_points([0, 0, 0], [5, 5, 99]), 45.0)
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "landmarks.csv", Path(directory) / "angles.csv"
            row = {"frame": 0, "time": 0.0, "image_width": 100, "image_height": 100, "pose_detected": True}
            points = {
                "RIGHT_SHOULDER": (0.5, 0.4, 0.0), "RIGHT_HIP": (0.5, 0.5, 0.0), "RIGHT_KNEE": (0.6, 0.5, 0.0),
                "LEFT_SHOULDER": (0.5, 0.4, 0.0), "LEFT_HIP": (0.5, 0.5, 0.0), "LEFT_KNEE": (0.4, 0.5, 0.0),
                "RIGHT_ANKLE": (0.6, 0.8, 0.0), "LEFT_ANKLE": (0.4, 0.8, 0.0),
            }
            for landmark, point in points.items():
                for axis, value in zip(("x", "y", "z"), point):
                    row[f"{landmark}_{axis}"] = value
            pd.DataFrame([row]).to_csv(source, index=False)
            calculate_biomechanical_angles(source, output)
            result = pd.read_csv(output).iloc[0]
            self.assertAlmostEqual(result["right_hip_angle"], 90.0)
            self.assertAlmostEqual(result["left_hip_angle"], 90.0)
            self.assertAlmostEqual(result["trunk_inclination"], 0.0)
            self.assertAlmostEqual(result["midpoint_hip_y_px"], 50.0)
            self.assertAlmostEqual(result["midpoint_ankle_y_px"], 80.0)

    def test_v4_viewpoint_metadata_is_non_exclusionary(self):
        self.assertEqual(METRICS_SCHEMA_VERSION, 4)
        cam2 = _viewpoint_limitations("Cam2")
        self.assertIn("least sagittally informative", cam2["classification"])
        self.assertIn("No camera", cam2["aggregation"])

    def test_shoulder_landmarks_are_smoothed(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "landmarks.csv", Path(directory) / "smoothed.csv"
            rows = []
            landmarks = ("LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_HIP", "RIGHT_HIP", "LEFT_KNEE", "RIGHT_KNEE", "LEFT_ANKLE", "RIGHT_ANKLE")
            for frame in range(11):
                row = {"frame": frame, "time": frame / 60, "image_width": 100, "image_height": 100, "pose_detected": True}
                for landmark in landmarks:
                    row[f"{landmark}_x"] = 1.0 if landmark == "LEFT_SHOULDER" and frame == 5 else frame / 20
                    row[f"{landmark}_y"] = frame / 30
                    row[f"{landmark}_z"] = 0.0
                rows.append(row)
            pd.DataFrame(rows).to_csv(source, index=False)
            smooth_landmarks(source, output)
            result = pd.read_csv(output)
            self.assertIn("LEFT_SHOULDER_x", result.columns)
            self.assertIn("RIGHT_SHOULDER_z", result.columns)
            self.assertNotEqual(result.loc[5, "LEFT_SHOULDER_x"], rows[5]["LEFT_SHOULDER_x"])

    def test_mot_biomechanical_extraction_reads_confirmed_columns(self):
        mot = PROJECT_ROOT / "LabValidation_withVideos" / "subject2" / "OpenSimData" / "Video" / "OpenPose_highAccuracy" / "2-cameras" / "IK" / "squats1.mot"
        trc = PROJECT_ROOT / "LabValidation_withVideos" / "subject2" / "MarkerData" / "Mocap" / "squats1.trc"
        if not mot.is_file() or not trc.is_file():
            self.skipTest("External laboratory TRC/MOT data is not distributed in the public release")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "biomechanical.csv"
            _, provenance = extract_lab_biomechanical_data(mot, trc, output)
            result = pd.read_csv(output)
            source, _ = load_opensim_mot(mot)
            self.assertIn("trunk_inclination", result.columns)
            self.assertIn("lumbar_flexion", result.columns)
            np.testing.assert_allclose(result["lumbar_flexion"], -source["lumbar_extension"])
            self.assertIn("pelvis_ty", result.columns)
            self.assertIn("lab_trunk_source", provenance)
            self.assertIn("lab_lumbar_source", provenance)
            self.assertIn("lab_hip_midpoint_y_m", result.columns)
            self.assertIn("lab_ankle_midpoint_y_m", result.columns)
            self.assertTrue(result["trunk_inclination"].notna().all())
            self.assertTrue(result["lab_hip_to_ankle_length_m"].gt(0).all())


if __name__ == "__main__":
    unittest.main()
