import json
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(PROJECT_ROOT / "tools"))

from aggregate_camera_metrics_v4 import build_camera_grouped_summary, load_metrics_records, write_camera_grouped_summary


def _degree_metrics(mae=10.0):
    return {
        "MAE_degrees": mae,
        "RMSE_degrees": mae + 1.0,
        "nRMSE_percent": mae + 2.0,
        "correlation": 0.8,
        "ICC": 0.7,
        "mean_bias_degrees": -mae,
        "upper_loa_95_degrees": -mae + 2.0,
        "lower_loa_95_degrees": -mae - 2.0,
        "frame_count": 20,
    }


def _metrics_document(subject, camera, knee_mae=10.0, hip_mae=20.0, lumbar_mae=30.0):
    primary = {
        "right_knee": _degree_metrics(knee_mae),
        "left_knee": _degree_metrics(knee_mae + 0.5),
        "right_hip": _degree_metrics(hip_mae),
        "left_hip": _degree_metrics(hip_mae + 0.5),
        "trunk_inclination": _degree_metrics(15.0),
        "squat_depth": {
            "MAE": 0.1,
            "RMSE": 0.2,
            "nRMSE_percent": 20.0,
            "correlation": 0.6,
            "ICC": 0.5,
            "mean_bias": -0.1,
            "upper_loa_95": 0.0,
            "lower_loa_95": -0.2,
            "repetition_count": 2,
        },
    }
    for measurement in ("right_knee", "left_knee", "right_hip", "left_hip"):
        primary[measurement]["peak_flexion_error"] = {
            "repetition_count": 2,
            "MAE_degrees": primary[measurement]["MAE_degrees"] + 3.0,
            "RMSE_degrees": primary[measurement]["RMSE_degrees"] + 3.0,
        }
    return {
        "schema_version": 4,
        "subject": subject,
        "camera": camera,
        "movement": "squats1",
        "primary_raw_mediapipe_vs_lab": primary,
        "supplementary_mediapipe_vs_lab": {
            "lumbar_flexion_proxy": {"metrics": _degree_metrics(lumbar_mae)}
        },
    }


class CameraAggregationV4Tests(unittest.TestCase):
    def _write(self, root, document, nested="nested"):
        destination = Path(root) / nested / document["subject"] / document["camera"] / "metrics.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(document), encoding="utf-8")

    def test_recursive_schema_v4_discovery_normalizes_all_measurements(self):
        with tempfile.TemporaryDirectory() as directory:
            self._write(directory, _metrics_document("subject2", "Cam2"))
            records = load_metrics_records(Path(directory), "squats1")
            self.assertEqual(len(records), 1)
            measurements = records[0]["measurements"]
            self.assertEqual(len(measurements), 11)
            self.assertEqual(measurements["squat_depth"]["MAE"], 0.1)
            self.assertEqual(measurements["lumbar_flexion_proxy"]["MAE"], 30.0)

    def test_missing_required_metric_field_fails_clearly(self):
        with tempfile.TemporaryDirectory() as directory:
            document = _metrics_document("subject2", "Cam2")
            del document["primary_raw_mediapipe_vs_lab"]["right_knee"]["ICC"]
            self._write(directory, document)
            with self.assertRaisesRegex(ValueError, "right_knee.ICC"):
                load_metrics_records(Path(directory), "squats1")

    def test_subject_balanced_finite_means_and_unavailable_peak_statistics(self):
        with tempfile.TemporaryDirectory() as directory:
            first = _metrics_document("subject2", "Cam0", knee_mae=10.0)
            second = _metrics_document("subject3", "Cam0", knee_mae=30.0)
            second["primary_raw_mediapipe_vs_lab"]["right_knee"]["ICC"] = None
            self._write(directory, first)
            self._write(directory, second)
            summary = build_camera_grouped_summary(load_metrics_records(Path(directory), "squats1"), "squats1")
            measurements = {entry["measurement"]: entry for entry in summary["by_camera"]["Cam0"]["measurements"]}
            right_knee = measurements["right_knee"]
            self.assertEqual(right_knee["subject_count"], 2)
            self.assertEqual(right_knee["mean_subject_MAE"], 20.0)
            self.assertEqual(right_knee["subject_count_ICC"], 1)
            peak = measurements["right_knee_peak_flexion"]
            self.assertIsNone(peak["mean_subject_ICC"])
            self.assertEqual(peak["subject_count_ICC"], 0)

    def test_two_sd_outliers_are_flagged_but_retained_in_mean(self):
        with tempfile.TemporaryDirectory() as directory:
            for index in range(10):
                mae = 100.0 if index == 9 else 10.0
                self._write(directory, _metrics_document(f"subject{index + 2}", "Cam1", knee_mae=mae))
            summary = build_camera_grouped_summary(load_metrics_records(Path(directory), "squats1"), "squats1")
            measurements = {entry["measurement"]: entry for entry in summary["by_camera"]["Cam1"]["measurements"]}
            right_knee = measurements["right_knee"]
            self.assertEqual(right_knee["mean_subject_MAE"], 19.0)
            mae_outliers = [item for item in right_knee["outliers"] if item["metric"] == "MAE_degrees"]
            self.assertEqual(len(mae_outliers), 1)
            self.assertEqual(mae_outliers[0]["subject"], "subject11")
            self.assertEqual(mae_outliers[0]["threshold_sd"], 2.0)

    def test_written_json_is_finite_and_camera_first(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "input"
            output = Path(directory) / "summary.json"
            self._write(root, _metrics_document("subject2", "Cam2"))
            self._write(root, _metrics_document("subject3", "Cam0"))
            write_camera_grouped_summary(root, "squats1", output)
            document = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(document["grouping_type"], "by_camera")
            self.assertEqual(list(document["by_camera"]), ["Cam0", "Cam2"])
            self.assertNotIn("NaN", output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
