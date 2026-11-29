"""Checks the smartphone plot deliverables without source videos."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.smartphone_experiments.plot_smartphone_kinematics import (
    FULL_FOLDER,
    PLOT_NAMES,
    REPETITIONS_FOLDER,
    plot_trial,
)


class SmartphonePlotTests(unittest.TestCase):
    def test_twelve_plots_preserve_inputs_and_skip_existing_images(self):
        with tempfile.TemporaryDirectory() as temporary:
            trial = Path(temporary) / "participant2" / "Base5"
            trial.mkdir(parents=True)
            data = pd.DataFrame({
                "frame": list(range(7)),
                "time": [index / 30 for index in range(7)],
                "right_knee_angle": [150, 145, 120, np.nan, 90, 140, 150],
                "left_knee_angle": [150, 145, 118, np.nan, 92, 138, 150],
                "right_hip_angle": [5, 8, 30, np.nan, 45, 10, 5],
                "left_hip_angle": [5, 8, 29, np.nan, 44, 10, 5],
                "trunk_inclination": [2, 3, 10, np.nan, 15, 4, 2],
                "squat_depth": [np.nan, np.nan, 0.1, np.nan, 0.3, np.nan, np.nan],
                "rep_id": [pd.NA, pd.NA, 1, 1, 1, pd.NA, pd.NA],
                "in_repetition": [False, False, True, True, True, False, False],
            })
            data.to_csv(trial / "kinematics.csv", index=False)
            summary = {
                "accepted_repetitions": 1,
                "review_required": True,
                "candidates": [
                    {"accepted": False, "peak_time": 1 / 30, "reasons": ["no_pre_descent_upright_plateau"]},
                    {"accepted": True, "rep_id": 1, "start_time": 2 / 30,
                     "end_time": 4 / 30, "peak_time": 4 / 30},
                ],
            }
            (trial / "repetitions.json").write_text(json.dumps(summary), encoding="utf-8")
            (trial / "metadata.json").write_text(
                json.dumps({"participant": "participant2", "review_required": True}), encoding="utf-8"
            )
            inputs = [trial / name for name in ("kinematics.csv", "repetitions.json", "metadata.json")]
            original_hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs]

            result = plot_trial(trial)
            self.assertEqual((result["generated"], result["skipped_existing"]), (12, 0))
            for folder in (FULL_FOLDER, REPETITIONS_FOLDER):
                self.assertEqual(
                    {path.stem for path in (trial / folder).glob("*.png")}, set(PLOT_NAMES)
                )
                with Image.open(trial / folder / "squat_depth.png") as picture:
                    self.assertGreater(picture.width, 1500)
            png = trial / FULL_FOLDER / "right_knee.png"
            original_png_hash = hashlib.sha256(png.read_bytes()).hexdigest()
            result = plot_trial(trial)
            self.assertEqual((result["generated"], result["skipped_existing"]), (0, 12))
            self.assertEqual(hashlib.sha256(png.read_bytes()).hexdigest(), original_png_hash)
            self.assertEqual(
                [hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs], original_hashes
            )


if __name__ == "__main__":
    unittest.main()
