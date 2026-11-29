"""Routing and rendering checks for participant statistical figures."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.smartphone_experiments import analyze_repeatability, analyze_robustness
from src.smartphone_experiments.analysis_common import PHASE_GRID
from src.smartphone_experiments.plot_statistical_analysis import (
    FIGURES, _curve, _read_analysis, _save_new_figure, plot_participant,
)


class StatisticalPlotTests(unittest.TestCase):
    def test_relative_provenance_uses_relocated_repository_not_cwd(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            repository = base / "relocated checkout with spaces"
            relative = Path("outputs/raw_smartphone_kinematics/segmentation_v3")
            source = repository / relative
            source.mkdir(parents=True)
            report = repository / "repeatability.json"
            payload = {
                "participant": "participant1", "analysis_type": "intrasession_repeatability",
                "primary_normalization": "peak_anchored", "phase_percent": list(range(101)),
                "input_root": relative.as_posix(),
            }
            report.write_text(json.dumps(payload), encoding="utf-8")
            elsewhere = base / "unrelated working directory"
            elsewhere.mkdir()
            previous = Path.cwd()
            try:
                os.chdir(elsewhere)
                module_path = repository / "src/smartphone_experiments/plot_statistical_analysis.py"
                with patch("src.smartphone_experiments.plot_statistical_analysis.__file__", str(module_path)):
                    self.assertEqual(_read_analysis(report, "participant1", "intrasession_repeatability", source), payload)
                    payload["input_root"] = "outputs/raw_smartphone_kinematics/wrong_version"
                    report.write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "input root differs"):
                        _read_analysis(report, "participant1", "intrasession_repeatability", source)
            finally:
                os.chdir(previous)

    def test_absolute_legacy_provenance_remains_supported_outside_repository(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source = base / "legacy absolute input"
            source.mkdir()
            report = base / "robustness.json"
            payload = {
                "participant": "participant1", "analysis_type": "environmental_robustness",
                "primary_normalization": "peak_anchored", "phase_percent": list(range(101)),
                "input_root": str(source.resolve()),
            }
            report.write_text(json.dumps(payload), encoding="utf-8")
            elsewhere = base / "another working directory"
            elsewhere.mkdir()
            previous = Path.cwd()
            try:
                os.chdir(elsewhere)
                self.assertEqual(_read_analysis(report, "participant1", "environmental_robustness", source), payload)
            finally:
                os.chdir(previous)

    def test_analyzers_route_json_into_participant_folder(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            output = root / "statistical_analysis"
            (source / "participant1").mkdir(parents=True)
            args = ["--input-root", str(source), "--output-root", str(output),
                    "--participants", "participant1"]
            self.assertEqual(analyze_repeatability.main(args), 0)
            self.assertEqual(analyze_robustness.main(args), 0)
            folder = output / "participant1"
            self.assertTrue((folder / "repeatability.json").is_file())
            self.assertTrue((folder / "robustness.json").is_file())
            self.assertEqual({path.name for path in output.iterdir()}, {"participant1"})

    def test_plot_paths_cover_four_figures_per_group_and_condition(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            output = root / "statistical_analysis"
            (source / "participant1").mkdir(parents=True)
            repeat = analyze_repeatability.analyze(source, ["participant1"])["participant1"]
            robust = analyze_robustness.analyze_participant(source, "participant1")
            folder = output / "participant1"
            folder.mkdir(parents=True)
            (folder / "repeatability.json").write_text(json.dumps(repeat), encoding="utf-8")
            (folder / "robustness.json").write_text(json.dumps(robust), encoding="utf-8")
            paths = []

            def record(path, *args):
                paths.append(path.relative_to(folder).as_posix())
                return True

            with patch("src.smartphone_experiments.plot_statistical_analysis._save_new_figure",
                       side_effect=record):
                report = plot_participant(source, output, "participant1")
            self.assertEqual(report["generated"], 36)
            self.assertEqual(len(paths), 36)
            self.assertIn("plots/repeatability/straight_on/knees.png", paths)
            self.assertIn("plots/repeatability/45_degree/hips.png", paths)
            self.assertIn("plots/robustness/Distance1/squat_depth.png", paths)
            self.assertEqual(len(FIGURES["knees"]), 2)
            self.assertEqual(len(FIGURES["hips"]), 2)

    def test_null_band_renders_300_dpi_and_existing_png_is_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "plots" / "knees.png"
            baseline = {
                name: {"mean": [None] * len(PHASE_GRID),
                       "sd": [None] * len(PHASE_GRID), "review_flag": True}
                for name, _ in FIGURES["knees"]
            }
            self.assertTrue(np.isnan(_curve(baseline["left_knee"]["mean"])).all())
            self.assertTrue(_save_new_figure(
                path, "Missing baseline", FIGURES["knees"], baseline, [],
                "perturbation", True, "baseline unavailable",
            ))
            with Image.open(path) as png:
                self.assertEqual(png.format, "PNG")
                self.assertAlmostEqual(png.info["dpi"][0], 300, delta=1)
                self.assertGreater(png.width, png.height)
            original = path.read_bytes()
            self.assertFalse(_save_new_figure(
                path, "Different title", FIGURES["knees"], baseline, [],
                "perturbation", False, None,
            ))
            self.assertEqual(path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
