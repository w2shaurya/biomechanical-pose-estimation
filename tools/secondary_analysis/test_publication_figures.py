"""Independent publication-figure parity, layout, PNG and CLI checks.

Run with the existing environment, without pytest::

    .venv/Scripts/python.exe -B tools/secondary_analysis/test_publication_figures.py

The default publication PNGs must already exist. Tests never rewrite them.
This unittest module is also collectable by pytest when pytest is available.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools/secondary_analysis/export_publication_figures.py"
SPEC = importlib.util.spec_from_file_location("publication_figures_exporter", SCRIPT)
E = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(E)

import numpy as np
from PIL import Image


def read(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PublicationFiguresTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load raw sources independently of the exporter's loader/arrays.
        cls.manifest = read("outputs/secondary_analyses/lab_validation_sync_qc/qc_exclusion_manifest.json")
        cls.knees = read("outputs/secondary_analyses/lab_validation/paired_camera_errors.json")
        cls.phase = read("outputs/secondary_analyses/student_cohort/phase_and_tempo_diagnostics.json")
        cls.depth = read("outputs/secondary_analyses/lab_validation_sync_qc/depth_bias_and_ranges_qc.json")
        cls.context = E.build_figures()
        cls.figures = cls.context.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.context.__exit__(None, None, None)

    def same(self, actual, expected):
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, equal_nan=True)

    def test_knee_artist_coordinates_and_primary_report_parity(self):
        subjects = ["subject2", *self.manifest["complete_subjects"]]
        cameras = ["Cam0", "Cam1", "Cam2", "Cam3", "Cam4"]
        excluded = {("subject2", "Cam1"), ("subject2", "Cam3"), ("subject2", "Cam4")}
        fig = self.figures["lab_paired_camera_errors_publication.png"]
        self.assertEqual(len(fig.axes), 2)
        self.assertEqual([ax.get_title() for ax in fig.axes], ["Left Knee", "Right Knee"])
        checked = 0
        for ax, measurement in zip(fig.axes, ("left_knee", "right_knee")):
            self.assertEqual(len(ax.lines), 9)
            for subject, line in zip(subjects, ax.lines):
                expected = []
                for camera in cameras:
                    if (subject, camera) in excluded:
                        expected.append(np.nan)
                        continue
                    record = next(r for r in self.knees["trials"] if r["subject"] == subject
                                  and r["camera"] == camera and r["measurement"] == measurement
                                  and r["metric"] == "MAE_degrees")
                    primary = read(f"outputs/lab_validation/v4/squats1/{subject}/{camera}/metrics.json")
                    value = primary["primary_raw_mediapipe_vs_lab"][measurement]["MAE_degrees"]
                    self.same(record["value"], value)
                    expected.append(value)
                    checked += 1
                self.same(line.get_xdata(), [-70, -45, 0, 45, 70])
                self.same(line.get_ydata(), expected)
                np.testing.assert_array_equal(np.isnan(line.get_ydata()), np.isnan(expected))
                self.assertEqual(line.get_marker(), "o")
                self.assertEqual(line.get_markersize(), 3.5)
                self.assertEqual(line.get_linewidth(), 1.1)
                self.assertEqual(line.get_linestyle(), "-")
            self.same(ax.get_xlim(), [-77, 77])
            self.same(ax.get_ylim(), [5, 70])
            self.same(ax.get_xticks(), [-70, -45, 0, 45, 70])
        self.assertEqual(checked, 84)

    def test_subject2_gaps_in_every_subject_profile(self):
        fig1 = self.figures["lab_paired_camera_errors_publication.png"]
        s1 = self.figures["lab_depth_bias_and_range_publication.png"]
        self.assertEqual({(r["subject"], r["camera"]) for r in self.manifest["excluded_trials"]},
                         {("subject2", "Cam1"), ("subject2", "Cam3"), ("subject2", "Cam4")})
        for ax in [*fig1.axes, *s1.axes[:2]]:
            line = ax.lines[0]
            self.assertEqual(line.get_label(), "subject2 (−70°, 0° only)")
            np.testing.assert_array_equal(np.isfinite(line.get_ydata()), [True, False, True, False, False])
            # The intervening NaNs create two MOVETO points, without connecting them.
            from matplotlib.path import Path as MplPath
            segments = list(line.get_path().iter_segments(remove_nans=True, simplify=False))
            self.assertEqual([code for _, code in segments], [MplPath.MOVETO, MplPath.MOVETO])

    def test_phase_medians_iqr_vertices_and_reference_lines(self):
        fig = self.figures["student_signed_phase_deviations_publication.png"]
        combinations = [("right_hip", "Height1", "Low camera (right hip estimate)"),
                        ("left_hip", "Height1", "Low camera (left hip estimate)"),
                        ("right_knee", "Distance2", "Far distance (right knee)"),
                        ("left_knee", "Distance2", "Far distance (left knee)")]
        x = np.asarray(self.phase["phase_percent"], float)
        self.same(x, np.linspace(0, 100, 101))
        for i, (ax, (measurement, condition, title)) in enumerate(zip(fig.axes, combinations)):
            match = lambda r: (r["measurement"], r["condition"], r["phase_method"]) == (measurement, condition, "peak_anchored")
            points = next(r["points"] for r in self.phase["phase_summaries"] if match(r))
            median, lo, hi = [np.asarray([p[k] for p in points], float) for k in ("median", "q25", "q75")]
            self.same(ax.lines[0].get_xdata(), x)
            self.same(ax.lines[0].get_ydata(), median)
            paths = ax.collections[0].get_paths()
            self.assertEqual(len(paths), 1)
            expected = np.vstack(([x[0], hi[0]], np.column_stack((x, lo)), [x[-1], hi[-1]],
                                  np.column_stack((x[::-1], hi[::-1])), [x[0], hi[0]]))
            self.same(paths[0].vertices, expected)
            participants = [r for r in self.phase["phase_participants"] if match(r)]
            self.assertEqual(len(participants), 21)
            matrix = np.asarray([r["signed_deviation"] for r in participants], float)
            for j in range(101):
                finite = matrix[:, j][np.isfinite(matrix[:, j])]
                self.same([lo[j], median[j], hi[j]], np.percentile(finite, [25, 50, 75]))
            self.same(ax.lines[1].get_ydata(), [0, 0])
            self.same(ax.lines[2].get_xdata(), [50, 50])
            self.assertEqual(ax.lines[2].get_linestyle(), ":")
            self.assertEqual(ax.lines[0].get_color(), "#176B87")
            self.assertEqual(ax.collections[0].get_alpha(), .22)
            self.assertEqual(ax.get_title(), title)
            self.same(ax.get_xlim(), [-5, 105])
            self.same(ax.get_ylim(), [-52, 34] if i < 2 else [-42, 6])
            self.same(ax.get_xticks(), list(range(0, 101, 20)))
            self.assertEqual(ax.get_xlabel(), "Knee-peak-anchored cycle (%)")
            self.assertEqual(ax.get_ylabel(), "Signed deviation (degrees)")
        self.assertEqual([t.get_text() for t in fig.legends[0].get_texts()], ["Participant median", "Participant IQR"])

    def test_depth_profiles_scatter_coordinates_and_styles(self):
        import matplotlib
        rows = [r for r in self.depth["trials"] if r["cohort"] == "camera_balanced_42"]
        self.assertEqual(len(rows), 42)
        subjects = ["subject2", *self.manifest["complete_subjects"]]
        fig = self.figures["lab_depth_bias_and_range_publication.png"]
        self.assertEqual([ax.get_title() for ax in fig.axes], ["Signed peak-depth bias",
                         "Laboratory peak-depth range", "Range and normalized error"])
        for ax, key in zip(fig.axes[:2], ("mean_bias", "laboratory_range")):
            for i, (subject, line) in enumerate(zip(subjects, ax.lines[:9])):
                expected = []
                for camera in ("Cam0", "Cam1", "Cam2", "Cam3", "Cam4"):
                    selected = [r for r in rows if r["subject"] == subject and r["camera"] == camera]
                    expected.append(selected[0][key] if selected else np.nan)
                self.same(line.get_xdata(), [-70, -45, 0, 45, 70])
                self.same(line.get_ydata(), expected)
                self.same(line.get_color(), matplotlib.colormaps["tab10"](i))
                self.assertEqual((line.get_marker(), line.get_linewidth(), line.get_markersize()), ("o", 1, 3.5))
            values = [r[key] for r in rows]
            span = max(values) - min(values)
            self.same(ax.get_ylim(), [min(values) - .05 * span, max(values) + .05 * span])
        scatter = fig.axes[2]
        self.assertEqual(len(scatter.collections), 5)
        for i, (camera, artist) in enumerate(zip(("Cam0", "Cam1", "Cam2", "Cam3", "Cam4"), scatter.collections)):
            selected = [r for r in rows if r["camera"] == camera]
            self.same(artist.get_offsets(), [[r["laboratory_range"], r["nRMSE_percent"]] for r in selected])
            self.same(artist.get_facecolors()[0], matplotlib.colormaps["tab10"](i))
            self.same(artist.get_sizes(), [28])
            self.assertEqual(len(selected), 9 if camera in ("Cam0", "Cam2") else 8)
        self.same(fig.axes[0].lines[-1].get_ydata(), [0, 0])
        self.assertEqual([t.get_text() for t in fig.legends[1].get_texts()], ["−70°", "−45°", "0°", "+45°", "+70°"])

    def test_font_hierarchy_layout_and_legend_clearance(self):
        for name, fig in self.figures.items():
            report = E.validate_layout(fig, name)
            self.assertEqual(report["minimum_font_pt"], 9)
            texts = E.drawn_text(fig)
            for text in texts:
                self.assertIn(text.get_fontsize(), (9, 10))
                self.assertEqual(text.get_fontfamily(), ["sans-serif"])
            for ax in fig.axes:
                self.assertEqual(ax.title.get_fontsize(), 10)
                self.assertEqual(ax.xaxis.label.get_fontsize(), 10)
                self.assertEqual(ax.yaxis.label.get_fontsize(), 10)
            for legend in fig.legends:
                self.assertTrue(all(t.get_fontsize() == 9 for t in legend.get_texts()))
            # Independent pairwise rendered-text check, with no half-pixel tolerance.
            renderer = fig.canvas.get_renderer()
            boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in texts]
            for i, (first, a) in enumerate(boxes):
                for second, b in boxes[i + 1:]:
                    self.assertFalse(a.overlaps(b), (name, first, second))
            if name.startswith("student_"):
                legend_top = fig.legends[0].get_window_extent(renderer).y1
                gap = min(ax.xaxis.label.get_window_extent(renderer).y0 - legend_top for ax in fig.axes[2:]) * 72 / fig.dpi
                self.assertGreaterEqual(gap, 6)

    def test_exact_saved_png_dimensions_and_resolution(self):
        expected = [("lab_paired_camera_errors_publication.png", (1833, 1200), (6.11, 4)),
                    ("student_signed_phase_deviations_publication.png", (1833, 1680), (6.11, 5.6)),
                    ("lab_depth_bias_and_range_publication.png", (1755, 1920), (5.85, 6.4))]
        for name, pixels, inches in expected:
            with Image.open(ROOT / "outputs/publication_figures" / name) as im:
                self.assertEqual(im.format, "PNG")
                self.assertEqual(im.size, pixels)
                self.same(im.info["dpi"], [299.9994, 299.9994])
            self.same(self.figures[name].get_size_inches(), inches)

    def test_cli_fresh_output_from_other_working_directory_and_collision(self):
        with tempfile.TemporaryDirectory(prefix="publication_cli_", dir=Path(os.environ["BIOMECH_PUBLIC_FIXTURE"])) as folder:
            owned = Path(folder).resolve()
            self.assertTrue(owned.is_relative_to(ROOT))
            output = owned / "fresh"
            command = [sys.executable, "-B", str(SCRIPT), "--output-dir", output.relative_to(ROOT).as_posix()]
            # Exercise repository-relative output resolution from the script's directory.
            result = subprocess.run(command, cwd=SCRIPT.parent, capture_output=True, text=True, encoding="utf-8")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(len(json.loads(result.stdout)["figures"]), 3)
            before = {name: digest(output / name) for name in E.SPECS}
            for name in E.SPECS:
                self.assertEqual(before[name], digest(ROOT / "outputs/publication_figures" / name))
            second = subprocess.run(command, cwd=owned, capture_output=True, text=True, encoding="utf-8")
            self.assertNotEqual(second.returncode, 0)
            self.assertIn("Refusing existing", second.stderr)
            self.assertEqual(before, {name: digest(output / name) for name in E.SPECS})
            self.assertEqual(sorted(p.name for p in output.iterdir()), sorted(E.SPECS))

    def test_default_destination_refuses_existing_pngs(self):
        targets = [ROOT / "outputs/publication_figures" / name for name in E.SPECS]
        before = [digest(p) for p in targets]
        with self.assertRaises(FileExistsError):
            E.export_figures()
        self.assertEqual(before, [digest(p) for p in targets])

    def test_preflight_checks_every_target_before_creating_any(self):
        with tempfile.TemporaryDirectory(prefix="publication_preflight_", dir=Path(os.environ["BIOMECH_PUBLIC_FIXTURE"])) as folder:
            owned = Path(folder).resolve()
            self.assertTrue(owned.is_relative_to(ROOT))
            target = owned / "student_signed_phase_deviations_publication.png"
            target.write_bytes(b"existing sentinel")
            with self.assertRaises(FileExistsError):
                E.export_figures(owned)
            self.assertEqual(list(owned.iterdir()), [target])
            self.assertEqual(target.read_bytes(), b"existing sentinel")

    def test_output_paths_cannot_escape_repository(self):
        self.assertEqual(E.REPO_ROOT, ROOT)
        outside = ROOT.parent / "publication_export_escape"
        for value in ("../publication_export_escape", outside):
            with self.assertRaisesRegex(ValueError, "inside this repository"):
                E.resolve_output_dir(value)
        # Model an existing directory symlink resolving outside the repository.
        with patch.object(Path, "resolve", return_value=outside):
            with self.assertRaises(ValueError):
                E.resolve_output_dir("outputs/symlink_escape")
        self.assertEqual(E.resolve_output_dir(), ROOT / "outputs/publication_figures")

    def test_clipping_and_clearance_checks_detect_bad_layouts(self):
        fig = self.figures["student_signed_phase_deviations_publication.png"]
        text = fig.text(-.2, .5, "deliberately clipped", fontsize=9)
        try:
            with self.assertRaisesRegex(ValueError, "Clipped text"):
                E.validate_layout(fig, "student_signed_phase_deviations_publication.png")
        finally:
            text.remove()
        legend = fig.legends[0]
        original = legend.get_bbox_to_anchor().frozen()
        try:
            legend.set_bbox_to_anchor((.5, .04))
            with self.assertRaises(ValueError):
                E.validate_layout(fig, "student_signed_phase_deviations_publication.png")
        finally:
            from matplotlib.transforms import IdentityTransform
            legend.set_bbox_to_anchor(original, transform=IdentityTransform())
        E.validate_layout(fig, "student_signed_phase_deviations_publication.png")




def setUpModule():
    """Initialize owned verification scratch without changing sealed artifacts."""
    from tools.secondary_analysis.assemble_publication_figures import initialize_public_tests
    initialize_public_tests(sys.modules[__name__])

if __name__ == "__main__":
    unittest.main(verbosity=2)
