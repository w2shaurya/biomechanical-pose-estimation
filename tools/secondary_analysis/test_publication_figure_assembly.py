"""Verify the final publication assembly and run unchanged regression suites.

All new logs and fixtures are confined to the current publication diagnostic
run. Existing publication tests allocate their own short-lived output folders;
those are tracked and removed by their original test contexts. Session B/C
runtime destinations are redirected in memory, never by editing sealed code.
"""
from __future__ import annotations

import argparse
import tempfile
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
from PIL import Image

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0, str(ROOT))
from tools.secondary_analysis import assemble_publication_figures as A

OUTPUT = A.OUTPUT
OWNER = None
PUBLIC = False


class SourceAndLayoutTests(unittest.TestCase):
    """Independently verify saved S2 values, fonts, geometry and source receipts."""

    @classmethod
    def setUpClass(cls):
        """Read saved inputs and construct an Agg figure without publication writes."""
        cls.lab = A.read_json(ROOT / A.SOURCES["laboratory"])
        cls.student = A.read_json(ROOT / A.SOURCES["students"])
        cls.qc = A.read_json(ROOT / A.SOURCES["qc"])
        cls.fig, cls.data = A.build_s2()
        cls.layout = A.validate_layout(cls.fig)

    @classmethod
    def tearDownClass(cls):
        """Release only the newly constructed in-memory figure."""
        cls.fig.clear()

    @unittest.skipUnless((ROOT/A.RECEIPTS[0]).is_file(), 'Private historical candidate catalog is not distributed')
    def test_all_sixteen_candidate_receipts_match(self):
        """All old manuscript-level candidate hashes match their existing receipts."""
        catalog = A.source_catalog()
        self.assertEqual(len(catalog), 16)
        self.assertTrue(all(r["receipt_matches"] for r in catalog))

    def test_all_sixty_lab_coordinates_match_sources(self):
        """Verify each plotted laboratory x/y coordinate independently of the loader."""
        count = 0
        for ax, measure in zip(self.fig.axes[:3], ("right_knee", "right_hip", "squat_depth")):
            metric = "MAE" if measure == "squat_depth" else "MAE_degrees"
            self.assertEqual(len(ax.lines), 5)
            for line, camera in zip(ax.lines, A.CAMERAS):
                expected = [next(r["mean"] for r in self.lab["camera_summaries"] if
                            (r["camera"], r["filter"], r["measurement"], r["metric"]) == (camera, f, measure, metric)) for f in A.FILTERS]
                np.testing.assert_allclose(line.get_xdata(), range(4), atol=1e-12, rtol=0)
                np.testing.assert_allclose(line.get_ydata(), expected, atol=1e-12, rtol=0)
                count += len(expected)
        self.assertEqual(count, 60)

    def test_all_fortyeight_icc_coordinates_match_sources(self):
        """Both distinct student geometries use their saved cohort coefficients."""
        count = 0
        for ax, group in zip(self.fig.axes[3:5], ("straight_on", "45_degree")):
            self.assertEqual(len(ax.lines), 6)
            for line, measure in zip(ax.lines, A.MEASURES):
                expected = [next(r["ICC_A1"] for r in self.student["fixed_window_cohort_icc"] if
                            (r["geometry"], r["measurement"], r["filter"]) == (group, measure, f)) for f in A.FILTERS]
                np.testing.assert_allclose(line.get_xdata(), range(4), atol=1e-12, rtol=0)
                np.testing.assert_allclose(line.get_ydata(), expected, atol=1e-12, rtol=0)
                count += len(expected)
        self.assertEqual(count, 48)

    def test_bar_heights_and_annotations_are_exact(self):
        """No acceptance count is recalculated or inferred from an image."""
        self.assertEqual([p.get_height() for p in self.fig.axes[5].patches], [520, 527, 530, 532])
        self.assertEqual([t.get_text() for t in self.fig.axes[5].texts], ["520", "527", "530", "532"])

    def test_camera_and_student_denominators_are_preserved(self):
        """Laboratory 9/8/9/8/8 and student 20/19 sample sizes remain visible."""
        self.assertEqual(self.data["camera_denominators"], dict(Cam0=9, Cam1=8, Cam2=9, Cam3=8, Cam4=8))
        self.assertIn("n=20", self.fig.axes[3].get_title())
        self.assertIn("n=19", self.fig.axes[4].get_title())
        self.assertEqual([t.get_text().split(" (n=")[-1].rstrip(")") for t in self.fig.legends[0].get_texts()], ["9", "8", "9", "8", "8"])

    def test_filters_and_row_major_panel_order(self):
        """The 3x2 reflow retains original six-panel caption reading order."""
        expected = ["Lab right knee", "Lab right hip proxy", "Lab squat depth", "Student straight-on", "Student 45°", "Student segmentation"]
        for ax, title in zip(self.fig.axes, expected):
            self.assertIn(title, ax.get_title())
            self.assertEqual([t.get_text() for t in ax.get_xticklabels()], ["Raw", "w7", "w11\nlocked", "w15"])

    def test_original_curve_and_bar_colors(self):
        """Reflow changes layout without changing source color identities."""
        import matplotlib
        from matplotlib.colors import to_rgba
        for ax in self.fig.axes[:5]:
            for i, line in enumerate(ax.lines): self.assertEqual(line.get_color(), matplotlib.colormaps["tab10"](i))
        self.assertEqual([p.get_facecolor() for p in self.fig.axes[5].patches],
                         [to_rgba(c) for c in ("#999999", "#4D9FAD", "#176B87", "#C58E46")])

    def test_exact_canvas_and_png_metadata(self):
        """Explicit savefig dimensions cannot shrink through tight cropping."""
        payload, geometry, _ = A.render_s2()
        with Image.open(io.BytesIO(payload)) as im:
            self.assertEqual(im.size, (1833, 2280))
            np.testing.assert_allclose(im.info["dpi"], [299.9994, 299.9994], atol=1e-12, rtol=0)
        np.testing.assert_allclose(self.fig.get_size_inches(), [6.11, 7.6], atol=1e-12, rtol=0)
        self.assertIsNone(geometry["bbox_inches"])

    def test_fonts_and_all_text_bounds(self):
        """Every visible text artist has at least nine points on the final canvas."""
        self.assertGreaterEqual(self.layout["minimum_font_points"], 9)
        for row in self.layout["text_artists"]:
            x0, y0, x1, y1 = row["bounds"]
            self.assertTrue(0 <= x0 <= x1 <= 1833 and 0 <= y0 <= y1 <= 2280)
            self.assertGreaterEqual(row["points"], 9)
        self.assertTrue(self.layout["zero_clipping"])
        self.assertTrue(self.layout["zero_text_overlap"])

    def test_titles_labels_legends_and_annotations_sizes(self):
        """Ten-point labels/titles sit above nine-point legends and ticks."""
        for ax in self.fig.axes:
            self.assertEqual(ax.title.get_fontsize(), 10)
            self.assertEqual(ax.xaxis.label.get_fontsize(), 10)
            self.assertEqual(ax.yaxis.label.get_fontsize(), 10)
            self.assertTrue(all(t.get_fontsize() == 9 for t in ax.get_xticklabels() + ax.get_yticklabels()))
        self.assertTrue(all(t.get_fontsize() == 9 for leg in self.fig.legends for t in [*leg.get_texts(), leg.get_title()]))

    def test_shared_legends_have_at_least_four_point_clearance(self):
        """Both reserved legend bands clear their nearest panel text."""
        self.assertEqual(len(self.fig.legends), 2)
        self.assertGreaterEqual(min(self.layout["legend_clearance_points"]), 4)

    def test_count_labels_clear_the_plot_frame(self):
        """Extra headroom keeps labels away from the segmentation panel border."""
        self.fig.canvas.draw(); renderer = self.fig.canvas.get_renderer()
        for text in self.fig.axes[5].texts:
            box = text.get_window_extent(renderer)
            self.assertLess(box.y1, self.fig.axes[5].bbox.y1)

    def test_layout_check_rejects_clipping(self):
        """A deliberately clipped annotation must fail automated validation."""
        extra = self.fig.text(-.1, .5, "clipped", fontsize=9)
        try:
            with self.assertRaisesRegex(ValueError, "Clipped"): A.validate_layout(self.fig)
        finally: extra.remove()

    def test_layout_check_rejects_small_text(self):
        """A hidden reduction below nine points cannot pass validation."""
        text = self.fig.axes[0].xaxis.label; old = text.get_fontsize(); text.set_fontsize(8)
        try:
            with self.assertRaisesRegex(ValueError, "below 9"): A.validate_layout(self.fig)
        finally: text.set_fontsize(old)

    def test_layout_check_rejects_overlapping_text(self):
        """Two overlapping visible annotations must fail automated validation."""
        first = self.fig.text(.48, .49, "overlap", fontsize=9)
        second = self.fig.text(.48, .49, "overlap", fontsize=9)
        try:
            with self.assertRaisesRegex(ValueError, "Overlapping"): A.validate_layout(self.fig)
        finally: first.remove(); second.remove()

    def test_plot_parity_check_detects_changed_data(self):
        """A numerical curve change cannot masquerade as a styling-only export."""
        line = self.fig.axes[0].lines[0]; old = np.array(line.get_ydata()).copy(); line.set_ydata(old + .01)
        try:
            with self.assertRaisesRegex(ValueError, "parity"): A.validate_artists(self.fig, self.data)
        finally: line.set_ydata(old)


class FilesystemTests(unittest.TestCase):
    """Exercise fresh reproduction, sealed-source preservation and collision refusal."""

    def setUp(self):
        """Create a new local fixture tree with no old artifacts."""
        self.temp = tempfile.TemporaryDirectory(dir=OWNER / "runtime/tmp")
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)

    def test_relative_resolution_is_repo_based(self):
        """Running from the tools directory keeps the default destination stable."""
        with mock.patch.object(Path, "cwd", return_value=ROOT / "tools/secondary_analysis"):
            self.assertEqual(A.resolve_output("outputs/publication_figures"), A.OUTPUT)

    def test_workspace_and_scientific_subtree_escapes_are_rejected(self):
        """A caller cannot select a protected Session A/B/C or primary directory."""
        for name in (ROOT, "outputs/validation_extensions/timing/new", "outputs/validation_extensions/coordinates/new",
                     "outputs/validation_extensions/uncertainty/new", "outputs/validation_extensions/field_table4_table5_ci/new", "outputs/lab_validation/new"):
            with self.assertRaises(ValueError): A.resolve_output(name)
        with mock.patch.object(Path, "resolve", return_value=ROOT.parent):
            with self.assertRaises(ValueError): A.resolve_output("outputs/symlink_escape")

    def test_invalid_diagnostic_run_id_rejected(self):
        """Diagnostic identifiers cannot traverse to another directory."""
        with self.assertRaises(ValueError): A.runtime("../escape")

    def test_exclusive_creation_preserves_existing_bytes(self):
        """Even identical existing bytes cause overwrite refusal."""
        target = self.path / "test.json"; A.write_new(target, b"unchanged")
        for payload in (b"different", b"unchanged"):
            with self.assertRaises(FileExistsError): A.write_new(target, payload)
        self.assertEqual(target.read_bytes(), b"unchanged")

    def test_symlink_file_destination_rejected(self):
        """An existing destination symlink is refused without dereferencing writes."""
        target = self.path / A.S2_NAME
        original = Path.is_symlink
        def symlink(path):
            """Model a destination symlink without requiring Windows privileges."""
            return True if path == target else original(path)
        with mock.patch.object(Path, "is_symlink", symlink):
            with self.assertRaises(FileExistsError): A.preflight(self.path)
        self.assertEqual(list(self.path.iterdir()), [])

    def test_preflight_detects_late_collision_before_partial_outputs(self):
        """One colliding target prevents every other publication write."""
        target = self.path / "lab_uncertainty_holdout_publication.png"
        A.write_new(target, b"sentinel")
        with self.assertRaises(FileExistsError): A.assemble(self.path)
        self.assertEqual(list(self.path.iterdir()), [target])
        self.assertEqual(target.read_bytes(), b"sentinel")

    def test_preflight_rejects_unexpected_files(self):
        """The final destination cannot accumulate unused extra artifacts."""
        A.write_new(self.path / "unused.png", b"sentinel")
        with self.assertRaises(FileExistsError): A.preflight(self.path)

    def test_retained_name_with_wrong_bytes_is_rejected(self):
        """Only historically exact retained figures qualify for the keep operation."""
        path = self.path / next(iter(A.RETAINED_HASHES))
        A.write_new(path, b"incorrect existing bytes")
        with self.assertRaises(FileExistsError): A.preflight(self.path)
        self.assertEqual(path.read_bytes(), b"incorrect existing bytes")

    def test_manifest_checksum_corruption_is_rejected(self):
        """A malformed manifest is rejected before trusting any artifact binding."""
        A.write_new(self.path / A.MANIFEST, b"{}")
        A.write_new(self.path / A.CHECKSUM, b"invalid  publication_figure_manifest.json\n")
        with self.assertRaisesRegex(ValueError, "Manifest checksum"): A.validate_manifest(self.path)

    def test_fresh_cli_reproduction_and_collision(self):
        """A fresh folder receives six PNGs; a repeat invocation preserves bytes."""
        output = self.path / "fresh"
        command = [sys.executable, "-B", str(ROOT / "tools/secondary_analysis/assemble_publication_figures.py"),
                   "--output-dir", str(output), "--run-id", OWNER.name]
        env = dict(os.environ)
        if PUBLIC: env["PUBLICATION_ASSEMBLY_PUBLIC_NUMERICAL"] = "1"
        result = subprocess.run(command, cwd=ROOT / "tools/secondary_analysis", capture_output=True, text=True, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        manifest = A.validate_manifest(output)
        self.assertEqual(len(manifest["figures"]), 6)
        for name, source in A.COPIES.items(): self.assertEqual(A.digest(output / name), A.digest(ROOT / source))
        before = {p.name: A.digest(p) for p in output.iterdir()}
        result = subprocess.run(command, cwd=self.path, capture_output=True, text=True, env=env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Refusing existing", result.stderr)
        self.assertEqual(before, {p.name: A.digest(p) for p in output.iterdir()})
        if (OUTPUT / A.S2_NAME).is_file(): self.assertEqual(A.digest(output / A.S2_NAME), A.digest(OUTPUT / A.S2_NAME))


class FinalBundleTests(unittest.TestCase):
    """Verify the actual eight-file final folder and its public-only manifest."""

    @classmethod
    def setUpClass(cls):
        """Read and validate the assembled final manifest."""
        cls.manifest = A.validate_manifest(OUTPUT)

    def test_exact_six_png_two_metadata_lineup(self):
        """Only the approved six PNGs and two metadata files are present."""
        self.assertEqual({p.name for p in OUTPUT.iterdir()}, set(A.SPECS) | {A.MANIFEST, A.CHECKSUM})

    def test_existing_three_png_hashes_are_unchanged(self):
        """Retained Figures 1, 2 and S1 preserve all historical bytes."""
        for name, expected in A.RETAINED_HASHES.items(): self.assertEqual(A.digest(OUTPUT / name), expected)

    def test_b_and_c_pngs_are_exact_copies(self):
        """Copying leaves original receipt-bound Session B/C files intact."""
        for name in ("lab_coordinate_comparison_publication.png", "lab_uncertainty_holdout_publication.png"):
            self.assertEqual(A.digest(OUTPUT / name), A.digest(ROOT / A.COPIES[name]))

    def test_all_six_png_geometry_and_dpi(self):
        """Every final PNG keeps its explicitly approved canvas and 300-DPI metadata."""
        for name, pixels in A.SPECS.items():
            with Image.open(OUTPUT / name) as im:
                self.assertEqual(im.size, pixels)
                self.assertEqual(im.format, "PNG")
                np.testing.assert_allclose(im.info["dpi"], [299.9994, 299.9994], atol=1e-12, rtol=0)

    def test_table_s2_actual_bytes_reproduce_deterministically(self):
        """A clean in-memory re-render reproduces the published S2 PNG byte-for-byte."""
        payload, _, _ = A.render_s2()
        import hashlib
        self.assertEqual(A.digest(OUTPUT / A.S2_NAME), hashlib.sha256(payload).hexdigest())

    def test_s2_manifest_has_measured_geometry_and_parity(self):
        """The actual S2 manifest records measured artists and all 112 plotted values."""
        s2 = self.manifest["table_s2"]
        self.assertTrue(s2["geometry"]["zero_clipping"])
        self.assertTrue(s2["geometry"]["zero_text_overlap"])
        self.assertGreaterEqual(s2["geometry"]["minimum_font_points"], 9)
        self.assertEqual((s2["data_parity"]["laboratory_points"], s2["data_parity"]["icc_points"], s2["data_parity"]["bars"]), (60, 48, 4))
        self.assertEqual(s2["data_parity"]["maximum_absolute_difference"], 0.)

    def test_required_public_optional_local_separation(self):
        """No diagnostics, videos or raw laboratory trajectories are required publicly."""
        for path in self.manifest["required_public_dependencies"]:
            self.assertTrue(path.startswith("outputs/"))
            self.assertNotIn(Path(path).suffix, {".avi", ".trc", ".mot", ".pickle"})
        self.assertFalse(self.manifest["optional_local_provenance"]["required"])
        self.assertTrue(self.manifest["optional_local_provenance"]["local_only"])

    def test_public_mode_really_denies_private_and_raw_reads(self):
        """Restricted checks actually raise on hidden evidence and acquisition inputs."""
        if PUBLIC:
            for name in ("diagnostics/not_present.json", "not_present.avi", "not_present.trc", "not_present.pickle"):
                with self.assertRaises((RuntimeError, PermissionError)): open(ROOT / name, "rb")


def load_module(name, relative):
    """Import an existing test module without editing its source.

    Args:
        name (str): Isolated process-local module name.
        relative (str): Existing repository-relative Python file.
    Returns:
        module: Loaded test module.
    """
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_suite(suite_name, public=False):
    """Run original or new suites while keeping sealed receipt writers inactive.

    Args:
        suite_name (str): component, publication, coordinates, uncertainty, unit or assembly.
        public (bool): Deny raw media and historical diagnostic reads.
    Returns:
        dict: Actual unittest counts and success status.
    """
    global PUBLIC
    PUBLIC = public; stream = io.StringIO(); started = time.perf_counter(); log_owner = OWNER
    with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
        if suite_name in {"coordinates", "uncertainty"}:
            relative = "tools/secondary_analysis/test_lab_coordinates.py" if suite_name == "coordinates" else "tools/secondary_analysis/test_uncertainty_holdout.py"
            module = load_module("isolated_" + suite_name, relative)
            module.C.DIAGNOSTIC_ROOT = OWNER / suite_name
            if suite_name == "coordinates":
                os.environ["COORDINATE_DIAGNOSTIC_DIR"] = str(OWNER / "coordinates/current")
                record = module.run_suite("final", public_numerical=public)
                log_owner = OWNER / "coordinates/current"
            else:
                record = module.run_suite("final", public=public)
                # Session C installs its own narrower write guard. The wrapper's
                # summary belongs beside that suite's newly owned nested logs.
                spec = module.C.read_json(module.OUTPUT / "protocol.json")
                log_owner = module.C.DIAGNOSTIC_ROOT / spec["run_id"]
            record = {**record, "suite": suite_name}
        else:
            if suite_name == "component":
                suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test*.py", top_level_dir=str(ROOT / "tests"))
            elif suite_name == "publication":
                module = load_module("original_publication_tests", "tools/secondary_analysis/test_publication_figures.py")
                suite = unittest.defaultTestLoader.loadTestsFromModule(module)
            else:
                classes = [SourceAndLayoutTests, FilesystemTests]
                if suite_name == "assembly": classes.append(FinalBundleTests)
                suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(c) for c in classes)
            original_exists, original_is_file = Path.exists, Path.is_file
            def unavailable(path):
                """Hide all old/private diagnostic evidence, allowing only owned fixtures."""
                p = Path(path).resolve()
                return p.is_relative_to(ROOT / "diagnostics") and not p.is_relative_to(OWNER / "runtime")
            def exists(path):
                """Model historical diagnostics as absent in a public clone."""
                return False if unavailable(path) else original_exists(path)
            def is_file(path):
                """Hide raw inputs without decoding or opening them."""
                return False if unavailable(path) or path.suffix.lower() in {".avi", ".trc", ".mot", ".pickle", ".pkl"} else original_is_file(path)
            def read_guard(event, args):
                """Deny reads of unavailable private/raw inputs in the child process."""
                if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)): return
                mode, flags = args[1], args[2]
                if (mode and any(c in mode for c in "wax+")) or (flags and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)): return
                path = Path(os.fsdecode(args[0])).resolve()
                if unavailable(path) or path.suffix.lower() in {".avi", ".trc", ".mot", ".pickle", ".pkl"}:
                    raise RuntimeError("Public verification blocked private/raw read: " + str(path))
            with contextlib.ExitStack() as stack:
                if public:
                    stack.enter_context(mock.patch.object(Path, "exists", exists)); stack.enter_context(mock.patch.object(Path, "is_file", is_file))
                    sys.addaudithook(read_guard)
                result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
            record = dict(suite=suite_name, tests_run=result.testsRun, failures=len(result.failures), errors=len(result.errors),
                          skipped=len(result.skipped), passed=result.wasSuccessful(), public_numerical=public)
    record.update(seconds=time.perf_counter()-started, historical_suites_unmodified=True,
                  logs_redirected_to_new_diagnostic_run=True)
    suffix = str(time.time_ns())
    A.write_new(log_owner / (suite_name + ("_public" if public else "") + "_tests_" + suffix + ".log"), stream.getvalue().encode())
    A.write_json(log_owner / (suite_name + ("_public" if public else "") + "_tests_" + suffix + ".json"), record)
    if not record["passed"]: print(stream.getvalue(), file=sys.stderr)
    return record


def main(argv=None):
    """Run requested verification using only the current Python environment.

    Args:
        argv (list[str] or None): Explicit arguments or process CLI.
    Returns:
        None: Prints exact counts and exits nonzero on failure.
    """
    if '--pytest-target' in (sys.argv[1:] if argv is None else argv):
        parser=argparse.ArgumentParser(description='Isolated public numerical tests')
        parser.add_argument('--pytest-target',required=True)
        return isolated_pytest(parser.parse_args(argv).pytest_target)
    global OWNER, OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("unit", "assembly", "component", "publication", "coordinates", "uncertainty"), default="assembly")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-dir", default="outputs/publication_figures")
    parser.add_argument("--public-numerical", action="store_true")
    args = parser.parse_args(argv)
    OUTPUT = A.resolve_output(args.output_dir); OWNER = A.runtime(args.run_id)
    A.install_guard(legacy_publication_temporaries=args.suite == "publication")
    record = run_suite(args.suite, args.public_numerical)
    print(json.dumps(record), flush=True)
    if not record["passed"]: raise SystemExit(1)




class PublicCompatibilityTests(unittest.TestCase):
    """Exercise the exact historical exceptions without weakening public inputs."""

    def test_local_unittest_setup_remains_owned_by_original_cli(self):
        """The public hook leaves local CLI owners and filesystem state alone."""
        from types import SimpleNamespace
        sentinel=object()
        module=SimpleNamespace(OWNER=sentinel)
        with mock.patch.dict(os.environ,clear=True):
            self.assertIsNone(A.initialize_public_tests(module))
        self.assertIs(module.OWNER,sentinel)

    def test_option_a_omissions_are_exact_paths(self):
        """The coordinate omission set contains exactly the approved 133 files."""
        names=[n for n in A.OPTION_A_OMISSIONS if n.startswith('outputs/validation_extensions/coordinates/v2/')]
        self.assertEqual(len(names),133)
        self.assertEqual(sum(n.endswith('pose_world_landmarks_smoothed.csv') for n in names),45)
        self.assertEqual(sum('/fresh_image_landmarks/' in n for n in names),45)
        self.assertEqual(sum('/method1_scoring/' in n for n in names),42)

    def test_unknown_missing_dependency_is_rejected(self):
        """An unrelated absent file cannot receive a historical exemption."""
        with self.assertRaises(ValueError): A.verify_binding('outputs/not_distributed_unapproved.json','0'*64)

    def test_omitted_binding_corruption_is_rejected(self):
        """The exact omitted path still requires its declared historical hash."""
        name=next(iter(A.OPTION_A_OMISSIONS))
        with self.assertRaises(ValueError): A.verify_binding(name,'0'*64)

    def test_distributed_byte_corruption_is_rejected(self):
        """A retained numerical artifact never uses the omission exception."""
        with self.assertRaises(ValueError): A.verify_binding('outputs/publication_figures/publication_figure_manifest.json','0'*64)

    def test_canonical_student_content_is_mandatory(self):
        """Canonical validation ignores only root input_root, preserving all values."""
        import copy
        name=next(iter(A.CANONICAL_STUDENT_REPORTS))
        expected=A.CANONICAL_STUDENT_REPORTS[name]['historical_sha256']
        self.assertEqual(A.verify_binding(name,expected),expected)
        value=copy.deepcopy(A.read_json(ROOT/name));value['input_root']='synthetic optional root'
        with mock.patch.object(A,'read_json',return_value=value):A.verify_binding(name,expected)
        value=copy.deepcopy(value);value['unexpected_numerical_edit']=1
        with mock.patch.object(A,'read_json',return_value=value):
            with self.assertRaises(ValueError):A.verify_binding(name,expected)


def setUpModule():
    """Initialize owned verification scratch without changing sealed artifacts."""
    from tools.secondary_analysis.assemble_publication_figures import initialize_public_tests
    initialize_public_tests(sys.modules[__name__])



EXPECTED_PUBLIC_SKIPS = {
    'test_trc_parser_reads_repository_validation_file',
    'test_mot_biomechanical_extraction_reads_confirmed_columns',
    'test_v1_numerical_artifacts_and_frozen_copy_unchanged',
    'test_subject2_fitting_profiles_match_v1_when_pilot_exists',
    'test_historical_v1_threshold_parity',
    'test_historical_v2_numerical_seals_are_preserved',
    'test_local_video_decodes_without_writing_frames',
    'test_actual_image_parity_replay',
    'test_fresh_image_landmark_parity_replay_all_45',
    'test_local_video_dimensions_and_first_frame',
    'test_historical_private_source_receipts',
    'test_historical_private_receipt_bindings',
    'test_all_sixteen_candidate_receipts_match',
}

def isolated_pytest(target):
    """Run one approved target through the unchanged public isolation harness.

    Args:
        target (str): Existing test directory or approved test-module path.
    Returns:
        None: Prints exact counts; unexpected skips and failures raise.
    """
    import shutil
    from tools.secondary_analysis import analyze_lab_sync_qc as runner
    allowed = {'tests/', 'tests', 'tools/secondary_analysis/test_secondary_analyses.py',
        'tools/secondary_analysis/test_lab_sync_qc.py', 'tools/secondary_analysis/test_manuscript_checks.py',
        *('tools/secondary_analysis/'+n for n in (
          'test_publication_figures.py','test_lab_timing.py','test_lab_coordinates.py',
          'test_uncertainty_holdout.py','test_field_table4_table5_ci.py','test_publication_figure_assembly.py'))}
    if target not in allowed: raise ValueError('Unapproved verification target')
    shared = runner.configure()
    fixture = Path(tempfile.mkdtemp(prefix='_public_verify_', dir=ROOT)).resolve()
    os.environ.update(BIOMECH_PUBLIC_FIXTURE=str(fixture), PYTHONDONTWRITEBYTECODE='1',
        PYTEST_DISABLE_PLUGIN_AUTOLOAD='1', PUBLICATION_ASSEMBLY_PUBLIC_NUMERICAL='1')
    runner.ROOT = fixture; runner._ALLOW_OUTPUT = True
    runner.EXTERNAL_SKIPS = set(EXPECTED_PUBLIC_SKIPS)
    try:
        runner.bootstrap(shared)
        original_permitted = runner.C.permitted
        def permitted(value):
            """Allow this owned fixture in addition to external runtime scratch."""
            if value is not None and not isinstance(value, int) and Path(value).resolve().is_relative_to(fixture):
                return
            return original_permitted(value)
        runner.C.permitted = permitted
        if target in {'tests/', 'tests', 'tools/secondary_analysis/test_secondary_analyses.py',
                      'tools/secondary_analysis/test_lab_sync_qc.py', 'tools/secondary_analysis/test_manuscript_checks.py'}:
            runner.ROOT = runner.BUNDLED/'lab_validation_sync_qc'
            runner._ALLOW_OUTPUT = False
        sys.path.insert(0,str(ROOT))
        if os.environ.get('BIOMECH_RESTRICTED_NUMERICAL') == '1':
            def read_guard(event, args):
                """Prove numerical replay cannot read excluded local/raw artifacts."""
                if event != 'open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
                mode,flags=args[1:3]
                if (mode and any(c in mode for c in 'wax+')) or (flags and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)):return
                p=Path(os.fsdecode(args[0])).resolve()
                if p.is_relative_to(fixture) or p.is_relative_to(Path(shared)):return
                private=(p.is_relative_to(ROOT/'diagnostics') or '/verification/' in p.as_posix()
                    or p.suffix.lower() in {'.avi','.mov','.mp4','.trc','.mot','.pickle','.pkl'})
                if private:raise RuntimeError('Restricted public verification blocked local/raw read')
            sys.addaudithook(read_guard)
        runner.run_pytest(target)
    finally:
        runner.ROOT = fixture; runner._ALLOW_OUTPUT = True
        # Delete only the fixture allocated above, after rechecking ownership.
        if fixture.parent != ROOT or not fixture.name.startswith('_public_verify_'):
            raise RuntimeError('Temporary fixture ownership changed')
        shutil.rmtree(fixture)
        runner.cleanup()


if __name__ == "__main__":
    main()
