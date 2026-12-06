"""Unittest verification of the qualified Session B v2 coordinate sensitivity.

Run component and preflight before inference, pilot after explicit review, and
final after sealing all frozen-cohort results. Public numerical mode blocks all
historical/current diagnostic evidence and raw acquisition files; only owned
runtime scratch is accessible. The sole optional AVI test skips on public clones.
All fixtures preserve NaNs, fixed scoring rows, and independent gravity evidence.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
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
import pandas as pd

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools/secondary_analysis/analyze_lab_coordinates.py"
IMPORT = importlib.util.spec_from_file_location("lab_coordinates", SCRIPT)
C = importlib.util.module_from_spec(IMPORT)
IMPORT.loader.exec_module(C)
OUTPUT = C.resolve_output_dir(os.environ.get("COORDINATE_OUTPUT_DIR", "outputs/validation_extensions/coordinates/v2"))
TEST_SOURCE = "tools/secondary_analysis/test_lab_coordinates.py"
CORE_SOURCE = "tools/secondary_analysis/analyze_lab_coordinates.py"


def validate_verification_transition(amendment, historical, current):
    """Permit one declared verification-only source change after sealed inference.

    Args:
        amendment (dict): Public append-only explanation of the source transition.
        historical (dict): Implementation hashes recorded during actual inference.
        current (dict): Hashes of the two current Session B source modules.

    Returns:
        None: Raises ValueError for an undeclared code or scientific-data change.
    """
    expected = {CORE_SOURCE, TEST_SOURCE}
    if (amendment.get("schema_version") != 1
            or amendment.get("changed_source_paths") != [TEST_SOURCE]
            or amendment.get("scientific_outputs_changed") is not False
            or set(historical) != expected or set(current) != expected
            or amendment.get("original_implementation_sha256") != historical
            or amendment.get("current_implementation_sha256") != current
            or historical[CORE_SOURCE] != current[CORE_SOURCE]
            or historical[TEST_SOURCE] == current[TEST_SOURCE]):
        raise ValueError("Unapproved verification-source transition")


def verify_sealed_stage(stage):
    """Check v2 implementation and public numerical checkpoint hashes.

    Args:
        stage (str): Existing v2 stage receipt name.

    Returns:
        None: Raises on any changed numerical or source bytes.
    """
    C.verify_receipt(OUTPUT,stage)


def runtime_owner():
    """Choose a new local runtime without requiring any historical diagnostics.

    Returns:
        Path: Authorized coordinate diagnostic run selected by the caller.
    """
    value = os.environ.get("COORDINATE_DIAGNOSTIC_DIR")
    if value:
        owner = Path(value)
    else:
        owner = ROOT / C.read_json(OUTPUT / "protocol.json")["diagnostic_directory"]
    C.configure_runtime(owner)
    return owner


def calibration_fixture():
    """Build a known pinhole camera without loading acquisition calibration.

    Returns:
        dict: Identity world-to-camera orientation and five distortion terms.
    """
    return C.validate_calibration(dict(intrinsicMat=np.array([[500., 0, 360], [0, 500, 640], [0, 0, 1]]),
        rotation=np.eye(3), translation=np.zeros((3, 1)), distortion=np.zeros((1, 5)),
        imageSize=np.array([[1280.], [720.]])))


def world_fixture(count=30):
    """Build complete metric trajectories with an exactly quadratic coordinate.

    Args:
        count (int): Number of original timeline rows.

    Returns:
        pandas.DataFrame: Complete required world coordinates and detection flags.
    """
    data = dict(frame=np.arange(count), time=np.arange(count)/60,
                image_width=np.full(count, 720), image_height=np.full(count, 1280),
                pose_detected=np.ones(count, bool), world_pose_detected=np.ones(count, bool))
    for landmark in C.REQUIRED:
        for axis in "xyz":
            data[landmark+"_"+axis] = .1 + .003*np.arange(count) + .0001*np.arange(count)**2
        data[landmark+"_visibility"] = np.linspace(.4, .9, count)
    return pd.DataFrame(data)


class NumericalUnitTests(unittest.TestCase):
    """Check geometry, missingness, gates and output protection using fixtures.

    Attributes:
        owner (Path): New coordinate-only temporary directory owner.
    """

    @classmethod
    def setUpClass(cls):
        """Initialize an owned runtime without historical evidence.

        Returns:
            None: Selects safe temporary locations for synthetic tests.
        """
        cls.owner = runtime_owner()

    def test_identity_pinhole_projection(self):
        """Known millimetre coordinates map analytically to portrait pixels."""
        pixels, depth = C.project_points([[100, -200, 1000]], calibration_fixture())
        np.testing.assert_allclose(pixels, [[410, 540]], atol=1e-12, rtol=0)
        self.assertEqual(depth.tolist(), [1000])

    def test_radial_and_tangential_distortion(self):
        """Use a hand-calculated forward distortion with independent arithmetic."""
        cal = calibration_fixture()
        cal["distortion"] = [[.1, .02, .003, -.004, .005]]
        x, y, radius = .1, -.2, .05
        radial = 1+.1*radius+.02*radius**2+.005*radius**3
        expected = [[360+500*(x*radial+2*.003*x*y-.004*(radius+2*x*x)),
                     640+500*(y*radial+.003*(radius+2*y*y)+2*(-.004)*x*y)]]
        np.testing.assert_allclose(C.project_points([[100, -200, 1000]], cal)[0], expected, atol=1e-12, rtol=0)

    def test_nonpositive_depth_never_projects(self):
        """Behind-camera and invalid points cannot produce plausible pixels."""
        points = [[0, 0, -10], [0, 0, 0], [np.nan, 0, 100]]
        self.assertTrue(np.isnan(C.project_points(points, calibration_fixture())[0]).all())

    def test_metric_and_millimetre_scale_invariance(self):
        """A consistent unit conversion includes translation, never only points."""
        cal = calibration_fixture();cal["translation"] = [[20.], [30.], [500.]]
        points = np.array([[100., 200., 1000.]])
        pixels = C.project_points(points, cal)[0]
        converted = copy.deepcopy(cal);converted["translation"] = (np.asarray(cal["translation"])/1000).tolist()
        np.testing.assert_allclose(C.project_points(points/1000, converted)[0], pixels, atol=1e-12, rtol=0)

    def test_calibration_rejects_reflection(self):
        """A determinant-minus-one transform is not a calibrated proper rotation."""
        cal = calibration_fixture();cal["rotation"][0][0] = -1
        with self.assertRaises(ValueError):C.validate_calibration(cal)

    def test_calibration_rejects_invalid_shapes(self):
        """Do not flatten ambiguous calibration-array formats silently."""
        cal = calibration_fixture();cal["translation"] = [1, 2, 3]
        with self.assertRaises(ValueError):C.validate_calibration(cal)

    def test_transform_parser_preserves_negative_signs(self):
        """Nested YAML sequence markers must not remove a number's minus sign."""
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)/"transform.txt"
            path.write_text("R_fromMocap_toVideo:\n- - 0\n  - 0\n  - -1\n- - 1\n  - 0\n  - 0\n- - 0\n  - -1\n  - 0\nposition_fromMocapOrigin_toVideoOrigin:\n- -0.97\n- 0.39\n- -0.26\n")
            value = C.parse_numeric_transform(path)
        self.assertEqual(value["rotation_supplied"], [[0,0,-1],[1,0,0],[0,-1,0]])
        self.assertEqual(value["origin_position_supplied"], [-.97,.39,-.26])

    def test_interpolation_never_extrapolates_or_bridges_nan(self):
        """Unsupported timestamps and internal missing runs stay missing."""
        out = C.bounded_interpolate([-.1,.5,1.5,2,2.5,3.5,4.1], [0,1,2,3,4], [0,1,np.nan,3,4])
        np.testing.assert_allclose(out, [np.nan,.5,np.nan,np.nan,np.nan,3.5,np.nan], atol=1e-12, rtol=0, equal_nan=True)

    def test_timestamp_gaps_remain_unsupported(self):
        """Finite rows cannot bridge a missing interval in the source clock."""
        self.assertTrue(np.isnan(C.bounded_interpolate([1.5], [0,1,4,5], [0,1,4,5])[0]))

    def test_nonmonotone_source_clock_is_rejected(self):
        """Ambiguous clock rows cannot be sorted away during resampling."""
        with self.assertRaises(ValueError):C.bounded_interpolate([.5], [0,1,1], [0,1,1])

    def test_smoothing_preserves_quadratic_and_metric_scale(self):
        """SG11/2 preserves a quadratic without converting metres to pixels."""
        raw = world_fixture()
        np.testing.assert_allclose(C.smooth_world(raw)["LEFT_HIP_x"], raw["LEFT_HIP_x"], atol=1e-12, rtol=0)

    def test_smoothing_never_bridges_missing_pose(self):
        """A shared completeness gap divides every related landmark run."""
        raw = world_fixture(35);raw.loc[17,"RIGHT_KNEE_x"] = np.nan
        raw.loc[18:,"LEFT_HIP_x"] += 10
        actual = C.smooth_world(raw)
        self.assertTrue(np.isnan(actual.loc[17,"RIGHT_KNEE_x"]))
        self.assertEqual(actual.loc[17,"LEFT_HIP_x"],raw.loc[17,"LEFT_HIP_x"])
        self.assertLess(actual.loc[16,"LEFT_HIP_x"],1)
        self.assertGreater(actual.loc[18,"LEFT_HIP_x"],10)

    def test_short_runs_remain_measured(self):
        """Do not adapt the locked window to insufficient support."""
        raw = world_fixture(8);raw.loc[3,"LEFT_HIP_x"] += .2
        pd.testing.assert_frame_equal(C.smooth_world(raw),raw)

    def test_visibility_and_timeline_are_never_smoothed(self):
        """Only the required XYZ coordinates receive the offline filter."""
        raw = world_fixture();actual=C.smooth_world(raw)
        for key in ("frame","time","image_width","image_height","LEFT_HIP_visibility"):
            np.testing.assert_array_equal(actual[key],raw[key])

    def test_parity_tolerance_boundary(self):
        """Only the prespecified absolute inference tolerance is accepted."""
        saved=world_fixture().drop(columns="world_pose_detected")
        fresh=saved.copy();fresh.loc[0,"LEFT_HIP_x"] += .9e-6
        self.assertTrue(C.extraction_parity(fresh,saved)["passed"])
        fresh.loc[0,"LEFT_HIP_x"] += .2e-6
        self.assertFalse(C.extraction_parity(fresh,saved)["passed"])

    def test_missingness_difference_blocks_parity(self):
        """Tiny finite errors cannot excuse a changed NaN mask."""
        saved=world_fixture().drop(columns="world_pose_detected");fresh=saved.copy()
        fresh.loc[0,"LEFT_HIP_x"]=np.nan
        self.assertFalse(C.extraction_parity(fresh,saved)["NaN_mask_agreement"])
        self.assertFalse(C.extraction_parity(fresh,saved)["passed"])

    def test_count_dimensions_and_detection_must_match(self):
        """Frame count, portrait shape and detection flags remain exact gates."""
        saved=world_fixture().drop(columns="world_pose_detected")
        self.assertFalse(C.extraction_parity(saved.iloc[:-1],saved)["passed"])
        for column,value in (("image_width",1280),("pose_detected",False),("frame",100)):
            fresh=saved.copy();fresh.loc[0,column]=value
            self.assertFalse(C.extraction_parity(fresh,saved)["passed"])

    def test_projection_requires_explicit_source_and_visual_evidence(self):
        """A fully documented synthetic fixture passes; no visual pass defaults."""
        source=dict(processed_frame_verified=True,origin_convention_verified=True,pixel_distortion_state_verified=True)
        checks=dict(positive_depth=True,portrait_orientation=True,projection_math_verified=True)
        review=dict(status="pass",reviewer="synthetic fixture",evidence_sha256="0"*64)
        self.assertTrue(C.projection_gate(source,checks,review)["passed"])
        self.assertFalse(C.projection_gate(source,checks,{})["passed"])

    def test_small_pixel_error_never_resolves_unknown_transform(self):
        """Unverified source geometry blocks even a visually approved fixture."""
        checks=dict(positive_depth=True,portrait_orientation=True,projection_math_verified=True,median_pixel_error=0)
        self.assertFalse(C.projection_gate({},checks,dict(status="pass",reviewer="fixture",evidence_sha256="1"))["passed"])

    def test_corrected_cohort_is_conditional_and_unique(self):
        """Both the sealed flag and complete distinct corrected manifest are required."""
        complete=[dict(subject=s,camera=c) for s in C.SUBJECTS for c in C.CAMERAS]
        self.assertFalse(C.corrected_eligible(dict(all_45_pairs_cycle_identity_verified=False,corrected_45_manifest=complete)))
        self.assertFalse(C.corrected_eligible(dict(all_45_pairs_cycle_identity_verified=True,corrected_45_manifest=None)))
        self.assertTrue(C.corrected_eligible(dict(all_45_pairs_cycle_identity_verified=True,corrected_45_manifest=complete)))
        self.assertFalse(C.corrected_eligible(dict(all_45_pairs_cycle_identity_verified=True,corrected_45_manifest=[complete[0]]*45)))

    def test_output_containment_and_symlink_resolution(self):
        """Traversal and resolved symlink escapes cannot enter protected trees."""
        with self.assertRaises(ValueError):C.resolve_output_dir("outputs/validation_extensions/timing/v3")
        with self.assertRaises(ValueError):C.resolve_output_dir("outputs/validation_extensions/coordinates/../escape")
        real_resolve=Path.resolve
        candidate=C.OUTPUT_ROOT/"synthetic_link"
        def resolved(path,*args,**kwargs):
            """Model a symlink without requiring elevated Windows link privileges."""
            return ROOT/"src" if path==candidate else real_resolve(path,*args,**kwargs)
        with mock.patch.object(Path,"resolve",resolved):
            with self.assertRaises(ValueError):C.resolve_output_dir(candidate)

    def test_exclusive_creation_preserves_existing_bytes(self):
        """An existing destination always refuses replacement."""
        with tempfile.TemporaryDirectory() as name:
            path=Path(name)/"existing.json";C.write_new(path,b"original")
            with self.assertRaises(FileExistsError):C.write_new(path,b"replacement")
            self.assertEqual(path.read_bytes(),b"original")

    def test_protected_session_a_write_is_rejected(self):
        """The new writer cannot edit even an existing numerical Session A file."""
        with self.assertRaises(ValueError):C.write_new(C.TIMING_ROOT/"protocol.json",b"forbidden")

    def test_optional_provenance_never_becomes_required(self):
        """Public checksum validation never opens diagnostic provenance."""
        source=C.TIMING_ROOT/"timing_handoff.json"
        spec=dict(public_dependencies={C.relative(source):C.digest(source)},
            provenance_policy=dict(diagnostics_required_for_numerical_replay=False),
            optional_local_provenance={"diagnostics/absent_private_evidence.png":dict(required=False,scope="local_only")})
        real_digest=C.digest
        def public_only(path):
            """Fail any unexpected attempt to hash local diagnostic evidence."""
            self.assertFalse(Path(path).resolve().is_relative_to(ROOT/"diagnostics"))
            return real_digest(path)
        with mock.patch.object(C,"digest",side_effect=public_only):C.verify_public_dependencies(spec)
        spec["public_dependencies"][C.relative(source)]="0"*64
        with self.assertRaises(ValueError):C.verify_public_dependencies(spec)

    def test_corrupt_checkpoint_is_refused(self):
        """Corrupted public hashes stop continuation without modifying sources."""
        with tempfile.TemporaryDirectory() as name:
            directory=Path(name)
            C.write_json(directory/"fixture_receipt.json",dict(files={C.relative(C.TIMING_ROOT/"protocol.json"):"0"*64},implementation_sha256={}))
            with self.assertRaises(ValueError):C.verify_receipt(directory,"fixture")

    def test_only_declared_verification_source_transition_is_accepted(self):
        """A test correction cannot excuse core edits or changed science bytes."""
        old = {CORE_SOURCE: "a"*64, TEST_SOURCE: "b"*64}
        new = {CORE_SOURCE: "a"*64, TEST_SOURCE: "c"*64}
        amendment = dict(schema_version=1, changed_source_paths=[TEST_SOURCE],
            scientific_outputs_changed=False, original_implementation_sha256=old,
            current_implementation_sha256=new)
        validate_verification_transition(amendment, old, new)
        for field, value in (("scientific_outputs_changed", True),
                             ("changed_source_paths", [CORE_SOURCE]),
                             ("original_implementation_sha256", {})):
            altered = copy.deepcopy(amendment); altered[field] = value
            with self.assertRaises(ValueError):
                validate_verification_transition(altered, old, new)
        altered = copy.deepcopy(new); altered[CORE_SOURCE] = "d"*64
        with self.assertRaises(ValueError):
            validate_verification_transition(amendment, old, altered)

    def test_strict_json_preserves_null(self):
        """Non-finite numbers serialize as null and nonstandard NaN is rejected."""
        self.assertEqual(json.loads(C.encoded(dict(missing=np.nan))),dict(missing=None))
        with tempfile.TemporaryDirectory() as name:
            p=Path(name)/"invalid.json";p.write_text('{"value":NaN}')
            with self.assertRaises(ValueError):C.read_json(p)

    def test_unprepared_stage_refuses_without_writes(self):
        """Continuation requires a real sealed preparation and passing gates."""
        for stage in ("run","finalize"):
            with self.assertRaises(FileNotFoundError):
                C.main(["--stage",stage,"--output-dir",str(C.OUTPUT_ROOT/"unprepared_test_fixture")])



class PreparedNumericalTests(unittest.TestCase):
    """Verify the actual prepared baseline and public numerical replay sources.

    Attributes:
        spec (dict): Sealed protocol.
        baseline (dict): Reconstructed Method 1 metrics and parity evidence.
        frozen (list[dict]): Exact frozen timing manifest.
    """

    @classmethod
    def setUpClass(cls):
        """Read required preparation artifacts without acquisition inputs.

        Returns:
            None: Initializes public numerical fixtures.
        """
        runtime_owner()
        cls.spec=C.read_json(OUTPUT/"protocol.json")
        cls.baseline=C.read_json(OUTPUT/"method1_baseline_parity.json")
        cls.frozen=C.read_json(OUTPUT/"frozen_42_manifest.json")["records"]

    def test_actual_handoff_and_manifest_are_frozen(self):
        """The original offsets, frames and depth anchors are copied exactly."""
        handoff,checksum=C.validated_handoff()
        self.assertEqual(self.spec["timing_handoff_sha256"],checksum)
        self.assertEqual(self.frozen,handoff["frozen_42_manifest"])
        self.assertFalse(self.spec["corrected_45_eligible"])

    def test_preparation_receipt_and_public_dependencies(self):
        """Actual preparation numerical bytes and current implementations are sealed."""
        verify_sealed_stage("prepare");C.verify_public_dependencies(self.spec)

    def test_actual_protocol_settings_and_height_cap(self):
        """The approved model, inference and final figure settings are immutable."""
        extract=self.spec["extraction"]
        for key,value in dict(model_complexity=2,smooth_landmarks=True,enable_segmentation=False,
                min_detection_confidence=.5,min_tracking_confidence=.5).items():self.assertEqual(extract[key],value)
        self.assertEqual(extract["required_landmark_ids"],[11,12,23,24,25,26,27,28])
        self.assertEqual(self.spec["figure"]["inches"],[6.11,7.6])
        self.assertEqual(self.spec["figure"]["pixels"],[1833,2280])
        self.assertEqual(self.spec["figure"]["dpi"],300)
        self.assertIsNone(self.spec["figure"]["bbox_inches"])
        self.assertGreaterEqual(self.spec["figure"]["tick_points"],9)

    def test_all_45_inputs_and_numerical_calibrations_present(self):
        """Inventory membership and calibration mathematics need no local pickles."""
        inventory=C.read_json(OUTPUT/"input_inventory.json")
        self.assertEqual(len(inventory["candidates"]),45)
        self.assertEqual(sum(r["retained_frozen_pair"] for r in inventory["candidates"]),42)
        for subject in C.read_json(OUTPUT/"calibration_inputs.json").values():
            self.assertFalse(subject["processed_trc_to_calibration_frame_verified"])
            for cal in subject["views"].values():C.validate_calibration(cal)

    def test_actual_frozen_denominators_and_exact_frame_ids(self):
        """Preserve all 22,860 frames and 131 existing repetition-view windows."""
        expected={"Cam0":(9,4774,28),"Cam1":(8,4433,25),"Cam2":(9,4766,28),"Cam3":(8,4437,25),"Cam4":(8,4450,25)}
        self.assertEqual(self.baseline["total_frames"],22860)
        self.assertEqual(self.baseline["repetition_view_pairs"],131)
        for row in self.baseline["frozen_support"]:
            self.assertEqual((row["pairs"],row["frames"],row["repetition_view_pairs"]),expected[row["camera"]])
        for row in self.frozen:
            table=C.load_numeric(OUTPUT/f"method1_scoring/{row['subject']}/{row['camera']}.csv")
            self.assertEqual(table.frame.astype(int).tolist(),row["scored_frame_ids"])
            self.assertTrue((table.time>row["fitting_boundary_seconds"]).all())
            np.testing.assert_allclose(table.lab_time,table.time+row["applied_offset_seconds"],atol=1e-12,rtol=0)

    def test_actual_trial_metrics_replay_from_public_scoring_tables(self):
        """Recompute every stored raw baseline metric from saved numerical pairs."""
        from src.lab_validation.compare_validation_metrics import _metrics
        by_key={(r["subject"],r["camera"],r["measurement"]):r for r in self.baseline["trials"]}
        for manifest in self.frozen:
            table=C.load_numeric(OUTPUT/f"method1_scoring/{manifest['subject']}/{manifest['camera']}.csv")
            saved=C.read_json(ROOT/manifest["sources"]["metrics.json"])["primary_raw_mediapipe_vs_lab"]
            for measure in C.MEASURES:
                replay=_metrics(table[measure+"_predicted"],table[measure+"_lab"])
                row=by_key[manifest["subject"],manifest["camera"],measure]
                for field,value in replay.items():
                    self.assertLessEqual(C.maximum_difference(value,saved[measure][field]),1e-12)
                    self.assertLessEqual(C.maximum_difference(value,row[field]),1e-12)

    def test_actual_table2_s1_parity_limits(self):
        """Trial/view/camera-balanced parity never uses rounded manuscript values."""
        self.assertTrue(self.baseline["passed"])
        for name in ("maximum_trial_metric_difference","maximum_view_summary_difference","maximum_camera_balanced_difference"):
            self.assertLessEqual(self.baseline[name],1e-12)
        reference=C.read_json(C.QC_ROOT/"lab_agreement_pooled_qc.json")["rows"]
        for row in self.baseline["camera_balanced"]:
            expected=next(r for r in reference if r["cohort"]=="camera_balanced_42" and r["measurement"]==row["measurement"])[row["metric"]]
            self.assertLessEqual(C.maximum_difference(row["value"],expected),1e-12)

    def test_public_replay_does_not_require_diagnostic_provenance(self):
        """Replacing all optional evidence with absent paths does not weaken hashes."""
        spec=copy.deepcopy(self.spec)
        spec["optional_local_provenance"]={"diagnostics/nonexistent/evidence.png":dict(required=False,scope="local_only")}
        C.verify_public_dependencies(spec)

    def test_protocol_preserves_five_angular_baselines(self):
        """Depth is unchanged; all four approved coordinate stages are explicit."""
        self.assertEqual(len(C.MEASURES),5)
        self.assertNotIn("squat_depth",C.MEASURES)
        self.assertEqual(self.spec["authorized_execution_stages"],["prepare","pilot","run","finalize"])



class RotationAndCoordinateTests(unittest.TestCase):
    """Test qualified geometry and fixed-support calculations with numerical fixtures."""

    @classmethod
    def setUpClass(cls):
        """Configure an owned numerical-only scratch runtime."""
        runtime_owner()

    def test_rotation_composition_and_inverse(self):
        """Hand-built active rotations reproduce the pinned inverse composition."""
        ry=np.array([[0,0,1],[0,1,0],[-1,0,0.]])
        rz=np.diag([-1.,-1,1])
        q=C.BACKWALL_TO_OPENSIM
        np.testing.assert_allclose(q,np.linalg.inv(rz@ry),atol=1e-12,rtol=0)
        np.testing.assert_allclose(q.T@q,np.eye(3),atol=1e-12,rtol=0)
        self.assertEqual(np.linalg.det(q),1)

    def test_alternate_order_changes_chirality(self):
        """The alternate Euler order is distinguishable, not a fitted equivalent."""
        ry=np.array([[0,0,1],[0,1,0],[-1,0,0.]])
        rz=np.diag([-1.,-1,1])
        alternate=np.linalg.inv(ry@rz)
        self.assertFalse(np.array_equal(alternate,C.BACKWALL_TO_OPENSIM))
        np.testing.assert_array_equal(alternate@[0,0,1],-C.BACKWALL_TO_OPENSIM@[0,0,1])

    def test_unsigned_inclination_edge_cases(self):
        """Upright/horizontal/downward and opposite lateral signs have exact meaning."""
        actual=C.unsigned_inclination([[0,-1,0],[1,0,0],[-1,0,0],[0,1,0],[0,0,1],[np.nan,1,0]])
        np.testing.assert_allclose(actual,[0,90,90,180,np.nan,np.nan],atol=1e-12,rtol=0,equal_nan=True)

    def test_vector_reference_is_translation_and_unit_invariant(self):
        """Unknown endpoint translation cancels before camera-plane inclination."""
        table=pd.DataFrame({"time":[0.,1.,2.]})
        points={"R_Shoulder":[0,2,0],"L_Shoulder":[0,2,0],"R_HJC":[0,1,0],"L_HJC":[0,1,0]}
        for name,p in points.items():
            for a,v in zip("XYZ",p):table[name+"_"+a]=v
        cal=calibration_fixture()
        original=C.camera_plane_reference(table,cal,[.5,1.5])[0]
        shifted=table.copy()
        for name in points:
            for a,translation in zip("XYZ",[800,-700,300]):
                shifted[name+"_"+a]=(shifted[name+"_"+a]+translation)*1000
        np.testing.assert_allclose(C.camera_plane_reference(shifted,cal,[.5,1.5])[0],original,atol=1e-12,rtol=0)
        np.testing.assert_array_equal(original,[0,0])

    def test_vector_reference_respects_raw_endpoint_gaps(self):
        """No orthographic reference extrapolates or bridges missing shoulder data."""
        table=pd.DataFrame({"time":[0.,1.,2.,3.,4.]})
        for name in ("R_Shoulder","L_Shoulder","R_HJC","L_HJC"):
            for a in "XYZ":table[name+"_"+a]=2. if "Shoulder" in name and a=="Y" else 0.
        table.loc[2,"R_Shoulder_X"]=np.nan
        angles,_=C.camera_plane_reference(table,calibration_fixture(),[-.1,.5,1.5,2.5,3.5,4.1])
        self.assertEqual(np.isfinite(angles).tolist(),[False,True,False,False,True,False])

    def test_world_joint_angles_are_rigid_rotation_invariant(self):
        """Internal angles do not require a registered world gravity axis."""
        raw=world_fixture(2)
        for side in ("LEFT","RIGHT"):
            for name,point in (("SHOULDER",[0,1,0]),("HIP",[0,0,0]),("KNEE",[1,0,0]),("ANKLE",[1,-1,0])):
                for axis,value in zip("xyz",point):raw[side+"_"+name+"_"+axis]=value
        actual=C.coordinate_angles(raw,"world_3d_metric")
        rotated=raw.copy()
        for name in C.REQUIRED:
            p=raw[[name+"_"+a for a in "xyz"]].to_numpy()@C.BACKWALL_TO_OPENSIM.T+[3,4,5]
            for i,a in enumerate("xyz"):rotated[name+"_"+a]=p[:,i]
        after=C.coordinate_angles(rotated,"world_3d_metric")
        for measure in actual:
            np.testing.assert_allclose(actual[measure],[90,90],atol=1e-12,rtol=0)
            np.testing.assert_allclose(after[measure],actual[measure],atol=1e-12,rtol=0)

    def test_image_angles_use_pixel_aspect_ratio(self):
        """Image-plane vertical scaling is height and horizontal scaling is width."""
        raw=world_fixture(1)
        for side in ("LEFT","RIGHT"):
            for name,point in (("SHOULDER",[0,-1,0]),("HIP",[0,0,0]),("KNEE",[1,1,0]),("ANKLE",[1,2,0])):
                for axis,value in zip("xyz",point):raw[side+"_"+name+"_"+axis]=value
        actual=C.coordinate_angles(raw,"image_2d_plane")["right_knee"][0]
        expected=np.degrees(np.arccos(-1280/np.hypot(720,1280)))
        self.assertAlmostEqual(actual,expected,places=12)

    def test_raw_metrics_and_constant_correlation(self):
        """Hand-calculated errors retain video-minus-lab sign and null constants."""
        result=C.agreement([2,4,6],[1,2,3])
        self.assertEqual(result["MAE"],2)
        self.assertAlmostEqual(result["RMSE"],np.sqrt(14/3))
        self.assertEqual(result["signed_bias"],2)
        self.assertAlmostEqual(result["r"],1)
        self.assertIsNone(C.agreement([1,1,1],[1,2,3])["r"])

    def test_missing_scoring_row_blocks_without_shrinking(self):
        """Missing world or reference angles cannot change the analysis denominator."""
        result=C.agreement([1,np.nan,3],[1,2,3])
        self.assertEqual(result["frame_count"],3)
        self.assertEqual(result["finite_pair_count"],2)
        self.assertEqual(result["status"],"blocked")
        self.assertIsNone(result["MAE"])

    def test_equal_camera_weighting_and_subject_pairing(self):
        """Unbalanced participant counts cannot silently become pooled weighting."""
        rows=[]
        for camera in C.CAMERAS:
            subjects=["subject2","subject3"] if camera=="Cam0" else ["subject3"]
            for subject in subjects:
                value=10 if camera=="Cam0" else 0
                rows.append(dict(subject=subject,camera=camera,measurement="right_knee",method="fixture",
                    status="complete",frame_count=100,repetitions=3,MAE=value,RMSE=value,signed_bias=value,r=None))
        views,overall,contrasts,pairs=C.summarize_trials(rows)
        mae=next(r for r in overall if r["metric"]=="MAE")
        self.assertEqual(mae["value"],2)
        contrast=next(r for r in contrasts if r["comparison_camera"]=="Cam0")
        self.assertEqual(contrast["n"],1)
        self.assertEqual(contrast["median"],-10)
        self.assertEqual(contrast["positive_count"],0)

    def test_visual_reviews_cannot_default_to_pass(self):
        """Each reviewer decision is explicit and bound to the exact evidence hash."""
        rows=[dict(camera=c,optional_local_provenance={f"diagnostics/{c}.png":dict(sha256="a"*64)})
              for c in C.CAMERAS]
        with self.assertRaises(ValueError):C.validate_pilot_review({},rows)
        review=dict(reviewer="Synthetic fixture",views={c:dict(status="pass",notes="fixture",
            evidence_sha256={f"diagnostics/{c}.png":"a"*64}) for c in C.CAMERAS})
        self.assertTrue(C.validate_pilot_review(review,rows))
        review["views"]["Cam0"]["status"]="uncertain"
        self.assertFalse(C.validate_pilot_review(review,rows))
        review["views"]["Cam1"]["evidence_sha256"]={}
        with self.assertRaises(ValueError):C.validate_pilot_review(review,rows)

    def test_figure_geometry_with_numerical_fixture(self):
        """Six dense panels fit the approved width/height at nine-point minimum."""
        from matplotlib import pyplot as plt
        views=[];phases=[]
        for row,base in enumerate(("knee","hip","trunk_inclination")):
            methods=("image_3d_scaled","image_2d_plane","world_3d_metric") if row<2 else ("original_2d_vs_3d","orthographic_camera_plane")
            measures=["left_"+base,"right_"+base] if row<2 else [base]
            for mi,method in enumerate(methods):
                for measure in measures:
                    views.extend(dict(camera=c,measurement=measure,method=method,metric="MAE",
                                      mean=float(5+mi+i)) for i,c in enumerate(C.CAMERAS))
                measure="right_"+base if row<2 else base
                phases.extend(dict(camera=c,measurement=measure,method=method,phase=p,
                    median=float((mi+1)*np.sin(p*np.pi/100)+(2 if c=="Cam0" else 0)))
                    for c in ("Cam2","Cam0") for p in range(101))
        fig,geometry,plotted=C.publication_figure(OUTPUT,views,phases,save=False)
        try:
            self.assertEqual(geometry["pixels"],[1833,2280])
            self.assertTrue(geometry["zero_clipping"])
            self.assertTrue(geometry["zero_text_overlap"])
            self.assertGreaterEqual(geometry["minimum_font_points"],9)
            self.assertEqual(len(plotted),30)
        finally:plt.close(fig)


class PreparedRotationTests(unittest.TestCase):
    """Verify actual all-subject rotation evidence from public numerical snapshots."""

    @classmethod
    def setUpClass(cls):
        """Load public source-convention and calibration evidence."""
        runtime_owner()
        cls.cal=C.read_json(OUTPUT/"calibration_inputs.json")
        cls.labs={s:C.load_numeric(OUTPUT/f"laboratory_inputs/{s}.csv") for s in C.SUBJECTS}
        cls.evidence=C.read_json(OUTPUT/"rotation_verification.json")
        cls.spec=C.read_json(OUTPUT/"protocol.json")

    def test_rotation_evidence_replays_without_mediapipe(self):
        """Rebuild all gravity and chirality evidence without MP landmarks or raw TRCs."""
        self.assertEqual(C.rotation_evidence(self.cal,self.labs),self.evidence)
        self.assertTrue(self.evidence["passed"])
        self.assertFalse(self.evidence["mediapipe_used"])
        self.assertFalse(self.evidence["historical_registration_proved"])

    def test_all_45_gravity_checks(self):
        """Exact laboratory vertical passes every camera without standing correction."""
        rows=self.evidence["rows"]
        self.assertEqual(len(rows),45)
        self.assertGreater(min(r["upward_cosine"] for r in rows),.98)
        self.assertAlmostEqual(min(r["upward_cosine"] for r in rows),.9924385359862474,places=12)
        self.assertTrue(all(r["checkerboard_rotation_yy"]>0 for r in rows))

    def test_cam2_chirality_and_alternate_branches(self):
        """Reject wrong composition and upside-down branches by independent geometry."""
        alternate=np.linalg.inv(np.array([[0,0,1],[0,1,0],[-1,0,0]])@np.diag([-1.,-1,1]))
        upside=np.array([[0,0,1],[0,1,0],[-1,0,0.]])
        for subject in self.evidence["subjects"]:
            right=np.array(subject["standing_right_minus_left_unit_vector"])
            r=np.array(self.cal[subject["subject"]]["views"]["Cam2"]["rotation"])
            self.assertLess((r@C.BACKWALL_TO_OPENSIM@right)[0],0)
            self.assertGreater((r@alternate@right)[0],0)
            self.assertLess(-(r@upside@[0,1,0])[1],0)

    def test_subject8_exception_is_explicit_and_not_relabelled(self):
        """Only Subject 8 has reversed physical optical order; frozen labels remain."""
        for row in self.evidence["subjects"]:
            self.assertEqual(row["approved_reversed_nominal_order"],row["subject"]=="subject8")
        self.assertIn("subject8",self.spec["projection"]["nominal_label_exception"])
        frozen=C.read_json(OUTPUT/"frozen_42_manifest.json")["records"]
        self.assertTrue(all(r["view_angle_degrees"]==C.CAMERAS[r["camera"]] for r in frozen))

    def test_source_registration_limitation_and_world_trunk_withholding(self):
        """Qualified source use never becomes an unsupported historical/world claim."""
        projection=self.spec["projection"]
        self.assertEqual(projection["source_commit"],C.SOURCE_COMMIT)
        self.assertFalse(projection["origin_used"])
        self.assertFalse(projection["historical_registration_proved"])
        self.assertIn("perspective",projection["limitation"])
        self.assertIn("withheld",projection["world_trunk_agreement"])


class PilotNumericalTests(unittest.TestCase):
    """Replay all five actual pilot bundles without opening any diagnostic image."""

    @classmethod
    def setUpClass(cls):
        """Load the actual sealed five-view pilot."""
        runtime_owner()
        cls.report=C.read_json(OUTPUT/"pilot_report.json")
        cls.inventory=C.read_json(OUTPUT/"input_inventory.json")["candidates"]

    def test_actual_pilot_completion_and_review(self):
        """The batch gate requires five passing numerical and explicit visual results."""
        C.verify_receipt(OUTPUT,"pilot")
        self.assertTrue(self.report["downstream_batch_authorized"])
        self.assertTrue(self.report["all_five_extraction_parity_passed"])
        self.assertTrue(self.report["qualified_rotation_checks_passed"])
        self.assertTrue(C.validate_pilot_review(self.report["explicit_visual_review"],self.report["views"]))
        self.assertEqual(len(self.report["views"]),5)

    @unittest.skipUnless((OUTPUT/'fresh_image_landmarks/subject2/Cam0.csv').is_file(), 'Fresh-image historical replay is not distributed')
    def test_actual_image_parity_replay(self):
        """Recompute every image XYZ/visibility/missingness gate from saved CSVs."""
        for row in self.report["views"]:
            source=next(r for r in self.inventory if (r["subject"],r["camera"])==("subject2",row["camera"]))
            fresh=C.load_numeric(OUTPUT/f"fresh_image_landmarks/subject2/{row['camera']}.csv")
            saved=pd.read_csv(ROOT/source["image_landmarks"])
            self.assertEqual(C.extraction_parity(fresh,saved),row["extraction_parity"])
            self.assertEqual(len(fresh),471)

    def test_actual_world_smoothing(self):
        """Replay one and only one SG11/2 pass on the uninterrupted world timeline."""
        for row in self.report["views"]:
            folder=OUTPUT/f"world_landmarks/subject2/{row['camera']}"
            raw=C.load_numeric(folder/"pose_world_landmarks.csv")
            smoothed=C.load_numeric(folder/"pose_world_landmarks_smoothed.csv")
            pd.testing.assert_frame_equal(C.smooth_world(raw),smoothed,check_exact=False,atol=1e-12,rtol=0)
            self.assertEqual(len(raw),row["decoder"]["decoded_frame_count"])

    def test_actual_orthographic_diagnostic_replay(self):
        """Raw numerical endpoints reproduce diagnostic directions without an origin."""
        laboratory=C.load_numeric(OUTPUT/"laboratory_inputs/subject2.csv")
        calibrations=C.read_json(OUTPUT/"calibration_inputs.json")["subject2"]["views"]
        for row in self.report["views"]:
            table=C.load_numeric(OUTPUT/f"pilot_angular_inputs/subject2/{row['camera']}.csv")
            reference,vectors=C.camera_plane_reference(laboratory,calibrations[row["camera"]],table.lab_time)
            np.testing.assert_allclose(reference,table.orthographic_trunk_degrees,atol=1e-12,rtol=0)
            np.testing.assert_allclose(vectors,table[["camera_vector_x_mm","camera_vector_y_mm","camera_vector_z_mm"]],atol=1e-12,rtol=0)

    def test_actual_dimensions_and_excluded_view_offsets(self):
        """Portrait decoding is exact; excluded views remain diagnostic only."""
        for row in self.report["views"]:
            self.assertEqual(row["decoder"]["decoded_dimensions"],[[720,1280]])
            self.assertTrue(row["decoder"]["one_uninterrupted_pass"])
            self.assertEqual(row["retained_frozen_pair"],row["camera"] in {"Cam0","Cam2"})
            self.assertEqual(row["diagnostic_offset_role"],"frozen42_saved_offset" if row["retained_frozen_pair"]
                             else "v3_audited_offset_for_excluded_view_diagnostics_only")

    def test_optional_evidence_is_publicly_replayable_metadata(self):
        """Images remain optional; numerical tests check their bindings without access."""
        for row in self.report["views"]:
            for path,evidence in row["optional_local_provenance"].items():
                self.assertTrue(path.startswith("diagnostics/validation_extensions_coordinates/v2_"))
                self.assertFalse(evidence["required"])
                self.assertEqual(evidence["scope"],"local_only")
                self.assertEqual(len(evidence["sha256"]),64)
                self.assertIn("not_pixel_registration",evidence["role"])


class FinalNumericalTests(unittest.TestCase):
    """Require and independently replay actual complete frozen-cohort results."""

    @classmethod
    def setUpClass(cls):
        """Load only public coordinate and image-landmark numerical outputs."""
        runtime_owner()
        cls.report=C.read_json(OUTPUT/"results_summary.json")
        cls.trials=C.read_json(OUTPUT/"coordinate_trial_metrics.json")["rows"]
        cls.views=C.read_json(OUTPUT/"coordinate_view_summary.json")["rows"]
        cls.overall=C.read_json(OUTPUT/"coordinate_camera_balanced.json")["rows"]
        cls.contrasts=C.read_json(OUTPUT/"coordinate_paired_contrasts.json")["rows"]
        cls.phases=C.read_json(OUTPUT/"phase_summary.json")["rows"]
        cls.frozen=C.read_json(OUTPUT/"frozen_42_manifest.json")["records"]

    def test_complete_final_handoff_and_receipt(self):
        """The actual handoff checksum binds all mandatory numerical files."""
        C.verify_receipt(OUTPUT,"finalize")
        path=OUTPUT/"coordinate_handoff.json"
        self.assertEqual((OUTPUT/"coordinate_handoff.sha256").read_text().split(),[C.digest(path),path.name])
        handoff=C.read_json(path)
        self.assertEqual(handoff["status"],"complete")
        self.assertIsNone(handoff["corrected_45_manifest"])
        self.assertEqual(handoff["frozen_42_manifest"],self.frozen)
        for name,expected in handoff["public_dependencies"].items():
            self.assertTrue(name.startswith("outputs/"))
            self.assertEqual(C.PUBLIC_RELEASE.verify_binding(name,expected),expected)

    def test_full_extraction_parity_all_45(self):
        """All 45 actual fresh image bundles independently match original extraction."""
        extraction=C.read_json(OUTPUT/"extraction_45.json")
        inventory=C.read_json(OUTPUT/"input_inventory.json")["candidates"]
        self.assertEqual(len(extraction["views"]),45)
        self.assertTrue(extraction["all_45_extraction_parity_passed"])
        for row in extraction["views"]:
            subject,camera=row["subject"],row["camera"]
            C.verify_receipt(OUTPUT,f"{subject}_{camera}")
            raw=C.load_numeric(OUTPUT/f"world_landmarks/{subject}/{camera}/pose_world_landmarks.csv")
            self.assertEqual(raw.frame.astype(int).tolist(),list(range(row['decoder']['decoded_frame_count'])))
            self.assertTrue(row['extraction_parity']['passed'])

    @unittest.skipUnless((OUTPUT/'fresh_image_landmarks/subject2/Cam0.csv').is_file(), 'Fresh-image historical replay is not distributed')
    def test_fresh_image_landmark_parity_replay_all_45(self):
        """Independently repeat the historical image gate when fresh CSVs exist."""
        extraction=C.read_json(OUTPUT/'extraction_45.json')
        inventory=C.read_json(OUTPUT/'input_inventory.json')['candidates']
        for row in extraction['views']:
            subject,camera=row['subject'],row['camera']
            source=next(r for r in inventory if (r["subject"],r["camera"])==(subject,camera))
            fresh=C.load_numeric(OUTPUT/f"fresh_image_landmarks/{subject}/{camera}.csv")
            self.assertEqual(C.extraction_parity(fresh,pd.read_csv(ROOT/source["image_landmarks"])),row["extraction_parity"])

    def test_all_world_smoothing_and_visibility(self):
        """All metric world outputs replay from raw numerical data with gaps intact."""
        for subject in C.SUBJECTS:
            for camera in C.CAMERAS:
                folder=OUTPUT/f"world_landmarks/{subject}/{camera}"
                raw=C.load_numeric(folder/"pose_world_landmarks.csv")
                actual=C.load_numeric(folder/"pose_world_landmarks_smoothed.csv")
                pd.testing.assert_frame_equal(C.smooth_world(raw),actual,check_exact=False,atol=1e-12,rtol=0)
                for col in [c for c in raw if c.endswith("_visibility")]:
                    np.testing.assert_array_equal(raw[col],actual[col])

    def test_every_definition_keeps_exact_frozen_support(self):
        """Each of fourteen definitions uses all 22,860 frames and 131 windows."""
        rows=C.read_json(OUTPUT/"scoring_support.json")["rows"]
        self.assertEqual(len(rows),42*14)
        for record in self.frozen:
            selected=[r for r in rows if (r["subject"],r["camera"])==(record["subject"],record["camera"])]
            self.assertEqual(len(selected),14)
            for row in selected:
                self.assertEqual(row["frame_ids"],record["scored_frame_ids"])
                self.assertEqual(row["repetition_windows"],len(record["scoring_event_windows"]))
        totals={}
        for row in rows:
            key=(row["measurement"],row["method"])
            n,reps=totals.get(key,(0,0))
            totals[key]=(n+row["frame_count"],reps+row["repetition_windows"])
        self.assertEqual(set(totals.values()),{(22860,131)})

    def test_joint_and_orthographic_scoring_replay(self):
        """Recompute every eligible definition from saved landmarks/raw-marker snapshots."""
        calibrations=C.read_json(OUTPUT/"calibration_inputs.json")
        labs={s:C.load_numeric(OUTPUT/f"laboratory_inputs/{s}.csv") for s in C.SUBJECTS}
        for record in self.frozen:
            s,c=record["subject"],record["camera"]
            replay=C.build_scoring_table(OUTPUT,record,calibrations[s]["views"][c],labs[s])
            actual=C.load_numeric(OUTPUT/f"coordinate_scoring/{s}/{c}.csv")
            pd.testing.assert_frame_equal(replay,actual,check_exact=False,atol=1e-12,rtol=0)

    def test_raw_trial_metrics_replay(self):
        """Every MAE/RMSE/bias/correlation is recalculated on complete saved support."""
        for record in self.frozen:
            s,c=record["subject"],record["camera"]
            table=C.load_numeric(OUTPUT/f"coordinate_scoring/{s}/{c}.csv")
            for (measure,method),group in table.groupby(["measurement","method"],sort=False):
                actual=next(r for r in self.trials if (r["subject"],r["camera"],r["measurement"],r["method"])==(s,c,measure,method))
                for key,value in C.agreement(group.predicted,group.reference).items():
                    if isinstance(value,str):self.assertEqual(value,actual[key])
                    else:self.assertLessEqual(C.maximum_difference(value,actual[key]),1e-12)

    def test_method1_trial_view_and_camera_parity(self):
        """Coordinate preparation and final Method 1 retain exact frozen Table 2/S1 values."""
        baseline=C.read_json(OUTPUT/"method1_baseline_parity.json")
        for row in baseline["trials"]:
            method="original_2d_vs_3d" if row["measurement"]=="trunk_inclination" else "image_3d_scaled"
            actual=next(r for r in self.trials if (r["subject"],r["camera"],r["measurement"],r["method"])==
                        (row["subject"],row["camera"],row["measurement"],method))
            for new,old in (("MAE","MAE_degrees"),("RMSE","RMSE_degrees"),("signed_bias","mean_bias_degrees"),("r","correlation")):
                self.assertLessEqual(C.maximum_difference(actual[new],row[old]),1e-12)
        for row in baseline["camera_balanced"]:
            mapping={"MAE":"MAE","RMSE":"RMSE","mean_bias":"signed_bias","correlation":"r"}
            if row["metric"] not in mapping:continue
            method="original_2d_vs_3d" if row["measurement"]=="trunk_inclination" else "image_3d_scaled"
            actual=next(r for r in self.overall if (r["measurement"],r["method"],r["metric"])==
                        (row["measurement"],method,mapping[row["metric"]]))
            self.assertLessEqual(C.maximum_difference(actual["value"],row["value"]),1e-12)

    def test_summaries_and_paired_contrasts_replay(self):
        """Verify camera balancing, all paired n/quartiles and positive counts."""
        views,overall,contrasts,paired=C.summarize_trials(self.trials)
        self.assertEqual(views,self.views)
        self.assertEqual(overall,self.overall)
        self.assertEqual(contrasts,self.contrasts)
        self.assertEqual(len(contrasts),14*4)
        for row in contrasts:
            self.assertEqual(row["n"],9 if row["comparison_camera"]=="Cam0" else 8)
        self.assertEqual(paired,C.read_json(OUTPUT/"coordinate_paired_values.json")["rows"])

    def test_phase_repetition_and_anchor_replay(self):
        """All 131 windows use laboratory-defined bottoms and unchanged anchor boundaries."""
        waves=[];biases=[]
        for record in self.frozen:
            table=C.load_numeric(OUTPUT/f"coordinate_scoring/{record['subject']}/{record['camera']}.csv")
            wave,bias=C.phase_table(table,record)
            waves.extend(wave);biases.extend(bias)
        actual=C.load_numeric(OUTPUT/"phase_repetition_errors.csv")
        pd.testing.assert_frame_equal(pd.DataFrame(waves),actual,check_exact=False,atol=1e-12,rtol=0)
        actualbias=C.load_numeric(OUTPUT/"anchor_bottom_bias.csv")
        pd.testing.assert_frame_equal(pd.DataFrame(biases),actualbias,check_exact=False,atol=1e-12,rtol=0)
        self.assertEqual(len(waves),131*14*101)
        self.assertEqual(len(biases),131*14)

    def test_phase_participant_quantiles(self):
        """Repetition averaging precedes participant quartiles with no frame pooling."""
        actual=C.phase_summary(C.load_numeric(OUTPUT/"phase_repetition_errors.csv"))
        self.assertEqual(actual,self.phases)

    def test_figure_plotted_data_and_text_geometry(self):
        """Re-render actual numerical series and verify every plotted x/y value."""
        from matplotlib import pyplot as plt
        fig,geometry,plotted=C.publication_figure(OUTPUT,self.views,self.phases,save=False)
        try:
            self.assertEqual(plotted,C.read_json(OUTPUT/"figure_data.json"))
            self.assertTrue(geometry["zero_clipping"]);self.assertTrue(geometry["zero_text_overlap"])
            self.assertEqual(geometry["minimum_font_points"],9)
            self.assertEqual(geometry["pixels"],[1833,2280])
        finally:plt.close(fig)

    def test_png_metadata_and_exact_canvas(self):
        """The saved artwork retains exact 6.11 by 7.60 inch 300-DPI canvas."""
        from PIL import Image
        with Image.open(OUTPUT/"lab_coordinate_comparison_publication.png") as image:
            self.assertEqual(image.size,(1833,2280))
            self.assertTrue(all(abs(v-300)<.01 for v in image.info["dpi"]))
        geometry=C.read_json(OUTPUT/"figure_verification.json")
        self.assertTrue(geometry["zero_clipping"])
        self.assertTrue(geometry["zero_text_overlap"])
        self.assertIsNone(geometry["bbox_inches"])

    def test_withheld_world_trunk_and_no_corrected_cohort(self):
        """No unsupported 3D trunk or unauthorized 45-pair agreement is emitted."""
        self.assertEqual(self.report["world_trunk_agreement"]["status"],"withheld")
        self.assertIsNone(self.report["corrected_45_manifest"])
        self.assertFalse(self.report["corrected_45_eligible"])
        self.assertEqual(self.report["frozen_pairs"],42)
        self.assertFalse(any(r["method"]=="world_3d_metric" and r["measurement"]=="trunk_inclination" for r in self.trials))

    def test_finalized_output_refuses_overwrite(self):
        """A completed finalization refuses before changing any numerical file."""
        before=C.digest(OUTPUT/"coordinate_handoff.json")
        with self.assertRaises(FileExistsError):C.finalize(OUTPUT)
        self.assertEqual(C.digest(OUTPUT/"coordinate_handoff.json"),before)


LOCAL_VIDEO=ROOT/"LabValidation_withVideos/subject2/VideoData/Session0/Cam2/squats1/squats1_syncdWithMocap.avi"


@unittest.skipUnless(LOCAL_VIDEO.is_file() and os.environ.get("COORDINATE_DISABLE_VIDEO_TESTS")!="1",
                     "Optional local AVI integration: videos absent or explicitly disabled")
class OptionalVideoTests(unittest.TestCase):
    """Keep acquisition-dependent decoding separate from numerical verification."""

    def test_local_video_dimensions_and_first_frame(self):
        """An available AVI decodes in the documented portrait orientation."""
        import cv2
        cap=cv2.VideoCapture(str(LOCAL_VIDEO))
        try:
            ok,frame=cap.read()
            self.assertTrue(ok);self.assertEqual(frame.shape[:2],(1280,720))
            self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT),480)
        finally:cap.release()


def run_suite(phase, public_numerical=False):
    """Run the applicable unittest classes and save exclusive local test evidence.

    Args:
        phase (str): component, unit, preflight or pilot; later phases require artifacts.
        public_numerical (bool): Hide historical diagnostics and forbid raw reads.

    Returns:
        dict: Actual unittest counts and success status.
    """
    owner=runtime_owner();classes=[NumericalUnitTests,RotationAndCoordinateTests]
    if phase in {"preflight","pilot","final"}:classes.extend([PreparedNumericalTests,PreparedRotationTests])
    if phase in {"pilot","final"}:classes.extend([PilotNumericalTests,OptionalVideoTests])
    if phase=="final":classes.append(FinalNumericalTests)
    stream=io.StringIO();started=time.perf_counter()
    real_exists,real_is_file=Path.exists,Path.is_file
    def unavailable(path):
        """Model every historical diagnostic path as absent."""
        p=Path(path).resolve()
        return p.is_relative_to(ROOT/"diagnostics") and not p.is_relative_to(owner/"runtime")
    def public_exists(path):
        """Hide historical diagnostics without altering filesystem bytes."""
        return False if unavailable(path) else real_exists(path)
    def public_is_file(path):
        """Model raw acquisition video as absent for optional tests."""
        return False if unavailable(path) or path.suffix.lower()==".avi" else real_is_file(path)
    def guard(event,args):
        """Fail attempted diagnostic/raw reads while allowing public PNG artifacts."""
        if event=="open" and isinstance(args[0],(str,bytes,os.PathLike)):
            mode,flags=args[1],args[2]
            if ((mode and any(c in mode for c in "wax+")) or
                    (flags and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))):
                return
            path=Path(os.fsdecode(args[0])).resolve()
            if unavailable(path) or path.suffix.lower() in {".avi",".trc",".mot",".pickle",".pkl"}:
                raise RuntimeError("Public numerical test attempted raw/local input: "+str(path))
    with contextlib.ExitStack() as stack:
        stack.enter_context(contextlib.redirect_stdout(stream))
        stack.enter_context(contextlib.redirect_stderr(stream))
        if public_numerical:
            OptionalVideoTests.__unittest_skip__=True
            OptionalVideoTests.__unittest_skip_why__="Optional AVI integration skipped in public numerical mode"
            stack.enter_context(mock.patch.object(Path,"exists",public_exists))
            stack.enter_context(mock.patch.object(Path,"is_file",public_is_file))
            # Add hooks only in the short-lived CLI process, never a shared host.
            sys.addaudithook(guard)
        if phase=="component":
            suite=unittest.defaultTestLoader.discover(str(ROOT/"tests"),pattern="test*.py",top_level_dir=str(ROOT/"tests"))
        else:
            suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(c) for c in classes)
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    record=dict(phase=phase,public_numerical=public_numerical,tests_run=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),
        passed=result.wasSuccessful(),seconds=time.perf_counter()-started,
        diagnostics_and_raw_access_blocked=public_numerical)
    name=phase+("_public" if public_numerical else "")+"_coordinate_tests_"+str(time.time_ns())
    C.write_new(owner/(name+".log"),stream.getvalue().encode())
    C.write_json(owner/(name+".json"),record)
    if phase=="component" and record["passed"]:
        C.write_json(OUTPUT/"component_test_receipt.json",dict(record,
            implementation_sha256=C.implementation_hashes(),prepare_receipt_sha256=C.digest(OUTPUT/"prepare_receipt.json")))
    if phase=="preflight" and record["passed"]:
        component=C.read_json(OUTPUT/"component_test_receipt.json")
        C.write_json(OUTPUT/"preflight_test_receipt.json",dict(
            passed=record["passed"] and component["passed"] and component["tests_run"]==62,
            component_tests=component,coordinate_preflight_tests=record,
            implementation_sha256=C.implementation_hashes(),prepare_receipt_sha256=C.digest(OUTPUT/"prepare_receipt.json")))
    return record


def main(argv=None):
    """Run stage-specific unittests with numerical-only public-clone support.

    Args:
        argv (list[str] or None): CLI arguments.

    Returns:
        int: Zero only when every selected mandatory test passes.
    """
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=("component","unit","preflight","pilot","final"),default="final")
    parser.add_argument("--public-numerical",action="store_true")
    parser.add_argument("--output-dir",default=str(OUTPUT))
    args=parser.parse_args(argv)
    global_output=C.resolve_output_dir(args.output_dir)
    globals()["OUTPUT"]=global_output
    owner=runtime_owner()
    C.install_write_guard(OUTPUT,owner)
    result=run_suite(args.phase,args.public_numerical)
    print(json.dumps(result))
    return 0 if result["passed"] else 1




def setUpModule():
    """Initialize owned verification scratch without changing sealed artifacts."""
    from tools.secondary_analysis.assemble_publication_figures import initialize_public_tests
    initialize_public_tests(sys.modules[__name__])

if __name__=="__main__":
    raise SystemExit(main())
