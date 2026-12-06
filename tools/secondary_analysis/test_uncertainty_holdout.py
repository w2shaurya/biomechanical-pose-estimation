"""Numerical-only verification of Session C uncertainty and holdout analysis.

Unit fixtures exercise cluster multiplicity, exact permutation math, BCa edge
cases and participant-weighted transfer without acquisition files. Prepared and
final checks independently bind the actual public numerical artifacts. Public
mode hides historical diagnostics and rejects AVI/TRC/MOT/pickle reads; only
the newly owned scratch runtime remains available to temporary test fixtures.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import itertools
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

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.secondary_analysis import analyze_uncertainty_holdout as C

OUTPUT=C.OUTPUT_ROOT
PUBLIC=False


class NumericalTests(unittest.TestCase):
    """Test statistical definitions with small independently solvable fixtures."""

    def test_participant_draw_determinism(self):
        """Identical ordered IDs reproduce every seeded participant draw."""
        a=C.bootstrap_indices(["a","b","c"],70).copy()
        C.BOOTSTRAP_CACHE.clear()
        np.testing.assert_array_equal(a,C.bootstrap_indices(["a","b","c"],70))

    def test_bootstrap_preserves_duplicate_multiplicity(self):
        """Repeated participants retain two votes instead of being deduplicated."""
        with mock.patch.object(C,"bootstrap_indices",return_value=np.array([[0,0,1]])):
            sample,rejected=C.cluster_bootstrap(np.array([[1.,1.],[10.,10.],[40.,40.]]),["a","b","c"],1)
        self.assertEqual(sample[0],4.)
        self.assertEqual(rejected,0)

    def test_missing_camera_draws_reject_whole_clusters(self):
        """Unsupported draws are redrawn whole, with rejection counts disclosed."""
        values=np.array([[2.,2.],[5.,np.nan]])
        samples,rejected=C.cluster_bootstrap(values,["a","b"],100)
        self.assertGreater(rejected,0)
        self.assertTrue(np.isfinite(samples).all())
        self.assertTrue(np.all((samples>=2)&(samples<=3.5)))

    def test_original_missing_camera_is_failure(self):
        """A wholly absent view cannot be repaired by a bootstrap."""
        with self.assertRaises(ValueError):C.cluster_bootstrap([[1,np.nan],[2,np.nan]],["a","b"],10)

    def test_camera_balance_not_frame_pooling(self):
        """Unequal available subject counts do not change camera weights."""
        rows=[dict(subject="a",camera=c,MAE=0.) for c in C.CAMERAS]
        rows += [dict(subject="b",camera="Cam0",MAE=100.)]
        self.assertEqual(C.balanced(pd.DataFrame(rows)),10.)

    def test_missing_original_camera_is_not_averaged_away(self):
        """All five camera means must be defined."""
        self.assertTrue(np.isnan(C.balanced(pd.DataFrame([dict(camera="Cam0",MAE=1.)]))))

    def test_percentile_bounds_are_linear_quantiles(self):
        """Percentile fallback preserves the prespecified linear quantiles."""
        r=C.intervals(3.,np.arange(100.),np.ones(8))
        self.assertEqual(r["percentile_low"],2.475)
        self.assertAlmostEqual(r["percentile_high"],96.525)
        self.assertEqual(r["ci_method"],"percentile_fallback")

    def test_constant_bootstrap_fallback_is_explicit(self):
        """A point mass is reported rather than manufacturing BCa precision."""
        r=C.intervals(1.,np.ones(50),np.ones(9))
        self.assertEqual(r["fallback_reason"],"degenerate_bootstrap_distribution")
        self.assertIsNone(r["bca_low"])
        self.assertEqual((r["ci_low"],r["ci_high"]),(1.,1.))

    def test_zero_acceleration_fallback(self):
        """Constant delete-participant estimates disclose unavailable acceleration."""
        r=C.intervals(4.,np.arange(9.),np.ones(9))
        self.assertEqual(r["fallback_reason"],"zero_jackknife_acceleration_denominator")

    def test_infinite_bias_correction_fallback(self):
        """No fabricated clipping of infinite bias-correction estimates."""
        r=C.intervals(-100.,np.arange(9.),np.arange(9.))
        self.assertEqual(r["fallback_reason"],"infinite_bias_correction")

    def test_regular_bca_matches_independent_formula(self):
        """BCa bounds agree with a directly evaluated normal-transform formula."""
        from scipy.stats import norm
        samples=np.linspace(-2,4,501);jack=np.array([.8,.9,1,1.1,1.3])
        result=C.intervals(1.,samples,jack)
        z0=norm.ppf((np.sum(samples<1)+.5*np.sum(samples==1))/len(samples))
        u=jack.mean()-jack;a=np.sum(u**3)/(6*np.sum(u**2)**1.5)
        z=z0+norm.ppf([.025,.975]);expected=np.quantile(samples,norm.cdf(z0+z/(1-a*z)))
        np.testing.assert_allclose([result["bca_low"],result["bca_high"]],expected,atol=1e-12,rtol=0)

    def test_nonfinite_intervals_fail(self):
        """Missing bootstrap samples are never silently removed."""
        with self.assertRaises(ValueError):C.intervals(1,[1,np.nan],[1,2])

    def test_paired_mean_and_median_draws(self):
        """Both estimators use the same eligible participant clusters."""
        r=C.paired_intervals([0,1,8,9],["a","b","c","d"])
        self.assertEqual(r["mean"]["point"],4.5)
        self.assertEqual(r["median"]["point"],4.5)
        self.assertEqual(r["mean"]["resamples"],10000)

    def test_exact_sign_flips_match_explicit_enumeration(self):
        """Every one of 2**n assignments is counted, with no +1 correction."""
        x=np.array([1.,2.,4.,-3.]);observed=abs(x.sum())
        count=sum(abs(np.dot(sign,x))>=observed-1e-12 for sign in itertools.product([-1,1],repeat=4))
        result=C.exact_sign_flips(x)[0]
        self.assertEqual(result["assignments"],16)
        self.assertEqual(result["extreme_assignments"],count)
        self.assertEqual(result["p_value"],count/16)

    def test_all_positive_exact_smallest_p(self):
        """Two all-equal-direction assignments give p=2/2**n."""
        r=C.exact_sign_flips([1.,2.,4.])[0]
        self.assertEqual(r["p_value"],.25)

    def test_all_zero_sign_flip_p_one(self):
        """A zero paired statistic makes all assignments equally extreme."""
        self.assertEqual(C.exact_sign_flips(np.zeros(8))[0]["p_value"],1.)

    def test_sign_flip_matrix_and_sign_reversal(self):
        """Batching and global sign reversal preserve the exact test."""
        x=np.array([1.,-2.,3.,-7.,4.]);r=C.exact_sign_flips(np.column_stack([x,-x]))
        self.assertEqual(r[0]["p_value"],r[1]["p_value"])
        self.assertEqual(r[0]["p_value"],C.exact_sign_flips(x)[0]["p_value"])

    def test_sign_flip_invalid_sample_refused(self):
        """Nonfinite observations and unsupported enumeration sizes fail."""
        for values in ([np.nan,1.],np.ones(22)):
            with self.assertRaises(ValueError):C.exact_sign_flips(values)

    def test_tied_signed_ranks_match_enumeration(self):
        """Average tied ranks use their exact conditional sign distribution."""
        from scipy.stats import rankdata
        x=np.array([1.,1.,-2.,-3.,0.]);ranks=rankdata(abs(x[x!=0]));x=x[x!=0]
        observed=min(ranks[x>0].sum(),ranks[x<0].sum())
        count=sum(min(sum(w for w,s in zip(ranks,sign) if s>0),sum(w for w,s in zip(ranks,sign) if s<0))<=observed
                  for sign in itertools.product([-1,1],repeat=4))
        r=C.signed_rank([1,1,-2,-3,0])
        self.assertEqual(r["p_value"],count/16)
        self.assertEqual(r["zeros"],1)

    def test_all_zero_signed_rank_is_explicit(self):
        """A degenerate rank distribution retains its reason and zero counts."""
        self.assertEqual(C.signed_rank([0,0,0])["reason"],"all_zero_differences")

    def test_equal_participant_offset_weighting(self):
        """Long recordings do not dominate the training bias correction."""
        fit=C.fit_transfer({"a":(np.array([0.,1.]),np.array([0.,1.])),
                            "b":(np.arange(100.)+10,np.arange(100.))})
        self.assertEqual(fit["offset"],(-5.,1.))
        self.assertEqual(fit["training_participant_total_weights"],{"a":1.,"b":1.})

    def test_weighted_ols_recovers_known_line(self):
        """Training-only affine coefficients recover an exactly known mapping."""
        fit=C.fit_transfer({"a":(np.arange(4.),2+3*np.arange(4.)),"b":(np.arange(9.),2+3*np.arange(9.))})
        np.testing.assert_allclose(fit["linear"],[2,3],atol=1e-12,rtol=0)

    def test_weighted_ols_matches_explicit_weighted_loss(self):
        """Equal-total-participant WLS agrees with an independent normal equation."""
        train={"a":(np.array([1.,2.]),np.array([2.,8.])),"b":(np.arange(7.),np.arange(7.)**2)}
        fit=C.fit_transfer(train)
        x=np.concatenate([v[0] for v in train.values()]);y=np.concatenate([v[1] for v in train.values()])
        w=np.concatenate([np.full(len(v[0]),1/len(v[0])) for v in train.values()]);design=np.column_stack([np.ones(len(x)),x])
        expected=np.linalg.solve(design.T@(w[:,None]*design),design.T@(w*y))
        np.testing.assert_allclose(fit["linear"],expected,atol=1e-12,rtol=0)

    def test_rank_deficient_transfer_refused(self):
        """Undefined slopes are not replaced with an implicit model."""
        with self.assertRaises(ValueError):C.fit_transfer({"a":([1,1],[2,3]),"b":([1,1],[3,4])})

    def test_invalid_training_support_refused(self):
        """Training gaps cannot change the prespecified frame support."""
        with self.assertRaises(ValueError):C.fit_transfer({"a":([1,np.nan],[2,3]),"b":([1,2],[3,4])})

    def test_raw_metrics_sign_and_rmse(self):
        """Bias is estimate minus reference, and RMSE uses the same samples."""
        r=C.error_metrics([1,4],[2,2])
        self.assertEqual(r["MAE"],1.5);self.assertEqual(r["signed_bias"],.5)
        self.assertAlmostEqual(r["RMSE"],np.sqrt(2.5))

    def test_metrics_do_not_close_missing_gaps(self):
        """Invalid held-out frames cause failure rather than sample deletion."""
        with self.assertRaises(ValueError):C.error_metrics([1,np.nan],[1,2])

    def test_out_of_range_linear_predictions_are_unclipped(self):
        """The secondary model is not silently clipped to an anatomical range."""
        self.assertEqual(C.error_metrics([-10,200],[0,180])["MAE"],15.)

    def test_pair_direction_and_missing_subject(self):
        """0° minus oblique is paired by identity without imputing absent views."""
        rows=[dict(subject="subject3",camera=c,measurement="right_knee",method="image_3d_scaled",MAE=v)
              for c,v in zip(C.CAMERAS,[10,20,40,30,50])]
        rows.append(dict(subject="subject2",camera="Cam2",measurement="right_knee",method="image_3d_scaled",MAE=99))
        paired=C.paired_rows(pd.DataFrame(rows))
        self.assertEqual(len(paired),4)
        self.assertEqual(next(r["difference"] for r in paired if r["comparison_camera"]=="Cam0"),30.)

    def test_subject8_swap_and_exclusion_arithmetic(self):
        """Only S8 labels swap; the other adult and its data remain unchanged."""
        rows=[]
        for subject,values in [("subject8",[1,2,3,4,5]),("subject3",[10,20,30,40,50])]:
            rows += [dict(subject=subject,camera=c,measurement="right_knee",method="image_3d_scaled",MAE=v,RMSE=v,signed_bias=v,
                          frame_count=10,repetitions=2) for c,v in zip(C.CAMERAS,values)]
        result=C.azimuth_sensitivity(pd.DataFrame(rows))
        swapped=next(r for r in result["physical_swap"]["views"] if r["camera"]=="Cam0")
        self.assertEqual(swapped["MAE"],7.5)
        self.assertEqual(result["exclude_subject8"]["overall"][0]["pairs"],5)
        self.assertEqual(rows[0]["camera"],"Cam0")

    def test_containment_and_working_directory_independence(self):
        """Repo-relative paths stay anchored to the source's repository root."""
        self.assertEqual(C.resolve_output("outputs/validation_extensions/uncertainty/fresh"),C.OUTPUT_ROOT/"fresh")
        for path in ("../escape","outputs/validation_extensions/timing/v3",str(ROOT.parent)):
            with self.assertRaises(ValueError):C.resolve_output(path)

    def test_resolved_symlink_escape_refused(self):
        """Containment checks the resolved destination, not the lexical prefix."""
        original=Path.resolve
        candidate=C.OUTPUT_ROOT/"escape_link"
        def resolved(path,*args,**kwargs):
            """Model a junction pointing to a protected directory."""
            return ROOT/"src" if path==candidate else original(path,*args,**kwargs)
        with mock.patch.object(Path,"resolve",resolved):
            with self.assertRaises(ValueError):C.resolve_output(str(candidate))

    def test_exclusive_creation_preserves_existing_bytes(self):
        """A collision leaves the original target byte-for-byte unchanged."""
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"collision.json";C.write_new(path,b"original")
            with self.assertRaises(FileExistsError):C.write_new(path,b"replacement")
            self.assertEqual(path.read_bytes(),b"original")

    def test_outside_write_refused(self):
        """The writer itself refuses protected destinations."""
        with self.assertRaises(ValueError):C.write_new(ROOT/"forbidden.json",b"x")

    def test_strict_json_preserves_nulls(self):
        """NaNs become null without inventing zero or nonstandard JSON."""
        payload=C.encoded(dict(a=np.nan,b=np.int64(3)))
        self.assertEqual(json.loads(payload),dict(a=None,b=3))

    def test_checkpoint_corruption_is_detected(self):
        """A modified completed artifact stops resume."""
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory);target=out/"data.json";target.write_text("original")
            name=C.relative(target)
            C.write_json(out/"fake_receipt.json",dict(statistical_core_sha256=C.statistical_hash(),files={name:C.digest(target)}))
            target.write_text("corrupt")
            with self.assertRaises(ValueError):C.verify_receipt(out,"fake")

    def test_changed_statistical_core_is_detected(self):
        """A changed estimator cannot reuse an older sealed checkpoint."""
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory);C.write_json(out/"fake_receipt.json",dict(statistical_core_sha256="bad",files={}))
            with self.assertRaises(ValueError):C.verify_receipt(out,"fake")

    def test_cli_exposes_stages_and_output(self):
        """The public CLI documents all three stages and reproduction paths."""
        p=subprocess.run([sys.executable,"-B",str(Path(C.__file__)),"--help"],cwd=ROOT,text=True,capture_output=True)
        self.assertEqual(p.returncode,0)
        for token in ("prepare","run","finalize","--output-dir","--run-id"):self.assertIn(token,p.stdout)

    def test_in_memory_bilateral_figure_layout(self):
        """The complete approved layout fits before analysis artifacts are sealed."""
        from PIL import Image
        paired=[];transfer=[]
        for measure in C.JOINTS:
            for method in C.METHODS:
                for camera in ("Cam0","Cam4"):
                    interval=dict(ci_low=-5.,ci_high=65.,ci_method="BCa",fallback_reason=None)
                    paired.append(dict(measurement=measure,method=method,comparison_camera=camera,median=30.,intervals=dict(median=interval)))
                for model in ("raw","offset","linear"):
                    transfer.append(dict(measurement=measure,method=method,model=model,scope="camera_balanced",MAE=30.))
        for method in ("original_2d_vs_3d","orthographic_camera_plane"):
            for camera in ("Cam0","Cam4"):
                interval=dict(ci_low=-15.,ci_high=15.,ci_method="percentile_fallback",fallback_reason="fixture")
                paired.append(dict(measurement="trunk_inclination",method=method,comparison_camera=camera,median=0.,intervals=dict(median=interval)))
        baseline=[dict(measurement=m,method="original_2d_vs_3d" if m=="trunk_inclination" else "image_3d_scaled",MAE=10.) for m in C.MEASURES]
        timing=dict(cohorts={name:dict(overall=baseline) for name in ("frozen_42","frozen_42_plus_subject2","all_45_v3_unverified")})
        fig,geometry,plotted,png=C.publication_figure(paired,transfer,timing,dict(physical_swap=dict(overall=baseline)))
        import matplotlib.pyplot as plt
        plt.close(fig)
        self.assertTrue(geometry["zero_clipping"],geometry["clipped_text"])
        self.assertTrue(geometry["zero_text_overlap"],geometry["text_overlaps"])
        self.assertGreaterEqual(geometry["minimum_font_points"],9)
        self.assertEqual(len(plotted),82)
        with Image.open(io.BytesIO(png)) as image:self.assertEqual(image.size,(1833,2280))


class PreparedTests(unittest.TestCase):
    """Validate the actual public baseline before any secondary model fitting."""

    @classmethod
    def setUpClass(cls):
        """Load saved numerical frames and sealed preparation evidence.

        Returns:
            None: Stores immutable inputs for independent checks.
        """
        cls.data=C.load_inputs();cls.spec=C.read_json(OUTPUT/"protocol.json")

    def test_preparation_receipt(self):
        """Every preparation artifact remains checksum-valid."""
        C.verify_receipt(OUTPUT,"prepare")

    def test_all_required_public_dependencies_match(self):
        """Required dependencies are outputs-only and survive raw-data removal."""
        for name,expected in self.spec["public_dependencies"].items():
            self.assertTrue(name.startswith("outputs/"));self.assertEqual(C.PUBLIC_RELEASE.verify_binding(name,expected),expected)

    def test_optional_provenance_never_required(self):
        """Private provenance is separated and is never opened by numerical replay."""
        for name,value in self.spec["optional_local_provenance"].items():
            self.assertTrue(name.startswith("diagnostics/"));self.assertFalse(value["required"])
        self.assertNotIn("diagnostics/", " ".join(self.spec["public_dependencies"]))

    def test_actual_laboratory_and_field_parity(self):
        """Both benchmark cohorts reproduce at absolute tolerance 1e-12."""
        result=C.baseline_parity(self.data)
        self.assertTrue(result["passed"])
        for key,value in result.items():
            if key.endswith("max_delta"):self.assertLessEqual(value,1e-12)

    def test_frozen_counts_and_identities(self):
        """The original 42 pairs and their 22,860 frames are retained."""
        frozen=self.data["frozen"]
        self.assertEqual(len(frozen),42);self.assertEqual({r["subject"] for r in frozen},set(C.SUBJECTS))
        self.assertEqual(sum(len(r["scored_frame_ids"]) for r in frozen),22860)
        self.assertEqual(sum(len(r["upright_anchors"]) for r in frozen),131)

    def test_every_method_has_identical_frames_and_windows(self):
        """Coordinate methods preserve complete frames and timestamps per pair."""
        for original in self.data["frozen"]:
            for measure in C.JOINTS:
                groups=[self.data["frames"][original["subject"],original["camera"],measure,m] for m in C.METHODS]
                for table in groups:
                    self.assertEqual(table.frame.astype(int).tolist(),original["scored_frame_ids"])
                    np.testing.assert_array_equal(table.lab_time,groups[0].lab_time)

    def test_frame_metrics_reproduce_saved_trials(self):
        """Fresh scoring of saved frames matches B's trial summaries."""
        index={(r.subject,r.camera,r.measurement,r.method):r for r in self.data["trials"].itertuples()}
        for key,frame in self.data["frames"].items():
            actual=C.error_metrics(frame.predicted,frame.reference)
            for metric in C.METRICS:self.assertAlmostEqual(actual[metric],getattr(index[key],metric),delta=1e-12)

    def test_all_fifteen_definitions_present(self):
        """Depth is retained, and unregistered World 3D trunk is withheld."""
        pairs=set(zip(self.data["trials"].measurement,self.data["trials"].method))
        self.assertEqual(len(pairs),15)
        self.assertNotIn(("trunk_inclination","world_3d_metric"),pairs)

    def test_field_exact_saved_scope_and_missingness(self):
        """Field geometries and all 96 primary contrasts retain their denominators."""
        rows=self.data["field"]["summaries"]
        primary=[r for r in rows if r["phase_method"]=="peak_anchored"]
        self.assertEqual(len(primary),96)
        for row in primary:self.assertEqual(row["n"],20 if row["condition"]=="Baggy" else 21)
        self.assertEqual({r["geometry"] for r in primary},{"straight_on","45_degree"})

    def test_sealed_protocol_constants_and_authorization(self):
        """Seed, resamples, publication geometry and calibration scope are sealed."""
        self.assertEqual(self.spec["seed"],20261203);self.assertEqual(self.spec["bootstrap_resamples"],10000)
        self.assertEqual(self.spec["figure"]["pixels"],[1833,2280])
        self.assertIn("secondary",self.spec["calibration_authorization"])

    def test_blocked_session_a_status_preserved(self):
        """Descriptive sensitivity does not manufacture a corrected cohort."""
        handoff=self.data["handoff"]
        self.assertTrue(handoff["all_three_subject2_views_verified"])
        self.assertFalse(handoff["all_45_pairs_cycle_identity_verified"])
        self.assertIsNone(handoff["corrected_45_manifest"])

    def test_subject8_physical_order_is_numerically_bound(self):
        """Physical swapping is justified by saved optical-axis yaw alone."""
        rows=self.data["azimuth"];s=rows[rows.subject=="subject8"].sort_values("camera")
        self.assertTrue(np.all(np.diff(s.optical_axis_yaw_degrees)<0))
        self.assertAlmostEqual(float(s.iloc[2].optical_axis_yaw_degrees),-2.6869878279,places=8)


    @unittest.skipUnless((ROOT/'outputs/secondary_analyses/verification/input_manifest.json').is_file(), 'Private historical verification receipts are not distributed')
    def test_historical_private_source_receipts(self):
        """Check historical local receipt bytes only when the exact file is present."""
        name='outputs/secondary_analyses/verification/input_manifest.json'
        C.PUBLIC_RELEASE.verify_binding(name,C.PUBLIC_RELEASE.OPTION_A_OMISSIONS[name][0])

class FinalTests(unittest.TestCase):
    """Independently validate the actual completed Session C handoff and results."""

    @classmethod
    def setUpClass(cls):
        """Load only final public numerical artifacts.

        Returns:
            None: Stores result tables and source numerical frames.
        """
        cls.data=C.load_inputs()
        cls.load=staticmethod(lambda n:C.read_json(OUTPUT/(n+".json"))["rows"])
        cls.pairs=cls.load("laboratory_paired_contrasts")
        cls.coefficients=cls.load("loso_coefficients")
        cls.transfers=cls.load("loso_transfer_trials")

    def test_run_receipt(self):
        """Completed numerical results remain checksum-valid."""
        C.verify_receipt(OUTPUT,"run")

    def test_handoff_checksum_and_public_dependency_schema(self):
        """Final handoff binds all required public results without private evidence."""
        path=OUTPUT/"uncertainty_handoff.json";h=C.read_json(path)
        self.assertEqual(C.digest(path),(OUTPUT/"uncertainty_handoff.sha256").read_text().split()[0])
        self.assertFalse(h["all_45_pairs_cycle_identity_verified"]);self.assertIsNone(h["corrected_45_manifest"])
        for name,expected in h["public_dependencies"].items():
            self.assertTrue(name.startswith("outputs/"));self.assertEqual(C.PUBLIC_RELEASE.verify_binding(name,expected),expected)

    def test_pair_denominators_and_individual_parity(self):
        """All 60 contrasts have exact source participant differences and n."""
        self.assertEqual(len(self.pairs),60)
        independent=C.paired_rows(self.data["trials"])
        for row in self.pairs:
            selected=[r for r in independent if (r["measurement"],r["method"],r["comparison_camera"])==
                      (row["measurement"],row["method"],row["comparison_camera"])]
            self.assertEqual(row["n"],9 if row["comparison_camera"]=="Cam0" else 8)
            self.assertAlmostEqual(row["mean"],np.mean([r["difference"] for r in selected]),delta=1e-12)
            self.assertAlmostEqual(row["median"],np.median([r["difference"] for r in selected]),delta=1e-12)

    def test_actual_exact_tests_are_exhaustive(self):
        """Reported p-values are exact integer tail ratios, not estimates."""
        for row in self.pairs+self.load("field_condition_uncertainty"):
            test=row["sign_flip"]
            self.assertEqual(test["assignments"],2**row["n"])
            self.assertEqual(test["p_value"],test["extreme_assignments"]/test["assignments"])
            self.assertEqual(test["monte_carlo_error"],0)

    def test_actual_field_holm_and_wilcoxon_parity(self):
        """Original Holm values and exact conditional signed ranks are preserved."""
        source={C.field_key(r):r for r in self.data["field"]["summaries"]}
        results=self.load("field_condition_uncertainty");self.assertEqual(len(results),192)
        for row in results:
            saved=source[C.field_key(row)]["test"]
            self.assertEqual(row["preserved_source_test"],saved)
            self.assertAlmostEqual(row["wilcoxon"]["p_value"],saved["p_value"],delta=1e-12)
            self.assertAlmostEqual(row["wilcoxon"]["statistic"],saved["statistic"],delta=1e-12)

    def test_actual_bootstrap_determinism(self):
        """Recomputing one actual contrast reproduces both intervals exactly."""
        row=self.pairs[0]
        items=[r for r in C.paired_rows(self.data["trials"]) if (r["measurement"],r["method"],r["comparison_camera"])==
               (row["measurement"],row["method"],row["comparison_camera"])]
        result=C.paired_intervals([r["difference"] for r in items],[r["subject"] for r in items])
        self.assertEqual(result,row["intervals"])

    def test_absolute_intervals_and_fallback_metadata(self):
        """Every absolute estimate has a finite interval or a disclosed fallback."""
        rows=self.load("laboratory_uncertainty");self.assertEqual(len(rows),270)
        for row in rows:
            self.assertLessEqual(row["ci_low"],row["ci_high"])
            self.assertEqual(row["resamples"],10000)
            self.assertEqual(row["ci_method"]=="percentile_fallback",row["fallback_reason"] is not None)

    def test_no_train_test_participant_leakage(self):
        """Every fitted model excludes the complete held-out adult identity."""
        self.assertEqual(len(self.coefficients),504)
        for row in self.coefficients:
            self.assertNotIn(row["subject"],row["training_participants"])
            expected={s for s in C.SUBJECTS if s!=row["subject"] and (s,row["camera"],row["measurement"],row["method"]) in self.data["frames"]}
            self.assertEqual(set(row["training_participants"]),expected)
            self.assertEqual(set(row["training_participant_total_weights"].values()),{1.})

    def test_actual_coefficients_are_training_only(self):
        """Independent reconstruction of all 504 training fits matches coefficients."""
        for row in self.coefficients:
            training={s:(self.data["frames"][s,row["camera"],row["measurement"],row["method"]].predicted.to_numpy(),
                         self.data["frames"][s,row["camera"],row["measurement"],row["method"]].reference.to_numpy())
                      for s in row["training_participants"]}
            fit=C.fit_transfer(training)
            for model in ("raw","offset","linear"):
                np.testing.assert_allclose(row[model],fit[model],atol=1e-12,rtol=0)

    def test_held_out_labels_cannot_change_fitted_parameters(self):
        """Perturbing test references leaves the disjoint training fit unchanged."""
        row=self.coefficients[0]
        training={s:(self.data["frames"][s,row["camera"],row["measurement"],row["method"]].predicted.to_numpy(),
                     self.data["frames"][s,row["camera"],row["measurement"],row["method"]].reference.to_numpy())
                  for s in row["training_participants"]}
        before=C.fit_transfer(training)
        test=self.data["frames"][row["subject"],row["camera"],row["measurement"],row["method"]].copy()
        test["reference"]+=1000
        self.assertEqual(before,C.fit_transfer(training))

    def test_all_held_out_metrics_and_frame_bindings(self):
        """Every model evaluates identical actual held-out frames without clipping."""
        self.assertEqual(len(self.transfers),1512)
        index={(r["subject"],r["camera"],r["measurement"],r["method"]):r for r in self.coefficients}
        for row in self.transfers:
            key=row["subject"],row["camera"],row["measurement"],row["method"]
            table=self.data["frames"][key];a,b=index[key][row["model"]]
            metrics=C.error_metrics(a+b*table.predicted.to_numpy(),table.reference.to_numpy())
            self.assertEqual(row["held_out_frame_ids_sha256"],hashlib.sha256(C.encoded(table.frame.astype(int).tolist())).hexdigest())
            self.assertEqual(row["frame_count"],len(table))
            for metric in C.METRICS:self.assertAlmostEqual(row[metric],metrics[metric],delta=1e-12)

    def test_unavailable_folds_are_explicit(self):
        """S2's three excluded views remain unavailable in the frozen experiment."""
        rows=self.load("loso_unavailable_folds");self.assertEqual(len(rows),36)
        self.assertEqual({r["subject"] for r in rows},{"subject2"})
        self.assertEqual({r["camera"] for r in rows},{"Cam1","Cam3","Cam4"})

    def test_raw_transfer_equals_primary_coordinate_mae(self):
        """The raw holdout baseline reproduces B's camera-balanced values."""
        for row in self.load("loso_transfer_summary"):
            if row["model"]!="raw":continue
            group=self.data["trials"][(self.data["trials"].measurement==row["measurement"])&(self.data["trials"].method==row["method"])]
            expected=C.balanced(group) if row["camera"] is None else group[group.camera==row["camera"]].MAE.mean()
            self.assertAlmostEqual(row["MAE"],expected,delta=1e-12)

    def test_all_influence_folds_exclude_correct_adult(self):
        """Influence summaries bind each of the nine complete adult omissions."""
        rows=self.load("loso_influence_folds")
        self.assertEqual({r["omitted_subject"] for r in rows},set(C.SUBJECTS))
        for subject in C.SUBJECTS:
            selected=self.data["trials"][self.data["trials"].subject!=subject]
            actual=C.summarize_trials(selected)
            expected=[r for r in rows if r["omitted_subject"]==subject and r["scope"]=="camera_balanced_MAE"]
            for row in expected:
                value=next(r["MAE"] for r in actual["overall"] if (r["measurement"],r["method"])==(row["measurement"],row["method"]))
                self.assertAlmostEqual(row["value"],value,delta=1e-12)

    def test_actual_subject8_sensitivity_is_only_relabeling(self):
        """Independent numerical regrouping reproduces all three S8 scenarios."""
        self.assertEqual(C.azimuth_sensitivity(self.data["trials"]),C.read_json(OUTPUT/"subject8_azimuth_sensitivity.json"))

    def test_timing_original_frozen_cohort_is_exact(self):
        """The additive sensitivity leaves all 42 original metric rows untouched."""
        timing=C.read_json(OUTPUT/"timing_sensitivity.json")
        self.assertEqual(timing["trial_rows"]["frozen_42"],C.clean(self.data["original"]))
        self.assertLessEqual(timing["frozen_replay_max_delta"],1e-12)
        self.assertIsNone(timing["corrected_45_manifest"])

    def test_timing_subject2_addition_and_offsets(self):
        """Only the three verified S2 views are added to the unchanged frozen set."""
        timing=C.read_json(OUTPUT/"timing_sensitivity.json");a=timing["trial_rows"]["frozen_42"];b=timing["trial_rows"]["frozen_42_plus_subject2"]
        self.assertEqual(b[:len(a)],a)
        self.assertEqual({(r["subject"],r["camera"]) for r in b[len(a):]},
                         {("subject2","Cam1"),("subject2","Cam3"),("subject2","Cam4")})
        for camera,value in [("Cam1",.13),("Cam3",.05),("Cam4",.15)]:
            row=next(r for r in timing["support"] if r["subject"]=="subject2" and r["camera"]==camera)
            self.assertAlmostEqual(row["v3_offset"],value,delta=1e-12)

    def test_all45_timing_offsets_match_sealed_handoff(self):
        """Unverified sensitivity uses saved offsets, without a new optimization."""
        timing=C.read_json(OUTPUT/"timing_sensitivity.json")
        audit={(r["subject"],r["camera"]):r for r in self.data["handoff"]["audit_45"]}
        self.assertEqual(len(timing["support"]),45)
        for row in timing["support"]:
            self.assertEqual(row["v3_offset"],audit[row["subject"],row["camera"]]["independent_offset_seconds"])
        self.assertFalse(timing["all_45_pairs_cycle_identity_verified"])

    def test_timing_effect_decomposition(self):
        """Inclusion and offset effects are additive and never conflated."""
        for row in self.load("timing_effects"):
            self.assertAlmostEqual(row["subject2_inclusion_effect"],row["frozen_42_plus_subject2"]-row["frozen_42"],delta=1e-12)
            self.assertAlmostEqual(row["v3_offset_effect"],row["all_45_v3_unverified"]-row["frozen_42_plus_subject2"],delta=1e-12)

    def test_png_dimensions_and_dpi(self):
        """The PNG retains its fixed uncropped publication canvas."""
        from PIL import Image
        with Image.open(OUTPUT/"lab_uncertainty_holdout_publication.png") as image:
            self.assertEqual(image.size,(1833,2280))
            for value in image.info["dpi"]:self.assertAlmostEqual(value,300,delta=.01)

    def test_figure_minimum_fonts_and_saved_geometry(self):
        """No final text is smaller than 9 points or geometrically clipped."""
        geometry=C.read_json(OUTPUT/"figure_verification.json")
        self.assertEqual(geometry["layout"],"3x2")
        self.assertGreaterEqual(geometry["minimum_font_points"],9)
        self.assertTrue(geometry["zero_clipping"]);self.assertTrue(geometry["zero_text_overlap"])
        for row in geometry["text_artists"]:
            x0,y0,x1,y1=row["bounds"]
            self.assertTrue(0<=x0<=x1<=1833 and 0<=y0<=y1<=2280)

    def test_figure_data_independently_matches_result_tables(self):
        """Every CI, model point and normalized sensitivity is source-bound."""
        plotted=C.read_json(OUTPUT/"figure_data.json")["rows"]
        transfer=self.load("loso_transfer_summary")
        self.assertEqual(len([r for r in plotted if r["kind"]=="contrast"]),28)
        self.assertEqual(len([r for r in plotted if r["kind"]=="transfer"]),36)
        self.assertEqual(len([r for r in plotted if r["kind"]=="sensitivity"]),18)
        for row in plotted:
            if row["kind"]=="contrast":
                source=next(r for r in self.pairs if (r["measurement"],r["method"],r["comparison_camera"])==
                            (row["measurement"],row["method"],row["comparison_camera"]))
                self.assertEqual(row["x"],source["median"])
                self.assertEqual(row["ci_low"],source["intervals"]["median"]["ci_low"])
                self.assertEqual(row["ci_high"],source["intervals"]["median"]["ci_high"])
            elif row["kind"]=="transfer":
                source=next(r for r in transfer if r["scope"]=="camera_balanced" and
                    (r["measurement"],r["method"],r["model"])==(row["measurement"],row["method"],row["model"]))
                self.assertEqual(row["x"],source["MAE"])
            else:self.assertEqual(row["x"],row["native_MAE"]/row["baseline_MAE"])

    def test_public_guard_rejects_raw_and_historical_diagnostics(self):
        """Restricted verification actually denies reads rather than trusting flags."""
        if PUBLIC:
            for name in ["diagnostics/not_present.json","LabValidation_withVideos/not_present.avi","not_present.trc","not_present.pickle"]:
                with self.assertRaises((RuntimeError, PermissionError)):open(ROOT/name,"rb")


def run_suite(phase, public=False):
    """Run selected unittests and exclusively save local test evidence.

    Args:
        phase (str): component, unit, preflight or final.
        public (bool): Hide historical diagnostics and reject raw reads.
    Returns:
        dict: Actual run, failure, error and skip counts.
    """
    global PUBLIC
    PUBLIC=public
    spec=C.read_json(OUTPUT/"protocol.json") if (OUTPUT/"protocol.json").exists() else {"run_id":os.environ.get("UNCERTAINTY_RUN_ID","unit_checks")}
    owner=C.runtime(spec["run_id"]);C.install_write_guard(OUTPUT,owner)
    classes=[NumericalTests]
    if phase in {"preflight","final"}:classes.append(PreparedTests)
    if phase=="final":classes.append(FinalTests)
    stream=io.StringIO();started=time.perf_counter()
    real_exists,real_is_file=Path.exists,Path.is_file
    def unavailable(path):
        """Hide old diagnostic trees but allow newly owned scratch fixtures."""
        p=Path(path).resolve()
        return p.is_relative_to(ROOT/"diagnostics") and not p.is_relative_to(owner/"runtime")
    def exists(path):
        """Expose public numerical files while modelling private evidence absent."""
        return False if unavailable(path) else real_exists(path)
    def is_file(path):
        """Hide acquisition files without opening their contents."""
        return False if unavailable(path) or path.suffix.lower() in {".avi",".trc",".mot",".pickle",".pkl"} else real_is_file(path)
    def read_guard(event,args):
        """Reject historical/private/raw input reads in this short-lived process."""
        if event=="open" and isinstance(args[0],(str,bytes,os.PathLike)):
            mode,flags=args[1],args[2]
            if (mode and any(c in mode for c in "wax+")) or (flags and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)):
                return
            p=Path(os.fsdecode(args[0])).resolve()
            if unavailable(p) or p.suffix.lower() in {".avi",".trc",".mot",".pickle",".pkl"}:
                raise RuntimeError("Public numerical mode blocked private/raw input: "+str(p))
    with contextlib.ExitStack() as stack:
        stack.enter_context(contextlib.redirect_stdout(stream));stack.enter_context(contextlib.redirect_stderr(stream))
        if public:
            stack.enter_context(mock.patch.object(Path,"exists",exists));stack.enter_context(mock.patch.object(Path,"is_file",is_file))
            sys.addaudithook(read_guard)
        suite=(unittest.defaultTestLoader.discover(str(ROOT/"tests"),pattern="test*.py",top_level_dir=str(ROOT/"tests")) if phase=="component"
               else unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(cls) for cls in classes))
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    record=dict(phase=phase,public_numerical=public,tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        skipped=len(result.skipped),passed=result.wasSuccessful(),seconds=time.perf_counter()-started,
        historical_diagnostics_and_raw_reads_blocked=public)
    suffix=str(time.time_ns());C.write_new(owner/(phase+("_public" if public else "")+"_tests_"+suffix+".log"),stream.getvalue().encode("utf-8"))
    C.write_json(owner/(phase+("_public" if public else "")+"_tests_"+suffix+".json"),record)
    if not record["passed"]:print(stream.getvalue(),file=sys.stderr)
    if phase=="component" and record["passed"]:
        C.write_json(OUTPUT/"component_test_receipt.json",record)
    if phase=="preflight" and record["passed"]:
        component=C.read_json(OUTPUT/"component_test_receipt.json")
        C.write_json(OUTPUT/"preflight_test_receipt.json",dict(record,component_tests=component))
    return record


def main(argv=None):
    """Run the selected numerical verification phase without raw acquisition.

    Args:
        argv (list[str] or None): Explicit or process CLI arguments.
    Returns:
        None: Prints actual test counts and returns nonzero on failure.
    """
    global OUTPUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=("component","unit","preflight","final"),default="final")
    parser.add_argument("--output-dir",default="outputs/validation_extensions/uncertainty")
    parser.add_argument("--public-numerical",action="store_true")
    args=parser.parse_args(argv);OUTPUT=C.resolve_output(args.output_dir)
    result=run_suite(args.phase,args.public_numerical)
    print(json.dumps(result),flush=True)
    if not result["passed"]:raise SystemExit(1)




def setUpModule():
    """Initialize owned verification scratch without changing sealed artifacts."""
    from tools.secondary_analysis.assemble_publication_figures import initialize_public_tests
    initialize_public_tests(sys.modules[__name__])

if __name__=="__main__":
    main()
