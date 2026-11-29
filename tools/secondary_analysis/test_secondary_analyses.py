"""Independent synthetic checks for secondary estimands and isolation safeguards."""
import itertools
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np
import pandas as pd
import pytest
from tools.secondary_analysis import _common as C
from tools.secondary_analysis.analyze_student_extensions import whole_clip_fold
from tools.secondary_analysis.analyze_lab_extensions import contained_events
from tools.secondary_analysis.analyze_smoothing_sensitivity import filter_landmarks,fixed_student_repetitions,roundtrip


def test_exact_signed_rank_matches_small_exhaustive_tied_reference():
    from scipy.stats import rankdata
    x=np.array([1.,-2.,2.,4.,-5.,0.]);nonzero=x[x!=0];ranks=rankdata(abs(nonzero))
    observed=min(ranks[nonzero>0].sum(),ranks[nonzero<0].sum())
    statistics=[min(ranks[np.asarray(signs)>0].sum(),ranks[np.asarray(signs)<0].sum()) for signs in itertools.product((-1,1),repeat=len(nonzero))]
    expected=sum(v<=observed for v in statistics)/len(statistics)
    result=C.signed_rank(x)
    assert result["p_value"]==pytest.approx(expected)
    assert result["zeros"]==1 and result["tied_absolute_ranks"]


def test_exact_signed_rank_21_has_known_extreme_probability():
    assert C.signed_rank(np.arange(1.,22.))["p_value"]==2/(2**21)


def test_signed_rank_small_n_and_all_zero():
    assert C.signed_rank([1,2,3,4])["p_value"] is None
    assert C.signed_rank([0]*5)["p_value"]==1
    assert C.paired([1,-1,0,None])["n_tied"]==1


def test_holm_monotone_and_family_separation():
    rows=[dict(family="a",test=dict(p_value=p)) for p in (.01,.04,.03)]+[dict(family="b",test=dict(p_value=.02))]
    C.holm(rows,["family"])
    assert [r["test"]["p_holm"] for r in rows]==pytest.approx([.03,.06,.06,.02])


def test_whole_clip_holdout_excludes_both_sibling_repetitions():
    wave=lambda value:np.full(101,value,dtype=float)
    result=whole_clip_fold({"A":[wave(0),wave(0)],"B":[wave(10),wave(10)],"C":[wave(20),wave(20)]},"A",[wave(30)])
    assert result["reference_clips"]==["B","C"]
    assert result["MAE"]==dict(baseline=15.,perturbation=15.,delta=0.)
    assert result["reference_repetition_count"]==4


def test_holdout_one_reference_clip_has_no_sd_band():
    w=np.zeros(101)
    result=whole_clip_fold({"A":[w,w],"B":[w+2,w+2]},"A",[w+4])
    assert result["MAE"]["delta"]==0
    assert result["outside_baseline_sd_fraction"]["delta"] is None


def test_pooled_within_subject_sd_uses_within_degrees_of_freedom():
    assert C.pooled_sw([[0,2],[10,12]])==pytest.approx(np.sqrt(2))
    assert C.pooled_sw([[1,2,3],[101,102,103]])==pytest.approx(1)
    assert C.pooled_sw([[0,2],[10,12,14]])==pytest.approx(np.sqrt(10/3))
    assert C.pooled_sw([[1],[None]]) is None


def test_absolute_spread_uses_sample_sd_and_native_mean_deviation():
    values=np.array([1.,2.,3.]);d=C.describe(values)
    assert d["sd"]==1 and d["max"]-d["min"]==2
    assert np.mean(abs(values-values.mean()))==pytest.approx(2/3)
    assert 2.77*C.pooled_sw([values])==pytest.approx(2.77)


def test_loo_omits_all_views_of_participant_together():
    data={"p1":[0,0],"p2":[10,10],"p3":[20,20]}
    def estimate(omitted):return C.mean([v for p,values in data.items() if p not in omitted for v in values])
    result=C.loo(list(data),estimate)
    assert result["estimate"]==10
    assert [r["estimate"] for r in result["loo"]]==[15,10,5]
    assert result["most_influential_participants"]==["p1","p3"]


def test_icc_identity_and_insufficient_targets():
    values=np.tile(np.arange(3.)[:,None],(1,3))
    assert C.icc_a1(values)==pytest.approx(1)
    assert C.icc_a1(values[:2]) is None


def test_common_interval_exact_bounds_and_empty_cases():
    frames=lambda values:pd.DataFrame(dict(lab_time=values))
    assert C.common_interval([frames([0,1,2]),frames([1,2,3])])==(1.,2.)
    assert C.common_interval([frames([0,1]),frames([2,3])]) is None
    assert C.common_interval([frames([])]) is None
    assert C.common_interval([frames([0,1]),frames([1,2])])==(1.,1.)


def test_overlap_keeps_only_complete_original_events():
    trial=dict(table=pd.DataFrame(dict(lab_time=np.arange(10.))),events=[dict(baseline_index=1,end_index=4),dict(baseline_index=4,end_index=8)])
    assert contained_events(trial,(2,9))==[trial['events'][1]]
    assert contained_events(trial,(1,8))==trial['events']
    assert contained_events(trial,(2,7))==[]


def test_linear_interpolation_never_extrapolates_or_bridges_nan():
    values=C.linear_runs([0,1,2,3,4],[0,1,np.nan,3,4],[-1,.5,1.5,2,2.5,3.5,5])
    assert values[1]==.5 and values[5]==3.5
    assert np.isnan(values[[0,2,3,4,6]]).all()


def test_linear_interpolation_breaks_missing_frame_ids_and_false_pose():
    assert np.isnan(C.linear_runs([0,1,2],[0,1,2],[1.5],frames=[0,1,3]))[0]
    assert np.isnan(C.linear_runs([0,1,2],[0,1,2],[1],detected=[True,False,True]))[0]


def test_singleton_interpolation_only_supports_exact_location():
    values=C.linear_runs([1],[4],[.9,1,1.1])
    assert values[1]==4 and np.isnan(values[[0,2]]).all()


def landmarks(count=20):
    df=pd.DataFrame(dict(frame=np.arange(count),time=np.arange(count)/30,pose_detected=True,image_width=100,image_height=200))
    from src.shared.smooth_landmarks import KINEMATIC_LANDMARKS,COORDINATES
    for name,axis in itertools.product(KINEMATIC_LANDMARKS,COORDINATES):df[f"{name}_{axis}"]=np.arange(count,dtype=float)**3
    return df


def test_smoothing_preserves_gaps_and_leaves_short_run_unchanged():
    raw=landmarks(20);raw.loc[12,"pose_detected"]=False
    filtered=filter_landmarks(raw,11)
    assert np.isnan(filtered.loc[12,"LEFT_HIP_x"])
    assert np.array_equal(filtered.loc[13:,"LEFT_HIP_x"],raw.loc[13:,"LEFT_HIP_x"])
    assert not np.array_equal(filtered.loc[:11,"LEFT_HIP_x"],raw.loc[:11,"LEFT_HIP_x"])
    assert np.array_equal(filtered.frame,raw.frame)


def test_missing_required_coordinate_breaks_smoothing_for_all_landmarks():
    raw=landmarks(17);raw.loc[8,"LEFT_HIP_x"]=np.nan
    filtered=filter_landmarks(raw,11)
    assert np.array_equal(filtered.RIGHT_KNEE_x,raw.RIGHT_KNEE_x)
    assert np.isnan(filtered.loc[8,"LEFT_HIP_x"])


def test_unsmoothed_keeps_measured_coordinates():
    raw=landmarks();filtered=filter_landmarks(raw,None)
    pd.testing.assert_frame_equal(raw,filtered)


def test_fixed_anchor_recomputes_values_at_locked_frames_only():
    trajectory=pd.DataFrame(dict(frame=range(6),time=np.arange(6)/30,pose_detected=True,
                                 midpoint_hip_y_px=[10,10,12,20,15,100],midpoint_ankle_y_px=[20]*6,
                                 right_knee_angle=[170,170,150,90,150,170]))
    candidate=dict(baseline_start_frame=0,baseline_end_frame=1,start_frame=1,end_frame=4,peak_frame=3,
                   baseline_hip_y_px=99,baseline_vertical_separation_px=999)
    reps=fixed_student_repetitions(trajectory,dict(repetitions=[dict(id=1,candidate=candidate)]))
    assert C.peak_value(reps[0],"squat_depth")==pytest.approx(1)
    assert reps[0]["table"].frame.tolist()==[1,2,3,4]


def test_roundtrip_is_memory_only_and_preserves_timeline():
    original=pd.DataFrame(dict(frame=[0,1],value=[.12345678901234567,np.nan]))
    replay=roundtrip(original)
    assert replay.frame.tolist()==[0,1] and np.isnan(replay.value.iloc[1])


def test_strict_json_sanitizes_nested_numpy_nonfinite():
    value=C.safe(dict(values=np.array([np.nan,np.inf,-np.inf,1.]),scalar=np.int64(2),flag=np.bool_(True)))
    assert json.loads(json.dumps(value,allow_nan=False))==dict(values=[None,None,None,1.],scalar=2,flag=True)
    with pytest.raises(ValueError):json.dumps(dict(value=float("nan")),allow_nan=False)


def test_strict_reader_rejects_nonstandard_json():
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/"bad.json";path.write_text('{"x": NaN}')
        with pytest.raises(ValueError):C.read_json(path)


def test_paths_are_relative_in_exports_and_locked_writes_rejected():
    with pytest.raises(ValueError):C.safe(Path(".").resolve())
    with pytest.raises(PermissionError):C.permitted(Path("src/secondary_should_never_exist.py"))


def test_existing_output_is_not_replaced_by_default():
    with tempfile.TemporaryDirectory() as directory,patch.dict(os.environ,{"SECONDARY_RESUME":"0"}):
        path=Path(directory)/"result.json";C.write_json(path,dict(value=1));before=path.read_bytes()
        with pytest.raises(FileExistsError):C.write_json(path,dict(value=2))
        assert path.read_bytes()==before
