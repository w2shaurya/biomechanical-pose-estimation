"""In-memory landmark-filter replay; no extraction or primary output writes."""
from __future__ import annotations
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,".")
import io
import itertools
import numpy as np
import pandas as pd
from tools.secondary_analysis import _common as C
from src.shared.smooth_landmarks import KINEMATIC_LANDMARKS,COORDINATES,smooth_valid_segments
from src.shared.calculate_knee_angle import calculate_angle,_point
from src.shared.calculate_biomechanical_angles import scaled_point,flexion_from_included_angle,trunk_inclination_from_points
from src.smartphone_experiments.run_smartphone_extraction import segment_repetitions,SEGMENTATION
from tools.secondary_analysis.analyze_lab_extensions import scalar_values

_raw_cache={}


def roundtrip(table):
    """Emulate locked CSV rounding boundaries without writing any file."""
    return pd.read_csv(io.StringIO(table.to_csv(index=False)))


def filter_landmarks(raw,window):
    columns=[f"{landmark}_{axis}" for landmark in KINEMATIC_LANDMARKS for axis in COORDINATES]
    detected=raw.pose_detected.fillna(False).to_numpy(bool)
    valid=np.isfinite(raw[columns].to_numpy(float)).all(axis=1)&detected
    output=raw.copy()
    if window is not None:
        for column in columns:output[column]=smooth_valid_segments(raw[column],valid,window=window,polyorder=2)
    # Failed poses cannot become measurements even if a malformed source retained coordinates.
    output.loc[~detected,columns]=np.nan
    return output


def geometry(folder,window,student=False):
    key=folder.as_posix()
    if key not in _raw_cache:_raw_cache[key]=pd.read_csv(folder/"mediapipe_landmarks.csv")
    smoothed=roundtrip(filter_landmarks(_raw_cache[key],window))
    knees=[];biomechanics=[]
    for _,row in smoothed.iterrows():
        common=dict(frame=row["frame"],time=row["time"],pose_detected=bool(row["pose_detected"]))
        knee={**common};bio={**common}
        points={name:scaled_point(row,name) for name in KINEMATIC_LANDMARKS}
        for side in ("RIGHT","LEFT"):
            knee[f"{side.lower()}_knee_angle"]=calculate_angle(_point(row,side+"_HIP"),_point(row,side+"_KNEE"),_point(row,side+"_ANKLE"))
            bio[f"{side.lower()}_hip_angle"]=flexion_from_included_angle(calculate_angle(points[side+"_SHOULDER"],points[side+"_HIP"],points[side+"_KNEE"]))
        shoulder=(points["LEFT_SHOULDER"]+points["RIGHT_SHOULDER"])/2.
        hip=(points["LEFT_HIP"]+points["RIGHT_HIP"])/2.;ankle=(points["LEFT_ANKLE"]+points["RIGHT_ANKLE"])/2.
        bio.update(trunk_inclination=trunk_inclination_from_points(shoulder,hip),midpoint_hip_y_px=float(hip[1]),midpoint_ankle_y_px=float(ankle[1]))
        knees.append(knee);biomechanics.append(bio)
    knees=roundtrip(pd.DataFrame(knees));bio=roundtrip(pd.DataFrame(biomechanics))
    trajectory=knees.copy()
    for column in ("right_hip_angle","left_hip_angle","trunk_inclination","midpoint_hip_y_px","midpoint_ankle_y_px"):
        trajectory[column]=bio[column].to_numpy()
    trajectory["midpoint_ankle_x_px"]=(smoothed.LEFT_ANKLE_x+smoothed.RIGHT_ANKLE_x)*smoothed.image_width/2.
    return roundtrip(trajectory) if student else trajectory


def fixed_student_repetitions(trajectory,locked):
    output=[]
    for rep in locked["repetitions"]:
        candidate=rep["candidate"]
        baseline=trajectory.loc[trajectory.frame.between(candidate["baseline_start_frame"],candidate["baseline_end_frame"])]
        hip=float(np.median(baseline.midpoint_hip_y_px));ankle=float(np.median(baseline.midpoint_ankle_y_px));scale=ankle-hip
        rows=trajectory.loc[trajectory.frame.between(candidate["start_frame"],candidate["end_frame"])].copy()
        rows["squat_depth"]=(rows.midpoint_hip_y_px-hip)/scale if np.isfinite(scale) and scale>0 else np.nan
        rows["rep_id"]=rep["id"];rows["in_repetition"]=True
        output.append(dict(id=rep["id"],candidate=candidate,table=roundtrip(rows)))
    return output


def lab_replay(trial,trajectory):
    table=trial["table"].copy();aligned=trajectory.set_index("frame").reindex(table.frame)
    for measurement,(pred,_,_) in C.TIME_SERIES_MEASUREMENTS.items():
        source=C.MEASUREMENTS[measurement][0];table[pred]=aligned[source].to_numpy()
    for source in ("midpoint_hip_y_px","midpoint_ankle_y_px"):table[source]=aligned[source].to_numpy()
    return C.trial_metrics(table,trial["events"],trial["rejected"])


def verify_locked():
    lab=C.lab_inputs();reports,trials=C.student_inputs();cache={};checks=[]
    # Required subject2 backtest views precede the remaining laboratory trials.
    ordered=sorted(lab,key=lambda t:(0 if t["subject"]=="subject2" and t["camera"] in ("Cam2","Cam3","Cam4") else 1,int(t["subject"][7:]),t["camera"]))
    for i,trial in enumerate(ordered,1):
        trajectory=geometry(trial["folder"],11);cache[(trial["subject"],trial["camera"])]=trajectory
        replayed=lab_replay(trial,trajectory)
        deltas=C.numeric_compare(trial["saved"]["primary_raw_mediapipe_vs_lab"],replayed)
        maximum,path=max(deltas,default=(0.,""))
        checks.append(dict(cohort="laboratory",subject=trial["subject"],camera=trial["camera"],max_absolute_delta=maximum,worst_field=path))
        if maximum>1e-10:
            C.write_json(C.OUT/"verification/replay_fidelity_failure.json",dict(checks=checks,tolerance=1e-10,severe_mismatch=maximum>1e-9))
            raise AssertionError(f"Window-11 laboratory replay failed: {trial['subject']}/{trial['camera']}: {maximum}")
        if i%10==0 or i<=3:print(f"Locked lab replay {i}/45; max delta {maximum:.3g}",flush=True)
    count=0;accepted=0
    for p,condition in itertools.product(C.PARTICIPANTS,C.ALL_TRIALS):
        locked=trials[p][condition]
        if locked["status"]=="missing":continue
        folder=C.RAW/p/condition;trajectory=geometry(folder,11,student=True);cache[(p,condition)]=trajectory
        fixed=fixed_student_repetitions(trajectory,locked);deltas=[]
        for old,new in zip(locked["repetitions"],fixed):
            for measurement in C.MEASUREMENTS:
                a=C.peak_value(old,measurement);b=C.peak_value(new,measurement)
                if (a is None)!=(b is None):raise AssertionError("Fixed-window peak null mismatch")
                if a is not None:deltas.append((abs(a-b),f"rep{old['id']}.{measurement}"))
        _,decisions=segment_repetitions(trajectory)
        saved=C.read_json(C.STUDENT/p/condition/"repetitions.json")
        if saved["segmentation_settings"]!=SEGMENTATION:raise AssertionError("Saved segmentation settings differ from locked source")
        decision_deltas=C.numeric_compare(saved,decisions,"segmentation")
        maximum,path=max(deltas,default=(0.,""));decision_max=max((d for d,_ in decision_deltas),default=0.)
        checks.append(dict(cohort="student",participant=p,condition=condition,max_absolute_delta=maximum,worst_field=path,
                           segmentation_max_absolute_delta=decision_max,accepted_repetitions=decisions["accepted_repetitions"]))
        if maximum>1e-10 or decision_max>1e-10:
            C.write_json(C.OUT/"verification/replay_fidelity_failure.json",dict(checks=checks,tolerance=1e-10,severe_mismatch=max(maximum,decision_max)>1e-9))
            raise AssertionError(f"Window-11 student replay failed: {p}/{condition}: {max(maximum,decision_max)}")
        accepted+=decisions["accepted_repetitions"];count+=1
        if count%20==0:print(f"Locked student replay {count}/269",flush=True)
    if count!=269 or accepted!=530:raise AssertionError("Locked student recording/repetition totals differ")
    report=dict(status="passed",absolute_tolerance=1e-10,lab_trial_count=45,student_recording_count=count,accepted_repetitions=accepted,
                lab_max_absolute_delta=max(r["max_absolute_delta"] for r in checks if r["cohort"]=="laboratory"),
                student_peak_max_absolute_delta=max(r["max_absolute_delta"] for r in checks if r["cohort"]=="student"),
                student_segmentation_max_absolute_delta=max(r["segmentation_max_absolute_delta"] for r in checks if r["cohort"]=="student"),
                checks=checks,rounding="Historical CSV boundaries replayed through in-memory StringIO; no primary artifacts written.")
    C.write_json(C.OUT/"verification/replay_fidelity.json",report)
    print("All locked replay fidelity checks passed",flush=True)
    return dict(lab=lab,reports=reports,trials=trials,cache=cache,fidelity=report)


def plot_smoothing_summary(lab_summary,iccs,totals,*,overwrite_figures=False):
    """Render exported summaries; keep all legends clear of measured curves."""
    fig=C.plt.figure(figsize=(15,10.5),layout="constrained")
    grid=fig.add_gridspec(4,3,height_ratios=(.13,1,.19,1))
    axes=np.asarray([[fig.add_subplot(grid[row,column]) for column in range(3)] for row in (1,3)])
    for ax,measurement in zip(axes[0],("right_knee","right_hip","squat_depth")):
        metric="MAE" if measurement=="squat_depth" else "MAE_degrees"
        for camera in C.CAMERAS:
            y=[next(r["mean"] for r in lab_summary if (r["camera"],r["filter"],r["measurement"],r["metric"])==(camera,name,measurement,metric)) for name in C.FILTERS]
            ax.plot(range(4),y,marker="o",label=C.camera_view_label(C.CAMERAS[camera]))
        ax.set(title=f"Lab {measurement.replace('_',' ')} (n=9)",ylabel="Peak-depth MAE (ratio)" if measurement=="squat_depth" else "Subject-balanced MAE (degrees)")
    for ax,group in zip(axes[1,:2],C.BASELINE_GROUPS):
        for measurement in C.MEASUREMENTS:
            y=[next(r["ICC_A1"] for r in iccs if (r["filter"],r["geometry"],r["measurement"])==(name,group,measurement)) for name in C.FILTERS]
            ax.plot(range(4),y,marker="o",label=measurement.replace("_"," ").capitalize())
        count=next(r['n'] for r in iccs if r['geometry']==group)
        ax.set(title=f"Student {group.replace('_',' ')} (n={count})",ylabel="Fixed-window peak ICC(A,1)")
    axes[1,2].bar(range(4),list(totals.values()),color=["#999999","#4D9FAD","#176B87","#C58E46"])
    for i,value in enumerate(totals.values()):axes[1,2].text(i,value+8,str(value),ha="center",va="bottom",fontsize=10)
    axes[1,2].set(title="Student segmentation replay",ylabel="Accepted repetitions",ylim=(0,590))
    for ax in axes.flat:ax.set_xticks(range(4),["Raw","w7","w11 locked","w15"]);ax.set_xlabel("Landmark filter");ax.grid(axis="y",alpha=.15)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.add_subfigure(grid[0,:]).legend(handles,labels,fontsize=10,ncol=5,loc="center")
    handles,labels=axes[1,0].get_legend_handles_labels()
    fig.add_subfigure(grid[2,:2]).legend(handles,labels,fontsize=10,ncol=3,loc="center")
    C.save_figure(fig,"smoothing_sensitivity_comparison.png",overwrite=overwrite_figures)


def refresh_smoothing_figure(*,overwrite_figures=False):
    lab=C.read_json(C.OUT/"smoothing_sensitivity/lab_smoothing_sensitivity.json")
    student=C.read_json(C.OUT/"smoothing_sensitivity/student_smoothing_sensitivity.json")
    plot_smoothing_summary(lab['camera_summaries'],student['fixed_window_cohort_icc'],student['accepted_totals'],overwrite_figures=overwrite_figures)


def run(verified=None):
    verified=verified or verify_locked();lab=verified["lab"];trials=verified["trials"];reports=verified["reports"];cache=verified["cache"]
    lab_rows=[];lab_details=[]
    for i,trial in enumerate(lab,1):
        for name,window in C.FILTERS.items():
            trajectory=cache[(trial["subject"],trial["camera"])] if window==11 else geometry(trial["folder"],window)
            primary=lab_replay(trial,trajectory);original={(r["measurement"],r["metric"]):r["value"] for r in scalar_values(trial["saved"]["primary_raw_mediapipe_vs_lab"])}
            lab_details.append(dict(subject=trial["subject"],camera=trial["camera"],filter=name,primary_raw_mediapipe_vs_lab=primary))
            for r in scalar_values(primary):
                old=original[(r["measurement"],r["metric"])];new=r["value"]
                lab_rows.append(dict(subject=trial["subject"],camera=trial["camera"],filter=name,**r,locked_value=old,delta_from_locked=new-old if new is not None and old is not None else None))
        if i%10==0:print(f"Smoothing lab grid {i}/45",flush=True)
    lab_summary=[]
    for camera,name,measurement,metric in sorted({(r["camera"],r["filter"],r["measurement"],r["metric"]) for r in lab_rows}):
        selected=[r for r in lab_rows if (r["camera"],r["filter"],r["measurement"],r["metric"])==(camera,name,measurement,metric)]
        lab_summary.append(dict(camera=camera,filter=name,measurement=measurement,metric=metric,unit=selected[0]["unit"],**C.describe([r["value"] for r in selected]),
                                delta_from_locked=C.describe([r["delta_from_locked"] for r in selected])))
    overall=[]
    for name,measurement,metric in sorted({(r["filter"],r["measurement"],r["metric"]) for r in lab_rows}):
        per_subject=[]
        for subject in sorted({t["subject"] for t in lab}):
            values=[r["value"] for r in lab_rows if (r["filter"],r["measurement"],r["metric"],r["subject"])==(name,measurement,metric,subject)]
            per_subject.append(dict(subject=subject,view_mean=C.mean(values)))
        overall.append(dict(filter=name,measurement=measurement,metric=metric,subject_view_means=per_subject,**C.describe([r["view_mean"] for r in per_subject])))
    C.export("smoothing_sensitivity","lab_smoothing_sensitivity",dict(filters=C.FILTERS,trials=lab_details,trial_scalars=lab_rows,camera_summaries=lab_summary,
             all_view_subject_balanced=overall,fidelity=verified["fidelity"],locked_elements=["synchronization offsets","scored frame IDs","laboratory trajectories","laboratory events and baseline indices"]),
             [dict(record_type="trial",**r) for r in lab_rows]+[dict(record_type="camera_summary",**r) for r in lab_summary])

    peak_rows=[];segmentation=[];trial_peak_means={};count=0
    for p,condition in itertools.product(C.PARTICIPANTS,C.ALL_TRIALS):
        locked=trials[p][condition]
        if locked["status"]=="missing":
            for name in C.FILTERS:segmentation.append(dict(participant=p,condition=condition,filter=name,status="missing",accepted_repetitions=None,review_required=True,review_reasons=["recording missing"],candidates=[]))
            continue
        for name,window in C.FILTERS.items():
            trajectory=cache[(p,condition)] if window==11 else geometry(C.RAW/p/condition,window,student=True)
            reps=fixed_student_repetitions(trajectory,locked)
            for measurement in C.MEASUREMENTS:
                peaks=[]
                for old,new in zip(locked["repetitions"],reps):
                    value=C.peak_value(new,measurement);old_value=C.peak_value(old,measurement);peaks.append(value)
                    peak_rows.append(dict(participant=p,condition=condition,filter=name,layer="A_fixed_windows",measurement=measurement,unit=C.MEASUREMENTS[measurement][1],
                                          rep_id=old["id"],peak=value,locked_peak=old_value,delta_from_locked=value-old_value if value is not None and old_value is not None else None,
                                          review_flag=locked["review_flag"],review_reason=locked["review_reason"]))
                trial_peak_means[(p,condition,name,measurement)]=C.mean(peaks)
            _,decisions=segment_repetitions(trajectory)
            segmentation.append(dict(participant=p,condition=condition,filter=name,status="present",**decisions))
        count+=1
        if count%20==0:print(f"Smoothing student grid {count}/269",flush=True)
    iccs=[]
    for name,group,measurement in itertools.product(C.FILTERS,C.BASELINE_GROUPS,C.MEASUREMENTS):
        source=reports[C.PARTICIPANTS[0]]["repeatability"]["cohort_peak_icc"][group][measurement];included=source["included_participants"]
        matrix=np.asarray([[trial_peak_means.get((p,s,name,measurement)) for s in C.BASELINE_GROUPS[group]] for p in included],float)
        value=C.icc_a1(matrix);old=source["ICC_A1"]
        iccs.append(dict(filter=name,geometry=group,measurement=measurement,n=len(included),included_participants=included,
                          included_with_review=source["included_with_review"],excluded_participants=source["excluded_participants"],ICC_A1=value,locked_ICC_A1=old,
                          delta_from_locked=value-old if value is not None and old is not None else None))
        if name=="savgol_w11_p2_locked" and (value is None or abs(value-old)>1e-10):raise AssertionError("Window-11 cohort ICC mismatch")
    student_summary=[]
    for name,condition,measurement in itertools.product(C.FILTERS,C.ALL_TRIALS,C.MEASUREMENTS):
        selected=[r for r in peak_rows if (r["filter"],r["condition"],r["measurement"])==(name,condition,measurement)]
        participant_values=[C.mean([r["delta_from_locked"] for r in selected if r["participant"]==p]) for p in C.PARTICIPANTS]
        student_summary.append(dict(filter=name,condition=condition,measurement=measurement,unit=C.MEASUREMENTS[measurement][1],
                                    accepted_fixed_repetitions=len(selected),delta_from_locked=C.describe(participant_values)))
    from collections import Counter
    usability=[]
    for name,condition in itertools.product(C.FILTERS,C.ALL_TRIALS):
        selected=[r for r in segmentation if r["filter"]==name and r["condition"]==condition];present=[r for r in selected if r["status"]=="present"]
        reasons=Counter(reason for r in present for candidate in r["candidates"] for reason in candidate["reasons"])
        usability.append(dict(filter=name,condition=condition,expected_recordings=21,present_recordings=len(present),missing_participants=[r["participant"] for r in selected if r["status"]=="missing"],
                              accepted_repetitions=sum(r["accepted_repetitions"] for r in present),accepted_recording_counts=dict(Counter(r["accepted_repetitions"] for r in present)),
                              review_recordings=sum(r["review_required"] for r in present),rejection_reason_counts=dict(reasons),
                              repetition_usability_percent=100*sum(r["accepted_repetitions"] for r in present)/42))
    totals={name:sum(r["accepted_repetitions"] for r in usability if r["filter"]==name) for name in C.FILTERS}
    C.export("smoothing_sensitivity","student_smoothing_sensitivity",dict(filters=C.FILTERS,fixed_peak_records=peak_rows,fixed_peak_summaries=student_summary,
             fixed_window_cohort_icc=iccs,segmentation_trials=segmentation,segmentation_usability=usability,accepted_totals=totals,
             notes=["Layer A retains every locked repetition and upright anchor frame, recomputing upright coordinate medians per filter.",
                    "Layer A ICC inclusion sets stay fixed at n=20 straight-on and n=19 oblique; review flags retained.",
                    "Layer B calls the unchanged segmentation-v3 function with identical thresholds; source decisions remain untouched."]),
             [dict(record_type="fixed_peak",**r) for r in peak_rows]+[dict(record_type="ICC",**r) for r in iccs]+[dict(record_type="segmentation_usability",**r) for r in usability])
    plot_smoothing_summary(lab_summary,iccs,totals)
    print("Smoothing sensitivity complete",flush=True)
    return dict(lab=lab_summary,overall=overall,student_icc=iccs,student_peaks=student_summary,accepted_totals=totals,usability=usability)


if __name__=="__main__":run()
