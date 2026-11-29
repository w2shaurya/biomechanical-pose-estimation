"""Secondary laboratory diagnostics with saved offsets and scoring rows fixed."""
from __future__ import annotations
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,".")
import itertools
import numpy as np
from tools.secondary_analysis import _common as C


def scalar_values(primary):
    rows=[]
    for measurement,block in primary.items():
        unit="normalized_length_ratio" if measurement=="squat_depth" else "degrees"
        for key,value in block.items():
            if key in {"repetitions","rejected_repetitions","peak_flexion_error","frame_count","repetition_count"}:
                continue
            rows.append(dict(measurement=measurement,metric=key,value=value,unit="percent" if key=="nRMSE_percent" else
                             "dimensionless" if key in {"correlation","ICC"} else unit,
                             count=block.get("frame_count",block.get("repetition_count")),
                             count_type="repetitions" if measurement=="squat_depth" else "frames"))
        if "peak_flexion_error" in block:
            peak=block["peak_flexion_error"]
            for key in ("MAE_degrees","RMSE_degrees"):
                rows.append(dict(measurement=measurement,metric="peak_"+key,value=peak[key],unit="degrees",count=peak["repetition_count"],count_type="repetitions"))
            rows.append(dict(measurement=measurement,metric="peak_mean_signed_error_degrees",value=C.mean([r["signed_error_degrees"] for r in peak["repetitions"]]),
                             unit="degrees",count=peak["repetition_count"],count_type="repetitions"))
    return rows


def contained_events(trial,interval):
    if interval is None:return []
    table=trial["table"];lo,hi=interval
    return [e for e in trial["events"] if table.iloc[e["baseline_index"]].lab_time>=lo and table.iloc[e["end_index"]].lab_time<=hi]


def overlap_metrics(trial,interval):
    if interval is None:
        return None,[],0
    table=trial["table"];lo,hi=interval
    selected=table.loc[(table.lab_time>=lo)&(table.lab_time<=hi)]
    events=contained_events(trial,interval)
    result={}
    for name,(pred,ref,_) in C.TIME_SERIES_MEASUREMENTS.items():
        result[name]=C._metrics(selected[pred],selected[ref])
        if name in C.PEAK_FLEXION_MEASUREMENTS:
            result[name]["peak_flexion_error"]=C.calculate_peak_flexion_metrics(table,name,events)
    result["squat_depth"]=C.calculate_squat_depth_metrics(table,events,[])
    return result,events,len(selected)


def plot_paired_camera_errors(rows,subjects,*,overwrite_figures=False):
    """Render paired camera plots directly from the canonical trial rows."""
    indexed={(r["subject"],r["camera"],r["measurement"],r["metric"]):r for r in rows}
    for companion in (False,True):
        names=["right_hip","left_hip","trunk_inclination","squat_depth"] if companion else ["left_knee","right_knee"]
        fig,axes=C.plt.subplots(2 if companion else 1,2,figsize=(12,8) if companion else (12,4.8),squeeze=False)
        for ax,name in zip(axes.flat,names):
            metric="MAE" if name=="squat_depth" else "MAE_degrees"
            for i,subject in enumerate(subjects):
                ax.plot(list(C.CAMERAS.values()),[indexed[(subject,c,name,metric)]["value"] for c in C.CAMERAS],marker="o",lw=1.1,ms=3,color=C.plt.get_cmap("tab10")(i),label=subject)
            ax.set(title=name.replace("_"," ").title(),xlabel="Camera view (degrees)",ylabel="Peak-depth MAE (ratio)" if name=="squat_depth" else "Frame MAE (degrees)",xticks=list(C.CAMERAS.values()))
            if "knee" in name:ax.set_ylim(5,70)
            elif "hip" in name:ax.set_ylim(5,44)
            ax.grid(alpha=.15)
        axes.flat[-1].legend(loc="center left",bbox_to_anchor=(1.02,.5),fontsize=8,title="Subject")
        C.save_figure(fig,"lab_paired_camera_errors_companion.png" if companion else "lab_paired_camera_errors.png",overwrite=overwrite_figures)


def plot_phase_profiles(profiles,*,overwrite_figures=False):
    """Render exported subject profiles with legends outside the measured curves."""
    fig,axes=C.plt.subplots(4,2,figsize=(12,13),squeeze=False)
    for row,measurement in enumerate(("right_knee","left_knee","right_hip","left_hip")):
        for camera,color in (("Cam2","#C34A36"),("Cam0","#176B87")):
            selected=[r for r in profiles if r["camera"]==camera and r["measurement"]==measurement]
            for name,style in (("mediapipe","-"),("lab","--")):
                matrix=np.asarray([r[name] for r in selected],float)
                label="MediaPipe" if name=="mediapipe" else "Lab"
                axes[row,0].plot(C.PHASE_GRID,np.nanmedian(matrix,axis=0),color=color,ls=style,label=f"{C.camera_view_label(C.CAMERAS[camera])} {label}")
            matrix=np.asarray([r["error"] for r in selected],float);med=np.nanmedian(matrix,axis=0);lo,hi=np.nanpercentile(matrix,[25,75],axis=0)
            axes[row,1].plot(C.PHASE_GRID,med,color=color,label=f"{C.camera_view_label(C.CAMERAS[camera])} median error")
            axes[row,1].fill_between(C.PHASE_GRID,lo,hi,color=color,alpha=.15)
        axes[row,0].set(title=measurement.replace("_"," ").title(),ylabel="Included angle (degrees)" if "knee" in measurement else "Hip flexion (degrees)")
        axes[row,1].set(title="Signed error; shaded participant IQR",ylabel="MediaPipe − lab (degrees)")
        for ax in axes[row]:ax.set_xlabel("Locked repetition window (%)");ax.grid(alpha=.15)
        axes[row,1].axhline(0,color="black",lw=.6)
        axes[row,0].set_ylim((25,182) if "knee" in measurement else (15,168))
        axes[row,1].set_ylim((-82,25) if "knee" in measurement else (-22,64))
    axes[0,0].legend(fontsize=8,ncol=2,loc="lower center",bbox_to_anchor=(.5,1.12))
    axes[0,1].legend(fontsize=8)
    C.save_figure(fig,"lab_straight_on_vs_oblique_curves.png",overwrite=overwrite_figures)


def plot_depth_profiles(depths,subjects,*,overwrite_figures=False):
    fig,axes=C.plt.subplots(1,3,figsize=(15,4.8))
    for i,subject in enumerate(subjects):
        selected={r["camera"]:r for r in depths if r["subject"]==subject};color=C.plt.get_cmap("tab10")(i)
        for ax,key in zip(axes[:2],("mean_bias","laboratory_range")):
            ax.plot(list(C.CAMERAS.values()),[selected[c][key] for c in C.CAMERAS],marker="o",lw=1,ms=3,color=color,label=subject)
    for camera in C.CAMERAS:
        selected=[r for r in depths if r["camera"]==camera]
        axes[2].scatter([r["laboratory_range"] for r in selected],[r["nRMSE_percent"] for r in selected],s=25,label=C.camera_view_label(C.CAMERAS[camera]))
    axes[0].axhline(0,color="black",lw=.6)
    axes[0].set(title="Signed peak-depth bias",ylabel="MediaPipe − lab (ratio)")
    axes[1].set(title="Laboratory peak-depth range",ylabel="Reference range (ratio)")
    axes[1].legend(loc="center left",bbox_to_anchor=(1.02,.5),fontsize=8.5,title="Subject",title_fontsize=9,borderaxespad=.8)
    for ax in axes[:2]:ax.set_xlabel("Camera view (degrees)");ax.set_xticks(list(C.CAMERAS.values()))
    axes[2].set(title="Range and normalized error",xlabel="Laboratory peak-depth range (ratio)",ylabel="nRMSE (%)");axes[2].legend(fontsize=8,title="View")
    C.save_figure(fig,"lab_depth_bias_and_range.png",overwrite=overwrite_figures)


def refresh_diagnostic_figures(*,overwrite_figures=False):
    """Re-render only presentation from canonical exports, preserving all numbers."""
    plot_phase_profiles(C.read_json(C.OUT/"lab_validation/straight_on_phase_diagnostics.json")["profiles"],overwrite_figures=overwrite_figures)
    depths=C.read_json(C.OUT/"lab_validation/depth_bias_and_ranges.json")["trials"]
    plot_depth_profiles(depths,sorted({r['subject'] for r in depths},key=lambda x:int(x[7:])),overwrite_figures=overwrite_figures)


def refresh_lab_figures(*,overwrite_figures=False):
    data=C.read_json(C.OUT/"lab_validation/paired_camera_errors.json")
    plot_paired_camera_errors(data["trials"],data["subjects"],overwrite_figures=overwrite_figures)
    refresh_diagnostic_figures(overwrite_figures=overwrite_figures)


def run():
    trials=C.lab_inputs();subjects=sorted({t["subject"] for t in trials},key=lambda x:int(x[7:]));by_key={(t["subject"],t["camera"]):t for t in trials}
    rows=[]
    for trial in trials:
        rows.extend([dict(subject=trial["subject"],camera=trial["camera"],angle_degrees=C.CAMERAS[trial["camera"]],**r) for r in scalar_values(trial["saved"]["primary_raw_mediapipe_vs_lab"])])
    indexed={(r["subject"],r["camera"],r["measurement"],r["metric"]):r for r in rows}
    paired_rows=[];paired_summaries=[]
    for measurement,metric in sorted({(r["measurement"],r["metric"]) for r in rows}):
        for camera in [c for c in C.CAMERAS if c!="Cam2"]:
            values=[]
            for subject in subjects:
                a=indexed[(subject,"Cam2",measurement,metric)];b=indexed[(subject,camera,measurement,metric)]
                value=a["value"]-b["value"] if a["value"] is not None and b["value"] is not None else None;values.append(value)
                paired_rows.append(dict(record_type="paired_subject",subject=subject,reference_camera="Cam2",comparison_camera=camera,measurement=measurement,metric=metric,unit=a["unit"],
                                        reference_value=a["value"],comparison_value=b["value"],delta=value))
            paired_summaries.append(dict(record_type="paired_cohort",reference_camera="Cam2",comparison_camera=camera,measurement=measurement,metric=metric,unit=a["unit"],**C.paired(values)))
    C.export("lab_validation","paired_camera_errors",dict(subjects=subjects,camera_angles=C.CAMERAS,camera_angle_provenance="researcher-supplied mapping confirmed during planning; source/session metadata does not specify signed angles",
             trials=rows,paired_subjects=paired_rows,paired_summaries=paired_summaries,
             observation_counts="Frame agreement and matched-repetition peaks/depth are distinct estimands; all views retained."),[dict(record_type="trial",**r) for r in rows]+paired_rows+paired_summaries)
    plot_paired_camera_errors(rows,subjects)
    print("Laboratory L1 complete",flush=True)

    phase_rows=[];profiles=[]
    for trial in trials:
        if trial["camera"] not in ("Cam0","Cam2","Cam4"):continue
        table=trial["table"]
        for measurement in ("right_knee","left_knee","right_hip","left_hip"):
            pred,ref,_=C.TIME_SERIES_MEASUREMENTS[measurement]
            rep_curves=[];state_errors={s:[] for s in ("near_standing","bottom","return")};all_positions=set();rep_details=[]
            for number,event in enumerate(trial["events"],1):
                segment=table.iloc[event["baseline_index"]:event["end_index"]+1]
                start,end=float(segment.time.iloc[0]),float(segment.time.iloc[-1]);duration=end-start
                if duration<=0:continue
                peak=float(table.iloc[event["trough_index"]].time)
                x=100*(segment.time.to_numpy()-start)/duration
                a=segment[pred].to_numpy(float);b=segment[ref].to_numpy(float);error=a-b
                masks={"near_standing":x<=10,"bottom":np.abs(segment.time.to_numpy()-peak)<=.05*duration,"return":x>=90}
                states={}
                for state,mask in masks.items():
                    values=error[mask];states[state]={**C.describe(values),"window_frame_count":int(mask.sum())};state_errors[state].append(C.mean(values))
                a_phase=C.linear_runs(x,a,C.PHASE_GRID,segment.frame.to_numpy());b_phase=C.linear_runs(x,b,C.PHASE_GRID,segment.frame.to_numpy())
                error_phase=C.linear_runs(x,error,C.PHASE_GRID,segment.frame.to_numpy())
                rep_curves.append((a_phase,b_phase,error_phase));all_positions.update(segment.index)
                rep_details.append(dict(rep=number,baseline_frame=int(segment.frame.iloc[0]),end_frame=int(segment.frame.iloc[-1]),
                                        baseline_time=start,end_time=end,lab_peak_time=peak,lab_peak_phase_percent=100*(peak-start)/duration,
                                        states=states,ends_at_scoring_boundary=event["end_index"]==len(table)-1))
            union=table.loc[sorted(all_positions)];valid=np.isfinite(union[pred])&np.isfinite(union[ref]);reference=union.loc[valid,ref].to_numpy(float)
            error=(union.loc[valid,pred]-union.loc[valid,ref]).to_numpy(float)
            flexion=180-reference if "knee" in measurement else reference
            regression=None
            if len(error)>=3 and np.ptp(flexion)>0:
                slope,intercept=np.linalg.lstsq(np.column_stack([flexion,np.ones(len(flexion))]),error,rcond=None)[0]
                regression=dict(signed_error_per_degree_lab_flexion=float(slope),intercept_degrees=float(intercept),correlation=C.correlation(flexion,error),frame_count=len(error))
            states={state:C.describe(values) for state,values in state_errors.items()}
            phase_rows.append(dict(subject=trial["subject"],camera=trial["camera"],measurement=measurement,states=states,repetitions=rep_details,
                                   error_vs_lab_flexion=regression,baseline_shift_degrees=states["near_standing"]["mean"],
                                   bottom_minus_standing_error_degrees=states["bottom"]["mean"]-states["near_standing"]["mean"] if states["bottom"]["mean"] is not None and states["near_standing"]["mean"] is not None else None))
            profile=dict(subject=trial["subject"],camera=trial["camera"],measurement=measurement)
            for i,name in enumerate(("mediapipe","lab","error")):
                profile[name]=C.waveform_distribution([r[i] for r in rep_curves])["mean"]
            profiles.append(profile)
    phase_summary=[]
    for camera,measurement in itertools.product(("Cam0","Cam2","Cam4"),("right_knee","left_knee","right_hip","left_hip")):
        selected=[r for r in phase_rows if r["camera"]==camera and r["measurement"]==measurement]
        phase_summary.append(dict(camera=camera,measurement=measurement,baseline_shift=C.describe([r["baseline_shift_degrees"] for r in selected]),
                                   bottom_minus_standing=C.describe([r["bottom_minus_standing_error_degrees"] for r in selected]),
                                   error_flexion_correlation=C.describe([r["error_vs_lab_flexion"]["correlation"] if r["error_vs_lab_flexion"] else None for r in selected]),
                                   error_flexion_slope=C.describe([r["error_vs_lab_flexion"]["signed_error_per_degree_lab_flexion"] if r["error_vs_lab_flexion"] else None for r in selected])))
    C.export("lab_validation","straight_on_phase_diagnostics",dict(subjects=phase_rows,summaries=phase_summary,profiles=profiles,phase_percent=C.PHASE_GRID,
             events=[dict(subject=t["subject"],camera=t["camera"],events=t["events"],rejected=t["rejected"]) for t in trials],
             notes=["Laboratory event bounds reconstructed once with the exact locked detector and checked against saved peak/depth results.",
                    "First/final ten percent describe the locked window, which can contain standing or a truncated return; final-boundary flags are retained.",
                    "Knee signed errors retain the raw included-angle convention; diagnostic slopes use lab flexion as predictor. No corrected validity values are produced."]))
    plot_phase_profiles(profiles)
    print("Laboratory L2 complete",flush=True)

    synchronization=[];overlap_rows=[];overlap_intervals=[]
    for t in trials:
        synchronization.append(dict(subject=t["subject"],camera=t["camera"],**t["synchronization"],
                                     scored_lab_time_range=[float(t["table"].lab_time.min()),float(t["table"].lab_time.max())]))
        if t["synchronization"]["score_frame_count"]!=len(t["table"]) or t["synchronization"]["lab_extrapolation_used"]:
            raise AssertionError("Synchronization metadata/scored table conflict")
    cases={"all_five_views":list(C.CAMERAS),"zero_vs_minus70":["Cam2","Cam0"],"zero_vs_plus70":["Cam2","Cam4"]}
    for subject,(case,cameras) in itertools.product(subjects,cases.items()):
        interval=C.common_interval([by_key[(subject,c)]["table"] for c in cameras]);overlap_intervals.append(dict(subject=subject,comparison=case,cameras=cameras,lab_time_interval=interval,status="available" if interval else "no_overlap"))
        for camera in cameras:
            trial=by_key[(subject,camera)];result,events,count=overlap_metrics(trial,interval)
            if result is None:continue
            source={(r["measurement"],r["metric"]):r for r in scalar_values(trial["saved"]["primary_raw_mediapipe_vs_lab"])}
            for r in scalar_values(result):
                full=source[(r["measurement"],r["metric"])]["value"]
                overlap_rows.append(dict(subject=subject,camera=camera,comparison=case,**r,full_scored_value=full,
                                         change_from_full=r["value"]-full if r["value"] is not None and full is not None else None,
                                         scored_rows=count,fully_contained_original_events=len(events),original_event_count=len(trial["events"])))
    rankings=[];direction_rows=[]
    overlap_index={(r["subject"],r["camera"],r["comparison"],r["measurement"],r["metric"]):r for r in overlap_rows}
    for case,cameras in cases.items():
        for measurement,metric in sorted({(r["measurement"],r["metric"]) for r in rows}):
            full_means={c:C.mean([indexed[(s,c,measurement,metric)]["value"] for s in subjects]) for c in cameras}
            overlap_means={c:C.mean([overlap_index.get((s,c,case,measurement,metric),{}).get("value") for s in subjects]) for c in cameras}
            def rank(values):return sorted((c for c,v in values.items() if v is not None),key=lambda c:values[c])
            rankings.append(dict(comparison=case,measurement=measurement,metric=metric,full_view_means=full_means,overlap_view_means=overlap_means,
                                 full_ranking_ascending=rank(full_means),overlap_ranking_ascending=rank(overlap_means),
                                 identical_ranking=rank(full_means)==rank(overlap_means)))
            for camera in [c for c in cameras if c!="Cam2"]:
                records=[]
                for s in subjects:
                    a=overlap_index.get((s,"Cam2",case,measurement,metric),{}).get("value");b=overlap_index.get((s,camera,case,measurement,metric),{}).get("value")
                    fa=indexed[(s,"Cam2",measurement,metric)]["value"];fb=indexed[(s,camera,measurement,metric)]["value"]
                    d=a-b if a is not None and b is not None else None;fd=fa-fb if fa is not None and fb is not None else None
                    records.append(dict(subject=s,full_delta=fd,overlap_delta=d,direction_preserved=bool(np.sign(d)==np.sign(fd)) if d is not None and fd is not None else None))
                direction_rows.append(dict(comparison=case,comparison_camera=camera,measurement=measurement,metric=metric,
                                           full_paired=C.paired([r["full_delta"] for r in records]),overlap_paired=C.paired([r["overlap_delta"] for r in records]),subjects=records))
    C.export("lab_validation","common_scored_time_check",dict(synchronization=synchronization,intervals=overlap_intervals,metrics=overlap_rows,rankings=rankings,paired_directions=direction_rows,
             notes=["Offsets remain fixed; each view retains its own saved samples within the exact common interval. Common duration does not imply identical timestamp grids.",
                    "Peak/depth estimates use only fully contained original events and original anchors; no event detection on clipped windows."]))
    print("Laboratory L3 complete",flush=True)

    depths=[];depth_repetitions=[]
    for trial in trials:
        block=trial["saved"]["primary_raw_mediapipe_vs_lab"]["squat_depth"]
        depths.append(dict(subject=trial["subject"],camera=trial["camera"],angle_degrees=C.CAMERAS[trial["camera"]],
                           **{k:v for k,v in block.items() if k not in ("repetitions","rejected_repetitions")},
                           rejected_repetitions=block["rejected_repetitions"],direction="underestimate" if block["mean_bias"]<0 else "overestimate" if block["mean_bias"]>0 else "tie"))
        depth_repetitions.extend([dict(subject=trial["subject"],camera=trial["camera"],**r,direction="underestimate" if r["signed_error"]<0 else "overestimate" if r["signed_error"]>0 else "tie") for r in block["repetitions"]])
    threshold=float(np.percentile([r["laboratory_range"] for r in depths],25))
    for r in depths:r["narrow_range_lowest_quartile"]=r["laboratory_range"]<=threshold
    depth_summary=[]
    for camera in ["all_views"]+list(C.CAMERAS):
        selected=[r for r in depths if camera=="all_views" or r["camera"]==camera];reps=[r for r in depth_repetitions if camera=="all_views" or r["camera"]==camera]
        depth_summary.append(dict(camera=camera,trial_count=len(selected),repetition_count=len(reps),
                                   trial_direction_counts={d:sum(r["direction"]==d for r in selected) for d in ("underestimate","overestimate","tie")},
                                   repetition_direction_counts={d:sum(r["direction"]==d for r in reps) for d in ("underestimate","overestimate","tie")},
                                   mean_bias=C.describe([r["mean_bias"] for r in selected]),laboratory_range=C.describe([r["laboratory_range"] for r in selected]),
                                   nRMSE_percent=C.describe([r["nRMSE_percent"] for r in selected]),
                                   range_nRMSE_pearson=C.correlation([r["laboratory_range"] for r in selected],[r["nRMSE_percent"] for r in selected]),
                                   range_nRMSE_spearman=C.correlation([r["laboratory_range"] for r in selected],[r["nRMSE_percent"] for r in selected],"spearman")))
    C.export("lab_validation","depth_bias_and_ranges",dict(trials=depths,repetitions=depth_repetitions,summaries=depth_summary,narrow_range_threshold=threshold,
             notes=["Depth metrics compare independent matched-repetition peak depth ratios, not continuous framewise depths.",
                    "Lowest-quartile range flag is descriptive. Pooled view associations are descriptive repeated-subject observations; no independent-observation p-values."]),
             [dict(record_type="trial",**r) for r in depths]+[dict(record_type="repetition",**r) for r in depth_repetitions])
    plot_depth_profiles(depths,subjects)

    influence=[]
    for camera,measurement,metric in sorted({(r["camera"],r["measurement"],r["metric"]) for r in rows}):
        selected=[r for r in rows if (r["camera"],r["measurement"],r["metric"])==(camera,measurement,metric)]
        for statistic in ("mean","median"):
            influence.append(dict(analysis="camera_group",camera=camera,measurement=measurement,metric=metric,statistic=statistic,
                                  participant_distribution=C.describe([r["value"] for r in selected]),
                                  **C.loo(subjects,lambda omitted:C.describe([r["value"] for r in selected if r["subject"] not in omitted])[statistic])))
    for measurement,metric in sorted({(r["measurement"],r["metric"]) for r in paired_rows}):
        selected=[r for r in paired_rows if r["comparison_camera"]=="Cam0" and (r["measurement"],r["metric"])==(measurement,metric)]
        for statistic in ("mean","median"):
            influence.append(dict(analysis="Cam2_minus_Cam0",measurement=measurement,metric=metric,statistic=statistic,
                                  participant_distribution=C.describe([r["delta"] for r in selected]),
                                  **C.loo(subjects,lambda omitted:C.describe([r["delta"] for r in selected if r["subject"] not in omitted])[statistic])))
    C.export("lab_validation","participant_spread_and_loo",dict(subject_count=9,records=influence,unit_of_omission="one laboratory subject and all five views"))
    print("Laboratory L4/influence complete",flush=True)
    return dict(paired=paired_summaries,phase=phase_summary,rankings=rankings,directions=direction_rows,depth=depth_summary)


if __name__=="__main__":run()
