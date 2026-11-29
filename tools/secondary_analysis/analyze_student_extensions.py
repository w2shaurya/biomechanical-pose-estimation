"""Read-only secondary analyses of the locked original-smartphone cohort."""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True
sys.path.insert(0, ".")
from collections import Counter
import itertools
import numpy as np
from scipy.stats import friedmanchisquare
from tools.secondary_analysis import _common as C


def whole_clip_fold(waves_by_clip, held_out, changed):
    """Every repetition from the held-out recording is absent from its reference."""
    reference_clips = [name for name, waves in waves_by_clip.items() if name != held_out and waves]
    reference_waves = [wave for name in reference_clips for wave in waves_by_clip[name]]
    distribution = C.waveform_distribution(reference_waves)
    band = distribution["sd"] if len(reference_clips) >= 2 else None
    baseline = [C.waveform_error(w, distribution["mean"], band) for w in waves_by_clip[held_out]]
    perturbation = [C.waveform_error(w, distribution["mean"], band) for w in changed]
    result = dict(held_out=held_out, reference_clips=reference_clips,
                  reference_clip_count=len(reference_clips), reference_repetition_count=len(reference_waves),
                  baseline_repetitions=baseline, perturbation_repetitions=perturbation,
                  sd_band_reason=None if band is not None else "fewer than two independent reference clips")
    for metric in ("MAE", "RMSE", "outside_baseline_sd_fraction"):
        a = C.mean([r[metric] for r in baseline]); b = C.mean([r[metric] for r in perturbation])
        result[metric] = dict(baseline=a, perturbation=b, delta=b - a if a is not None and b is not None else None)
    return result


def plot_phase_deviations(phase_summaries, *, overwrite_figures=False):
    """Render the saved phase summaries without recomputing analytical outputs."""
    for overview in (False,True):
        combos=list(itertools.product(C.MEASUREMENTS,C.PERTURBATIONS)) if overview else [("right_hip","Height1"),("left_hip","Height1"),("right_knee","Distance2"),("left_knee","Distance2")]
        fig,axes=C.plt.subplots(6 if overview else 2,7 if overview else 2,figsize=(23,16) if overview else (11,7),squeeze=False)
        for ax,(measurement,condition) in zip(axes.flat,combos):
            source=next(r for r in phase_summaries if r["condition"]==condition and r["measurement"]==measurement and r["phase_method"]=="peak_anchored")
            median=np.asarray([r["median"] for r in source["points"]],float);lo=np.asarray([r["q25"] for r in source["points"]],float);hi=np.asarray([r["q75"] for r in source["points"]],float)
            ax.plot(C.PHASE_GRID,median,label="Participant median",color="#176B87");ax.fill_between(C.PHASE_GRID,lo,hi,alpha=.22,color="#176B87",label="Participant IQR")
            ax.axhline(0,color="black",lw=.6);ax.axvline(50,color="gray",lw=.7,ls=":")
            ax.set(title=f"{condition}: {measurement.replace('_',' ')}",xlabel="Knee-peak-anchored cycle (%)",ylabel="Signed deviation (ratio)" if measurement=="squat_depth" else "Signed deviation (degrees)")
            ax.tick_params(labelsize=8 if overview else 9)
        if overview:
            fig.set_layout_engine("constrained",rect=(0,0,1,.965))
            handles,labels=axes.flat[0].get_legend_handles_labels()
            fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,.997),ncol=2,fontsize=11)
        else:
            for ax in axes[0]:ax.set_ylim(-52,34)
            for ax in axes[1]:ax.set_ylim(-42,6)
            axes.flat[0].legend(fontsize=8)
        C.save_figure(fig,"student_signed_phase_deviations_overview.png" if overview else "student_signed_phase_deviations.png",overwrite=overwrite_figures)


def refresh_student_figures(*, overwrite_figures=False):
    plot_phase_deviations(C.read_json(C.OUT/"student_cohort/phase_and_tempo_diagnostics.json")["phase_summaries"],overwrite_figures=overwrite_figures)


def run():
    reports, trials = C.student_inputs()
    cache = {}

    def waves(p, condition, method, measurement):
        key = (p, condition, method, measurement)
        if key not in cache:
            cache[key] = [C.normalize_repetition(rep, measurement, method) for rep in trials[p][condition]["repetitions"]]
        return cache[key]

    paired_rows = []; paired_summaries = []
    for method, measurement, metric, condition in itertools.product(C.METHODS, C.MEASUREMENTS, ("MAE", "RMSE"), C.PERTURBATIONS):
        values = []
        for p in C.PARTICIPANTS:
            source = reports[p]["robustness"]["conditions"][condition]
            group = source["baseline_group"]
            item = source["methods"][method][measurement]
            baseline = reports[p]["repeatability"]["baseline_groups"][group]["waveforms"][method][measurement]["leave_one_out_baseline_error"][metric]["mean"]
            error = item[metric]["mean"]
            delta = error - baseline if error is not None and baseline is not None else None
            values.append(delta)
            paired_rows.append(dict(record_type="participant", participant=p, condition=condition, comparison="condition_minus_baseline_LOO",
                                    geometry=group, phase_method=method, measurement=measurement, unit=C.MEASUREMENTS[measurement][1],
                                    metric=metric, baseline_error=baseline, condition_error=error, delta=delta,
                                    status=source["status"], accepted_repetitions=source["accepted_repetitions"],
                                    review_flag=item["review_flag"], review_reason=item["review_reason"]))
        paired_summaries.append(dict(record_type="cohort", condition=condition, comparison="condition_minus_baseline_LOO",
                                     geometry=source["baseline_group"], phase_method=method, measurement=measurement,
                                     unit=C.MEASUREMENTS[measurement][1], metric=metric, **C.paired(values)))
    for method, measurement, metric in itertools.product(C.METHODS, C.MEASUREMENTS, ("MAE", "RMSE")):
        values = []
        for p in C.PARTICIPANTS:
            conditions = reports[p]["robustness"]["conditions"]
            near = conditions["Distance1"]["methods"][method][measurement][metric]["mean"]
            far = conditions["Distance2"]["methods"][method][measurement][metric]["mean"]
            delta = far - near if far is not None and near is not None else None
            values.append(delta)
            paired_rows.append(dict(record_type="participant", participant=p, condition="Distance2_vs_Distance1", comparison="far_minus_near",
                                    geometry="45_degree", phase_method=method, measurement=measurement, unit=C.MEASUREMENTS[measurement][1],
                                    metric=metric, baseline_error=near, condition_error=far, delta=delta,
                                    review_flag=conditions["Distance1"]["review_flag"] or conditions["Distance2"]["review_flag"],
                                    review_reason=[conditions[c]["review_reason"] for c in ("Distance1", "Distance2") if conditions[c]["review_reason"]]))
        paired_summaries.append(dict(record_type="cohort", condition="Distance2_vs_Distance1", comparison="far_minus_near",
                                     geometry="45_degree", phase_method=method, measurement=measurement,
                                     unit=C.MEASUREMENTS[measurement][1], metric=metric, **C.paired(values)))
    C.holm(paired_summaries, ["comparison", "phase_method", "metric"])
    C.export("student_cohort", "paired_condition_deltas", dict(participants=paired_rows, summaries=paired_summaries,
             sign="positive means greater condition error", tests="exploratory; Holm across measurements and conditions within comparison/phase/metric"), paired_rows + paired_summaries)
    print("Student S1 complete", flush=True)

    folds = []; holdout_rows = []; holdout_summaries = []
    eligibility = {}
    for group, stems in C.BASELINE_GROUPS.items():
        eligibility[group] = [p for p in C.PARTICIPANTS if sum(bool(trials[p][s]["repetitions"]) for s in stems) >= 2]
    for p, condition, method, measurement in itertools.product(C.PARTICIPANTS, C.PERTURBATIONS, C.METHODS, C.MEASUREMENTS):
        source = reports[p]["robustness"]["conditions"][condition]; group = source["baseline_group"]
        clip_waves = {s: waves(p, s, method, measurement) for s in C.BASELINE_GROUPS[group]}
        available = [s for s in clip_waves if clip_waves[s]]
        records = []
        if len(available) >= 2:
            for held in available:
                records.append(whole_clip_fold(clip_waves, held, waves(p, condition, method, measurement)))
        context = dict(participant=p, condition=condition, geometry=group, phase_method=method,
                       measurement=measurement, unit=C.MEASUREMENTS[measurement][1],
                       review_flag=source["review_flag"], review_reason=source["review_reason"])
        folds.extend([{**context, **r} for r in records])
        for metric in ("MAE", "RMSE", "outside_baseline_sd_fraction"):
            values = [r[metric]["delta"] for r in records]
            holdout_rows.append({**context, "record_type": "participant", "metric": metric,
                                 "delta": C.mean(values), "fold_count": len(C.finite(values)),
                                 "usable_baseline_clips": len(available),
                                 "unavailable_reason": "fewer than two baseline clips" if len(available) < 2 else
                                     ("no supported paired fold" if not len(C.finite(values)) else None)})
    for condition, method, measurement, metric in itertools.product(C.PERTURBATIONS, C.METHODS, C.MEASUREMENTS, ("MAE", "RMSE", "outside_baseline_sd_fraction")):
        rows = [r for r in holdout_rows if (r["condition"], r["phase_method"], r["measurement"], r["metric"]) == (condition, method, measurement, metric)]
        holdout_summaries.append(dict(record_type="cohort", condition=condition, geometry=rows[0]["geometry"], phase_method=method,
                                      measurement=measurement, metric=metric, unit="fraction" if metric.startswith("outside") else C.MEASUREMENTS[measurement][1],
                                      **C.paired([r["delta"] for r in rows])))
    C.export("student_cohort", "whole_clip_holdout", dict(participants=holdout_rows, summaries=holdout_summaries, folds=folds,
             eligible_participants_by_geometry=eligibility, reference_weighting="accepted repetitions, matching locked waveform_distribution",
             fold_weighting="equal paired folds per participant", known_baseline_exclusions={"participant9": ["Base2 has zero accepted repetitions", "Base5 and Base6 missing"],
                                                                                         "participant8": ["Base5 and Base6 missing"]}), holdout_rows + holdout_summaries)
    print("Student S2 complete", flush=True)

    spread_rows = []; spread_summaries = []; matrices = {}
    for group, measurement in itertools.product(C.BASELINE_GROUPS, C.MEASUREMENTS):
        canonical = reports[C.PARTICIPANTS[0]]["repeatability"]["cohort_peak_icc"][group][measurement]
        for p in C.PARTICIPANTS:
            if reports[p]["repeatability"]["cohort_peak_icc"][group][measurement] != canonical:
                raise ValueError("Saved cohort ICC objects differ across reports")
        mapping = {}
        for p in C.PARTICIPANTS:
            peaks = reports[p]["repeatability"]["baseline_groups"][group]["peaks"][measurement]
            mapping[p] = [peaks["by_trial"][s]["summary"]["mean"] for s in C.BASELINE_GROUPS[group]]
        matrices[(group, measurement)] = mapping
        for subset in ("complete_icc", "available_2plus"):
            included = canonical["included_participants"] if subset == "complete_icc" else [p for p in C.PARTICIPANTS if len(C.finite(mapping[p])) >= 2]
            local = []
            for p in included:
                x = C.finite(mapping[p]); review = reports[p]["repeatability"]["baseline_groups"][group]
                record = dict(record_type="participant", participant=p, geometry=group, measurement=measurement, subset=subset,
                              unit=C.MEASUREMENTS[measurement][1], trial_means=mapping[p], clip_count=len(x),
                              within_person_sd=float(np.std(x, ddof=1)), range=float(np.ptp(x)),
                              mean_absolute_deviation=float(np.mean(np.abs(x - x.mean()))),
                              review_flag=review["review_flag"], review_reason=review["review_reason"])
                local.append(record); spread_rows.append(record)
            sw = C.pooled_sw([mapping[p] for p in included])
            matrix = np.asarray([mapping[p] for p in included], float) if subset == "complete_icc" else None
            icc = C.icc_a1(matrix) if matrix is not None else None
            if subset == "complete_icc" and abs(icc - canonical["ICC_A1"]) > 1e-10:
                raise AssertionError("Saved peak ICC reconstruction mismatch")
            spread_summaries.append(dict(record_type="cohort", geometry=group, measurement=measurement, subset=subset,
                                        unit=C.MEASUREMENTS[measurement][1], n=len(included), included_participants=included,
                                        excluded_participants={p: canonical["excluded_participants"].get(p, "fewer than two finite recording means") for p in C.PARTICIPANTS if p not in included},
                                        sw_pooled=sw, repeatability_coefficient=2.77 * sw if sw is not None else None,
                                        ICC_A1=icc, **{key: C.describe([r[key] for r in local]) for key in ("within_person_sd", "range", "mean_absolute_deviation")}))
    C.export("student_cohort", "absolute_peak_repeatability", dict(participants=spread_rows, summaries=spread_summaries,
             definition="Recording means of accepted raw repetition peaks; pooled sw includes recording-order variation; RC=2.77*sw; sample SD ddof=1"), spread_rows + spread_summaries)

    usability = []; recording_status = []
    for condition in C.ALL_TRIALS:
        counts = Counter(); missing = []; reviews = []; reasons = Counter(); review_messages = Counter(); anchors = Counter(); accepted = 0
        for p in C.PARTICIPANTS:
            trial = trials[p][condition]
            if trial["status"] == "missing":
                missing.append(p); recording_status.append(dict(participant=p, condition=condition, status="missing", accepted_repetitions=None, review_flag=True)); continue
            source = C.read_json(C.STUDENT / p / condition / "repetitions.json")
            count = source["accepted_repetitions"]; accepted += count; counts[count] += 1
            if source["review_required"]: reviews.append(p)
            review_messages.update(source["review_reasons"])
            candidate_rows = []
            for candidate in source["candidates"]:
                reasons.update(candidate["reasons"])
                if candidate.get("baseline_anchor_method"):
                    anchors.update([candidate["baseline_anchor_method"]])
                candidate_rows.append({k: candidate[k] for k in ("peak_frame", "accepted", "reasons", "baseline_anchor_method") if k in candidate})
            recording_status.append(dict(participant=p, condition=condition, status="present", accepted_repetitions=count,
                                         review_flag=source["review_required"], review_reasons=source["review_reasons"], candidates=candidate_rows))
        usability.append(dict(condition=condition, expected_recordings=21, present_recordings=21-len(missing), missing_recordings=len(missing),
                              missing_participants=missing, recordings_2_reps=counts[2], recordings_1_rep=counts[1], recordings_0_reps=counts[0],
                              accepted_repetitions=accepted, expected_repetitions=42, repetition_usability_percent=100*accepted/42,
                              present_repetition_usability_percent=100*accepted/(2*(21-len(missing))),
                              usable_recording_percent=100*(counts[1]+counts[2])/21,
                              review_recordings=len(reviews), review_participants=reviews, rejection_reason_counts=dict(reasons),
                              review_message_counts=dict(review_messages), anchor_method_counts=dict(anchors)))
    if sum(r["accepted_repetitions"] for r in usability) != 530:
        raise AssertionError("Locked accepted repetition total changed")
    C.export("student_cohort", "usability_by_condition", dict(conditions=usability, recordings=recording_status,
             cohort_n=21, expected_recordings=273, available_recordings=sum(r["present_recordings"] for r in usability),
             accepted_repetitions=530, note="Candidate reasons are multi-label; review messages and missing recordings are separate."), usability)
    print("Student S3/S4 complete", flush=True)

    phase_participants = []; phase_summaries = []; phase_csv = []; tempo_rows = []; tempo_summaries = []
    for condition, method, measurement in itertools.product(C.PERTURBATIONS, C.METHODS, C.MEASUREMENTS):
        participant_curves = []
        for p in C.PARTICIPANTS:
            source = reports[p]["robustness"]["conditions"][condition]; group = source["baseline_group"]
            reference = np.asarray(reports[p]["robustness"]["baseline_references"][group]["methods"][method][measurement]["mean"], float)
            valid_waves = [w for w in waves(p, condition, method, measurement) if np.sum(np.isfinite(w)&np.isfinite(reference)) >= 80]
            curve = C.waveform_distribution([w-reference for w in valid_waves])["mean"]
            participant_curves.append(curve)
            phase_participants.append(dict(participant=p, condition=condition, geometry=group, phase_method=method, measurement=measurement,
                                           signed_deviation=curve, supported_repetitions=len(valid_waves), review_flag=source["review_flag"], review_reason=source["review_reason"]))
        matrix = np.asarray(participant_curves)
        points = [C.describe(matrix[:, i]) for i in range(101)]
        regions = {}
        for region, mask in {"descent": C.PHASE_GRID<35, "bottom": (C.PHASE_GRID>=35)&(C.PHASE_GRID<=65), "ascent": C.PHASE_GRID>65}.items():
            values = [C.mean(curve[mask]) for curve in matrix]
            regions[region] = dict(summary=C.describe(values), participants=[dict(participant=p, mean_signed_deviation=value,
                                        supported_phase_points=int(np.isfinite(curve[mask]).sum())) for p,value,curve in zip(C.PARTICIPANTS,values,matrix)])
        entry = dict(condition=condition, phase_method=method, measurement=measurement, unit=C.MEASUREMENTS[measurement][1], points=points, regions=regions)
        phase_summaries.append(entry)
        phase_csv.extend([dict(record_type="phase", condition=condition, phase_method=method, measurement=measurement,
                                unit=entry["unit"], phase_percent=i, **point) for i,point in enumerate(points)])
    def tempo(p, condition):
        result = []
        for rep in trials[p][condition]["repetitions"]:
            cand = rep["candidate"]; duration = cand["end_time"]-cand["start_time"]
            result.append(dict(rep_id=rep["id"], duration=duration, descent=cand["peak_time"]-cand["start_time"],
                               ascent=cand["end_time"]-cand["peak_time"], descent_fraction=(cand["peak_time"]-cand["start_time"])/duration))
        return result
    tempos = {(p,condition):tempo(p,condition) for p,condition in itertools.product(C.PARTICIPANTS,C.ALL_TRIALS)}
    for p,condition in itertools.product(C.PARTICIPANTS,C.PERTURBATIONS):
        source=reports[p]["robustness"]["conditions"][condition]; group=source["baseline_group"]
        for metric in ("duration","descent","ascent","descent_fraction"):
            base=C.mean([C.mean([r[metric] for r in tempos[(p,s)]]) for s in C.BASELINE_GROUPS[group]])
            changed=C.mean([r[metric] for r in tempos[(p,condition)]])
            tempo_rows.append(dict(record_type="tempo_participant",participant=p,condition=condition,geometry=group,metric=metric,
                                    unit="fraction" if metric=="descent_fraction" else "seconds",baseline=base,condition_value=changed,
                                    delta=changed-base if changed is not None and base is not None else None,
                                    review_flag=source["review_flag"],review_reason=source["review_reason"]))
    for condition,metric in itertools.product(C.PERTURBATIONS,("duration","descent","ascent","descent_fraction")):
        rows=[r for r in tempo_rows if r["condition"]==condition and r["metric"]==metric]
        tempo_summaries.append(dict(record_type="tempo_cohort",condition=condition,metric=metric,unit=rows[0]["unit"],**C.paired([r["delta"] for r in rows])))
    C.export("student_cohort","phase_and_tempo_diagnostics",dict(phase_percent=C.PHASE_GRID,phase_participants=phase_participants,
             phase_summaries=phase_summaries,tempo_participants=tempo_rows,tempo_summaries=tempo_summaries,
             tempo_by_repetition=[dict(participant=p,condition=condition,**r) for (p,condition),records in tempos.items() for r in records],
             notes=["Positive knee deviation is a greater included angle, not greater knee flexion.",
                    "Tempo depends on algorithmic repetition boundaries; baseline tempo gives each available clip equal weight.",
                    "Phase errors require at least 80 matched points per repetition; regional finite support is reported."]),phase_csv+tempo_rows+tempo_summaries)
    plot_phase_deviations(phase_summaries)
    print("Student S5 complete",flush=True)

    complete=[]
    for condition,method,measurement,metric in itertools.product(C.PERTURBATIONS,C.METHODS,C.MEASUREMENTS,("MAE","RMSE","outside_baseline_sd_fraction")):
        all_values=[];restricted=[];included=[]
        for p in C.PARTICIPANTS:
            source=reports[p]["robustness"]["conditions"][condition];group=source["baseline_group"]
            value=source["methods"][method][measurement][metric]["mean"];all_values.append(value)
            eligible=len(trials[p][condition]["repetitions"])==2 and all(len(trials[p][s]["repetitions"])==2 for s in C.BASELINE_GROUPS[group])
            if eligible:restricted.append(value);included.append(p)
        a,b=C.describe(all_values),C.describe(restricted)
        complete.append(dict(condition=condition,phase_method=method,measurement=measurement,metric=metric,
                             unit="fraction" if metric.startswith("outside") else C.MEASUREMENTS[measurement][1],
                             all_available=a,complete_2rep_only=b,included_complete= included,
                             excluded_complete=[p for p in C.PARTICIPANTS if p not in included],
                             median_shift=b["median"]-a["median"] if a["median"] is not None and b["median"] is not None else None))
        if metric in ("MAE","RMSE"):
            source_rows=[r for r in paired_rows if r["condition"]==condition and r["phase_method"]==method and r["measurement"]==measurement and r["metric"]==metric]
            a=C.paired([r["delta"] for r in source_rows]);b=C.paired([r["delta"] for r in source_rows if r["participant"] in included])
            complete.append(dict(condition=condition,phase_method=method,measurement=measurement,metric="paired_delta_"+metric,
                                 unit=C.MEASUREMENTS[measurement][1],all_available=a,complete_2rep_only=b,included_complete=included,
                                 median_shift=b["median"]-a["median"] if a["median"] is not None and b["median"] is not None else None))
    drift=[]
    for group in C.BASELINE_GROUPS:
        eligible=[p for p in C.PARTICIPANTS if all(len(trials[p][s]["repetitions"])==2 for s in C.BASELINE_GROUPS[group])]
        for measurement in list(C.MEASUREMENTS)+["duration"]:
            values={p:([C.mean([r["duration"] for r in tempos[(p,s)]]) for s in C.BASELINE_GROUPS[group]] if measurement=="duration" else matrices[(group,measurement)][p]) for p in eligible}
            values={p:v for p,v in values.items() if len(C.finite(v))==3};array=np.asarray(list(values.values()),float)
            test=dict(method="Friedman",p_value=None,statistic=None,reason="fewer than five complete participants")
            if len(array)>=5:
                if np.all(array==array[:,[0]]):test.update(p_value=1.,statistic=0.,reason="all within-participant occasions tied")
                else:
                    value=friedmanchisquare(*array.T);test.update(p_value=float(value.pvalue),statistic=float(value.statistic),reason=None)
            drift.append(dict(geometry=group,measurement=measurement,unit="seconds" if measurement=="duration" else C.MEASUREMENTS[measurement][1],
                              n=len(values),participants=[dict(participant=p,clip_values=v) for p,v in values.items()],
                              clip_order=[C.describe(array[:,i]) for i in range(3)],test=test,
                              contrasts={f"clip{b+1}_minus_clip{a+1}":C.paired(array[:,b]-array[:,a]) for a,b in ((0,2),(0,1),(1,2))}))
    C.holm(drift,[])
    shifts=[]
    for unit,metric,method in set((r["unit"],r["metric"],r["phase_method"]) for r in complete):
        subset=[r for r in complete if (r["unit"],r["metric"],r["phase_method"])==(unit,metric,method)]
        shifts.append(dict(unit=unit,metric=metric,phase_method=method,max_absolute_median_shift=max(abs(r["median_shift"]) for r in subset if r["median_shift"] is not None)))
    C.export("student_cohort","sensitivity_complete_reps_and_drift",dict(complete_recording_sensitivity=complete,maximum_median_shifts=shifts,baseline_drift=drift,
             notes=["Complete sensitivity requires two accepted repetitions in the condition and all three matching baseline clips; review flags remain included.",
                    "Nominal baseline clip order does not establish a causal practice or fatigue effect."]))

    influence=[]
    for group,measurement in matrices:
        mapping=matrices[(group,measurement)]
        included=reports[C.PARTICIPANTS[0]]["repeatability"]["cohort_peak_icc"][group][measurement]["included_participants"]
        influence.append(dict(analysis="cohort_peak_ICC",geometry=group,measurement=measurement,included_participants=included,
                              recording_mean_distribution=C.describe([v for p in included for v in mapping[p]]),
                              **C.loo(C.PARTICIPANTS,lambda omitted:C.icc_a1(np.asarray([mapping[p] for p in included if p not in omitted],float)))))
    for analysis,rows in (("S1_paired_delta",paired_rows),("S2_holdout_delta",holdout_rows)):
        keys=set((r["condition"],r["phase_method"],r["measurement"],r["metric"]) for r in rows)
        for condition,method,measurement,metric in sorted(keys):
            selected=[r for r in rows if (r["condition"],r["phase_method"],r["measurement"],r["metric"])==(condition,method,measurement,metric)]
            influence.append(dict(analysis=analysis,condition=condition,phase_method=method,measurement=measurement,metric=metric,
                                  participant_distribution=C.describe([r["delta"] for r in selected]),
                                  **C.loo(C.PARTICIPANTS,lambda omitted:C.describe([r["delta"] for r in selected if r["participant"] not in omitted])["median"])))
    for summary in spread_summaries:
        selected=[r for r in spread_rows if (r["geometry"],r["measurement"],r["subset"])==(summary["geometry"],summary["measurement"],summary["subset"])]
        for metric in ("within_person_sd","range","mean_absolute_deviation","sw_pooled","repeatability_coefficient"):
            def estimator(omitted):
                retained=[r for r in selected if r["participant"] not in omitted]
                if metric in ("sw_pooled","repeatability_coefficient"):
                    value=C.pooled_sw([r["trial_means"] for r in retained]);return value*(2.77 if metric=="repeatability_coefficient" else 1) if value is not None else None
                return C.describe([r[metric] for r in retained])["median"]
            influence.append(dict(analysis="S3_absolute_repeatability",geometry=summary["geometry"],measurement=summary["measurement"],subset=summary["subset"],metric=metric,
                                  **C.loo(C.PARTICIPANTS,estimator)))
    C.export("student_cohort","participant_spread_and_loo",dict(cohort_n=21,records=influence,
             note="Omit each participant completely; omissions of participants already excluded from an estimate can leave it unchanged. ICC is a cohort statistic."))
    print("Student S6/S7/influence complete",flush=True)
    return dict(s1=paired_summaries,s2=holdout_summaries,s3=spread_summaries,usability=usability,tempo=tempo_summaries,complete=complete,drift=drift)


if __name__=="__main__":
    run()
