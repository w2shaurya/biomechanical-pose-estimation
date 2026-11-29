"""Secondary upright geometry diagnostic using saved numeric coordinates only."""
from __future__ import annotations
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[2]))
from pathlib import Path
import numpy as np
from tools.secondary_analysis.bootstrap_student_peak_icc import read_json,table,run_check

def angle(a,b,c):
    u=np.asarray(a)-b;v=np.asarray(c)-b;den=np.linalg.norm(u)*np.linalg.norm(v)
    if not np.isfinite(den) or den==0:return float('nan')
    return float(np.degrees(np.arccos(np.clip(np.dot(u,v)/den,-1.,1.))))

def bounded_interp(query,t,y):return np.interp(query,t,y,left=np.nan,right=np.nan)

def compute():
    root=Path('outputs/lab_validation/v4/squats1');rows=[];frames=[]
    for p in sorted(root.glob('*/Cam2/metrics.json'),key=lambda p:int(p.parent.parent.name[7:])):
        cam=p.parent;metrics=read_json(p);land=table(cam/'mediapipe_landmarks_smoothed.csv');saved=table(cam/'mediapipe_knee_angles.csv');lab=table(cam/'lab_knee_angles.csv')
        required={f'{side}_{joint}_{axis}' for side in ('RIGHT','LEFT') for joint in ('HIP','KNEE','ANKLE') for axis in ('x','y','z')}|{'image_width','image_height','time','frame'}
        if not required.issubset(land[0]):raise ValueError('Missing required landmark coordinate columns: '+','.join(sorted(required-set(land[0]))))
        times=np.array([float(r['time']) for r in land]);lt=np.array([float(r['time']) for r in lab]);saved_by_frame={int(r['frame']):r for r in saved}
        for rep in metrics['primary_raw_mediapipe_vs_lab']['squat_depth']['repetitions']:
            t=rep['baseline_time_seconds'];i=int(np.argmin(abs(times-t)));assert abs(times[i]-t)<=1e-10
            r=land[i];frame=int(r['frame']);w=float(r['image_width']);h=float(r['image_height']);frames.append(dict(subject=cam.parent.name,frame=frame,time=t,lab_time=rep['baseline_lab_time_seconds'],rep=rep['rep']))
            for side in ('RIGHT','LEFT'):
                pts=[np.array([float(r[f'{side}_{j}_x'])*w,float(r[f'{side}_{j}_y'])*h,float(r[f'{side}_{j}_z'])*w]) for j in ('HIP','KNEE','ANKLE')]
                a3=angle(*pts);a2=angle(*(v[:2] for v in pts));column=side.lower()+'_knee_angle';a0=float(saved_by_frame[frame][column]);ref=float(bounded_interp(rep['baseline_lab_time_seconds'],lt,[float(v[column]) for v in lab]))
                assert np.isfinite([a3,a2,a0,ref]).all();assert abs(a3-a0)<=1e-10
                rows.append(dict(subject=cam.parent.name,camera='Cam2',rep=rep['rep'],frame=frame,time=t,lab_time=rep['baseline_lab_time_seconds'],side=side.lower(),image_width=w,image_height=h,angle_3d=a3,angle_xy=a2,saved_angle=a0,lab_angle=ref,saved_angle_absolute_delta=abs(a3-a0),absolute_difference_3d=abs(a3-ref),absolute_difference_xy=abs(a2-ref)))
    m3=float(np.median([r['absolute_difference_3d'] for r in rows]));m2=float(np.median([r['absolute_difference_xy'] for r in rows]));assert len(frames)==28 and len(rows)==56;assert round(m3,1)==54.3 and round(m2,1)==9.7
    summary=dict(reference_frames=28,knees=56,median_absolute_difference_3d=m3,median_absolute_difference_xy=m2,max_saved_angle_absolute_delta=max(r['saved_angle_absolute_delta'] for r in rows),selection='Saved squat-depth pre-descent upright anchors; paired saved laboratory times',primary_results_changed=False)
    return dict(schema_version=1,analysis='upright_z_omission',summary=summary,selected_frames=frames,rows=rows),rows

if __name__=='__main__':run_check(compute,'upright_z_omission')
